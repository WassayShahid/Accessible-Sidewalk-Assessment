import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(REPO_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(REPO_DIR, 'data', 'processed')

CATEGORIES = ['CurbRamp', 'SurfaceProblem', 'Obstacle', 'Crosswalk']
META_COLUMNS = ['filename', 'normalized_x', 'normalized_y']

SPLIT_MODES = ['official', 'pooled']
# Fixed so every seed sees the same folds, and each image is in exactly one test fold.
FOLD_SEED = 0

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
NORMALIZATION = {'cnn': IMAGENET_STATS, 'resnet50': IMAGENET_STATS, 'dinov2': IMAGENET_STATS, 'clip': CLIP_STATS}


@dataclass
class Samples:
    paths: list
    labels: np.ndarray      # (N, num_tags) multi-hot
    categories: np.ndarray  # (N,) index into CATEGORIES
    features: np.ndarray = None  # (N, D) cached backbone features, only used by train_head.py

    def __len__(self):
        return len(self.paths)

    def select(self, indices):
        features = None if self.features is None else self.features[indices]
        return Samples([self.paths[i] for i in indices], self.labels[indices], self.categories[indices], features)


def concat_samples(first, second):
    features = None if first.features is None else np.concatenate([first.features, second.features])
    return Samples(list(first.paths) + list(second.paths), np.concatenate([first.labels, second.labels]),
                   np.concatenate([first.categories, second.categories]), features)


def build_vocabulary(data_dir, exclude_tags=()):
    """Tag names shared across categories (e.g. bumpy) map to one output of the head.
    Excluded tags are dropped from every category, so they are neither trained nor scored."""
    missing = [c for c in CATEGORIES if not os.path.exists(os.path.join(data_dir, c, 'train.csv'))]
    if missing:
        raise FileNotFoundError(
            f'No train.csv for {", ".join(missing)} in {os.path.abspath(data_dir)}. '
            'Download and unzip the dataset into data/raw, then run prepare_data.py (see README).')

    category_tags = {}
    for category in CATEGORIES:
        header = pd.read_csv(os.path.join(data_dir, category, 'train.csv'), nrows=0).columns
        category_tags[category] = [name for name in header if name not in META_COLUMNS and name not in exclude_tags]
    tags = sorted({tag for names in category_tags.values() for tag in names})
    return tags, category_tags


def build_category_masks(tags, category_tags):
    """masks[c, t] is True when tag t is valid for images of category c."""
    masks = np.zeros((len(CATEGORIES), len(tags)), dtype=bool)
    for c, category in enumerate(CATEGORIES):
        for tag in category_tags[category]:
            masks[c, tags.index(tag)] = True
    return masks


def load_samples(data_dir, split, tags, category_tags, check_images=True):
    paths, labels, categories = [], [], []
    for c, category in enumerate(CATEGORIES):
        frame = pd.read_csv(os.path.join(data_dir, category, f'{split}.csv'))
        image_dir = os.path.join(data_dir, category, split)
        frame['path'] = [os.path.join(image_dir, name) for name in frame['filename']]

        if check_images:
            exists = frame['path'].map(os.path.exists)
            if not exists.all():
                print(f'{category}/{split}: {(~exists).sum()} of {len(frame)} images missing, skipping them')
            frame = frame[exists]

        category_labels = np.zeros((len(frame), len(tags)), dtype=np.float32)
        for tag in category_tags[category]:
            category_labels[:, tags.index(tag)] = frame[tag].to_numpy(dtype=np.float32)

        paths.extend(frame['path'])
        labels.append(category_labels)
        categories.append(np.full(len(frame), c, dtype=np.int64))
    return Samples(paths, np.concatenate(labels), np.concatenate(categories))


def make_split(train, test, split_mode='official', fold=0, num_folds=5):
    """Returns (train_val, test).

    official: the dataset's own split, which Liu et al. use, so results are comparable with theirs.
    pooled:   train and test combined, and fold `fold` of a category-stratified k-fold becomes the test set.
              The official test labels are much sparser for some tags (narrow is on 60% of training obstacles but
              17% of test ones), so pooling shows how much of the error comes from that shift.
    """
    if split_mode == 'official':
        return train, test
    if not 0 <= fold < num_folds:
        raise ValueError(f'fold must be between 0 and {num_folds - 1}')
    pooled = concat_samples(train, test)
    folds = StratifiedKFold(num_folds, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(pooled)), pooled.categories)
    train_idx, test_idx = list(folds)[fold]
    return pooled.select(train_idx), pooled.select(test_idx)


def load_split(data_dir, tags, category_tags, split_mode='official', fold=0, num_folds=5):
    train = load_samples(data_dir, 'train', tags, category_tags)
    test = load_samples(data_dir, 'test', tags, category_tags)
    return make_split(train, test, split_mode, fold, num_folds)


def city_of(path):
    """Filenames look like gsv-<city>-<id>-<Category>.png."""
    return os.path.basename(path).split('-')[1]


def train_val_split(samples, val_fraction=0.1, seed=42):
    indices = np.arange(len(samples))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_fraction, random_state=seed, stratify=samples.categories)
    return samples.select(train_idx), samples.select(val_idx)


def build_transform(backbone, image_size, train=False):
    mean, std = NORMALIZATION[backbone]
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2)]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


class SidewalkDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image = Image.open(self.samples.paths[idx]).convert('RGB')
        return self.transform(image), torch.from_numpy(self.samples.labels[idx]), int(self.samples.categories[idx])


def category_prevalence(samples, num_categories=len(CATEGORIES)):
    """prevalence[c, t] is the fraction of category-c images that have tag t."""
    prevalence = np.zeros((num_categories, samples.labels.shape[1]), dtype=np.float32)
    for c in range(num_categories):
        rows = samples.categories == c
        if rows.any():
            prevalence[c] = samples.labels[rows].mean(axis=0)
    return prevalence


def compute_pos_weight(samples, category_masks):
    """neg/pos per tag, counted only on images where the tag is valid. Capped so rare tags don't blow up the loss."""
    valid = category_masks[samples.categories]
    positives = (samples.labels * valid).sum(axis=0)
    negatives = valid.sum(axis=0) - positives
    weights = np.where(positives > 0, negatives / np.maximum(positives, 1), 1.0)
    return torch.tensor(np.clip(weights, 1.0, 50.0), dtype=torch.float32)


def rare_tag_weights(samples):
    """Per-image sampling weight: the rarity of its rarest tag. Images with no tags get the lowest weight."""
    counts = samples.labels.sum(axis=0)
    tag_weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    weights = (samples.labels * tag_weights).max(axis=1)
    lowest = tag_weights[tag_weights > 0].min()
    return np.maximum(weights, lowest)


def rare_tag_sampler(samples):
    """Oversample images by the rarity of their rarest tag."""
    weights = rare_tag_weights(samples)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(samples), replacement=True)
