"""Run a frozen pretrained backbone over every image once and save its features, so train_head.py can sweep
heads, losses, weight decay and seeds in seconds per run instead of retraining the network.

    python extract_features.py --backbone dinov2
    python extract_features.py --backbone resnet50

Saves <output-dir>/<backbone>-<image size>.npz: features, labels and categories for the official train and
test sets, plus the tag vocabulary. About 40 MB for DINOv2 or CLIP and 100 MB for ResNet-50, stored as float16.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import train
from dataset import PROCESSED_DIR, REPO_DIR, SidewalkDataset, build_transform, build_vocabulary, load_samples
from model import build_backbone


def extract(backbone, samples, transform, device, batch_size, num_workers):
    loader = DataLoader(SidewalkDataset(samples, transform), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    features = []
    with torch.no_grad(), torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
        for i, (images, _, _) in enumerate(loader):
            features.append(backbone(images.to(device)).float().cpu().numpy().astype(np.float16))
            if i % 50 == 0:
                print(f'  {i * batch_size}/{len(samples)}', flush=True)
    return np.concatenate(features)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backbone', choices=['resnet50', 'dinov2', 'clip'], required=True)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                        help='--no-pretrained gives random weights; only useful for testing')
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--output-dir', default=os.path.join(REPO_DIR, 'features'))
    parser.add_argument('--exclude-tags', nargs='*', default=train.DEFAULT_EXCLUDED_TAGS)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone, feature_dim = build_backbone(args.backbone, args.image_size, pretrained=args.pretrained)
    backbone.to(device).eval()
    transform = build_transform(args.backbone, args.image_size)

    tags, category_tags = build_vocabulary(args.data_dir, args.exclude_tags)
    arrays = {}
    for split in ('train', 'test'):
        samples = load_samples(args.data_dir, split, tags, category_tags)
        print(f'{split}: {len(samples)} images', flush=True)
        arrays[f'{split}_features'] = extract(backbone, samples, transform, device, args.batch_size, args.num_workers)
        arrays[f'{split}_labels'] = samples.labels
        arrays[f'{split}_categories'] = samples.categories
        arrays[f'{split}_paths'] = np.array([os.path.relpath(p, args.data_dir).replace(os.sep, '/') for p in samples.paths])

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f'{args.backbone}-{args.image_size}.npz')
    np.savez(path, tags=np.array(tags), category_tags=json.dumps(category_tags), backbone=args.backbone,
             image_size=args.image_size, **arrays)
    print(f'Saved {path} ({feature_dim} features per image, {os.path.getsize(path) / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
