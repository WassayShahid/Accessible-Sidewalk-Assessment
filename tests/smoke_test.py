"""Checks the pipeline on a tiny fake dataset, without real data or pretrained weights.

Run from the repo root: python tests/smoke_test.py
"""
import os
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aggregate
import analyze
import evaluate
import extract_features
import gradcam
import prepare_data
import run_experiment
import train
import train_head
from dataset import (CATEGORIES, build_category_masks, build_vocabulary, category_prevalence, compute_pos_weight, make_split,
                     load_samples)
from losses import MaskedAsymmetricLoss, MaskedBCELoss, MaskedFocalLoss
from metrics import apply_thresholds, masked_bce, per_tag_metrics, summarize, tune_thresholds
from model import ConvNeuralNet, SidewalkTagger, load_checkpoint
from predict import predict_tags

TAGS = {
    'CurbRamp': ['narrow', 'steep'],
    'SurfaceProblem': ['bumpy', 'cracks'],
    'Obstacle': ['narrow', 'pole'],
    'Crosswalk': ['bumpy', 'paint-fading'],
}


def write_raw_dataset(raw_dir):
    rng = np.random.default_rng(0)
    for category in CATEGORIES:
        os.makedirs(os.path.join(raw_dir, category, 'crops'))
        os.makedirs(os.path.join(raw_dir, category, 'csv'))
        for split, count in (('train', 12), ('test', 4)):
            rows = []
            for i in range(count):
                filename = f'gsv-testcity-{split}{i}-{category}.png'
                pixels = rng.integers(0, 255, (720, 960, 4), dtype=np.uint8)  # the real images are RGBA PNGs
                Image.fromarray(pixels).save(os.path.join(raw_dir, category, 'crops', filename))
                row = {'filename': filename, 'normalized_x': 0.5, 'normalized_y': 0.5}
                row.update({tag: int(rng.integers(0, 2)) for tag in TAGS[category]})
                rows.append(row)
            pd.DataFrame(rows).to_csv(os.path.join(raw_dir, category, 'csv', f'{split}.csv'), index=False)


def test_crop(tmp):
    source = os.path.join(tmp, 'wide.png')
    Image.new('RGB', (1000, 800)).save(source)
    centre, corner = os.path.join(tmp, 'centre.png'), os.path.join(tmp, 'corner.png')
    prepare_data.crop_image(source, centre, 0.5, 0.5)
    prepare_data.crop_image(source, corner, 0.1, 0.1)
    assert Image.open(centre).size == (640, 640)
    assert Image.open(corner).size == (420, 400)


def test_zip_source(tmp, raw_dir):
    """Cropping straight from the zips, saved as JPEG, gives the same samples as the unzipped PNG route."""
    zip_dir, jpeg_dir = os.path.join(tmp, 'zips'), os.path.join(tmp, 'processed-jpeg')
    os.makedirs(zip_dir)
    for category in CATEGORIES:
        with zipfile.ZipFile(os.path.join(zip_dir, f'{category}.zip'), 'w') as archive:
            for folder, _, files in os.walk(os.path.join(raw_dir, category)):
                for name in files:
                    path = os.path.join(folder, name)
                    archive.write(path, os.path.relpath(path, raw_dir).replace(os.sep, '/'))
    prepare_data.main(['--zip-dir', zip_dir, '--output-dir', jpeg_dir, '--jpeg'])
    prepare_data.main(['--zip-dir', zip_dir, '--output-dir', jpeg_dir, '--jpeg', '--categories', 'Obstacle'])  # rerun skips

    tags, category_tags = build_vocabulary(jpeg_dir)
    samples = load_samples(jpeg_dir, 'train', tags, category_tags)
    assert len(samples) == 48 and all(path.endswith('.jpg') for path in samples.paths)
    with Image.open(samples.paths[0]) as image:
        assert image.format == 'JPEG' and image.size == (640, 640)
    return jpeg_dir


def test_resume(tmp, data_dir):
    output_dir = os.path.join(tmp, 'resume')
    common = ['--data-dir', data_dir, '--output-dir', output_dir, '--no-pretrained', '--backbone', 'resnet50',
              '--batch-size', '4', '--image-size', '64', '--num-workers', '0', '--resume']
    train.main(common + ['--epochs', '1'])
    last_path = os.path.join(output_dir, 'resnet50-bce-bias-64px-last.pth')
    assert torch.load(last_path)['epoch'] == 1
    train.main(common + ['--epochs', '2'])
    assert torch.load(last_path)['epoch'] == 2
    train.main(common + ['--epochs', '2'])  # already finished: trains nothing
    assert torch.load(last_path)['epoch'] == 2
    assert os.path.exists(os.path.join(output_dir, 'resnet50-bce-bias-64px.pth'))


def test_vocabulary(data_dir):
    tags, category_tags = build_vocabulary(data_dir)
    masks = build_category_masks(tags, category_tags)
    assert tags == ['bumpy', 'cracks', 'narrow', 'paint-fading', 'pole', 'steep']
    assert masks.shape == (4, 6) and masks.sum() == 8
    assert masks[CATEGORIES.index('CurbRamp'), tags.index('narrow')]
    assert masks[CATEGORIES.index('Obstacle'), tags.index('narrow')]
    assert not masks[CATEGORIES.index('Crosswalk'), tags.index('steep')]

    samples = load_samples(data_dir, 'train', tags, category_tags)
    assert len(samples) == 48
    assert not (samples.labels * ~masks[samples.categories]).any()
    assert compute_pos_weight(samples, masks).shape == (6,)

    prevalence = category_prevalence(samples)
    curb_ramps = samples.categories == CATEGORIES.index('CurbRamp')
    assert prevalence.shape == (4, 6)
    assert prevalence[0, tags.index('steep')] == samples.labels[curb_ramps, tags.index('steep')].mean()

    # steep only exists for curb ramps, so excluding it removes the output; narrow survives in both categories
    tags, category_tags = build_vocabulary(data_dir, exclude_tags=['steep'])
    assert 'steep' not in tags and category_tags['CurbRamp'] == ['narrow']
    assert load_samples(data_dir, 'train', tags, category_tags).labels.shape == (48, 5)


def test_losses_ignore_invalid_tags():
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    masks = torch.tensor([[1.0, 1.0, 0.0]])
    for criterion in (MaskedBCELoss(), MaskedBCELoss(torch.ones(3)), MaskedFocalLoss(), MaskedAsymmetricLoss()):
        logits = torch.tensor([[0.5, -0.5, 9.0]], requires_grad=True)
        criterion(logits, labels, masks).backward()
        assert logits.grad[0, 2] == 0 and logits.grad[0, 0] != 0


def test_metrics():
    tags = ['a', 'b']
    category_tags = {'CurbRamp': ['a'], 'SurfaceProblem': ['b'], 'Obstacle': ['a'], 'Crosswalk': ['b']}
    masks = build_category_masks(tags, category_tags)
    categories = np.array([0, 0, 0, 2])
    labels = np.array([[1, 0], [0, 0], [1, 0], [0, 0]], dtype=np.float32)
    probs = np.array([[0.9, 0.9], [0.1, 0.9], [0.4, 0.9], [0.8, 0.9]], dtype=np.float32)

    thresholds = tune_thresholds(probs, labels, categories, masks)
    assert 0.3 <= thresholds[0, 0] <= 0.4  # anything in (0.1, 0.4] is perfect, but the floor is 0.3
    assert thresholds[2, 0] == 0.5  # no positives
    assert np.isclose(tune_thresholds(probs, labels, categories, masks, min_threshold=0.05)[0, 0], 0.15)

    # only the valid tag counts: -(log 0.9 + log 0.9 + log 0.4) / 3 for curb ramps, and nothing for the crosswalk
    assert np.isclose(masked_bce(probs[:3], labels[:3], categories[:3], masks), -np.log([0.9, 0.9, 0.4]).mean())

    predictions = apply_thresholds(probs, categories, thresholds, masks)
    assert not predictions[:, 1].any()  # b is invalid for these categories, even at 0.9

    results = per_tag_metrics(predictions, labels, categories, tags, category_tags)
    curb = results[results['category'] == 'CurbRamp'].iloc[0]
    assert (curb['tp'], curb['fp'], curb['fn']) == (2, 0, 0)
    assert len(results) == 4

    summary = summarize(results)
    assert summary['num_tags'] == 1 and summary['macro_f1'] == 1.0  # zero-support pairs are left out
    assert summarize(results, min_support=10)['num_tags'] == 0


def test_backbones():
    for backbone, size in (('cnn', 256), ('resnet50', 224), ('dinov2', 224), ('clip', 224)):
        model = SidewalkTagger(backbone, 6, size, pretrained=False).eval()
        with torch.no_grad():
            assert model(torch.zeros(1, 3, size, size), torch.tensor([0])).shape == (1, 6)


def test_heads(tmp):
    torch.manual_seed(0)
    x = torch.randn(3, 3, 64, 64)
    categories = torch.tensor([0, 2, 2])
    prevalence = np.full((4, 6), 0.5, dtype=np.float32)
    prevalence[2, 1] = 0.9

    shared = SidewalkTagger('resnet50', 6, 64, pretrained=False, head='shared').eval()
    with torch.no_grad():
        features = shared.backbone(x)
        assert torch.allclose(shared(x, categories), shared.head(features))

        bias = SidewalkTagger('resnet50', 6, 64, pretrained=False, head='bias').eval()
        bias.init_category_bias(prevalence)
        assert torch.isclose(bias.category_bias[2, 1], torch.logit(torch.tensor(0.9)))
        assert torch.allclose(bias(x, categories), bias.head(bias.backbone(x)) + bias.category_bias[categories])

        separate = SidewalkTagger('resnet50', 6, 64, pretrained=False, head='separate').eval()
        separate.init_category_bias(prevalence)
        assert separate.head.out_features == 24
        everything = separate.head(separate.backbone(x)).view(3, 4, 6)
        out = separate(x, categories)
        assert torch.allclose(out[0], everything[0, 0]) and torch.allclose(out[2], everything[2, 2])

    # a checkpoint saved before heads existed has no 'head' key and loads as shared
    path = os.path.join(tmp, 'old.pth')
    torch.save({'state_dict': shared.state_dict(), 'backbone': 'resnet50', 'image_size': 64,
                'tags': list('abcdef'), 'category_tags': {}, 'thresholds': []}, path)
    model, _ = load_checkpoint(path, torch.device('cpu'))
    assert model.head_type == 'shared'


def test_cnn_defaults(tmp, data_dir):
    argv = ['--data-dir', data_dir, '--output-dir', os.path.join(tmp, 'cnn'), '--num-workers', '0']
    args = train.parse_args(argv)
    assert args.backbone == 'cnn'
    assert (args.epochs, args.batch_size, args.image_size, args.lr, args.weight_decay) == (60, 64, 256, 0.01, 5e-4)

    path = train.main(argv + ['--epochs', '1', '--batch-size', '4'])
    assert os.path.basename(path) == 'cnn-bce-bias.pth'
    model, checkpoint = load_checkpoint(path, torch.device('cpu'))
    assert checkpoint['image_size'] == 256 and isinstance(model.backbone, ConvNeuralNet)


def test_end_to_end(tmp, data_dir):
    common = ['--data-dir', data_dir, '--output-dir', os.path.join(tmp, 'checkpoints'), '--no-pretrained',
              '--backbone', 'resnet50', '--epochs', '1', '--batch-size', '4', '--image-size', '64',
              '--num-workers', '0']

    for head in ('shared', 'separate'):
        checkpoint = torch.load(train.main(common + ['--loss', 'weighted_bce', '--head', head, '--select-by', 'macro_f1']))
        assert checkpoint['head'] == head and checkpoint['select_by'] == 'macro_f1'

    probe_path = train.main(common + ['--loss', 'focal', '--oversample', '--linear-probe'])
    assert os.path.basename(probe_path) == 'resnet50-focal-bias-oversample-linear-64px.pth'
    assert torch.load(probe_path)['excluded_tags'] == ['tactile-warning']

    evaluate.main([probe_path, '--data-dir', data_dir, '--output-dir', os.path.join(tmp, 'results'),
                   '--batch-size', '4', '--num-workers', '0'])
    results = pd.read_csv(os.path.join(tmp, 'results', 'resnet50-focal-bias-oversample-linear-64px.csv'))
    assert len(results) == 8

    device = torch.device('cpu')
    model, checkpoint = load_checkpoint(probe_path, device)
    image = Image.new('RGB', (640, 640))
    predictions = predict_tags(model, checkpoint, image, 'Crosswalk', device)
    assert {tag for tag, _, _ in predictions} == {'bumpy', 'paint-fading'}


def test_asymmetric_loss():
    criterion = MaskedAsymmetricLoss()
    masks = torch.ones(1, 2)
    # An easy negative (probability below the 0.05 clip) costs nothing; a confident wrong negative does.
    easy = criterion(torch.tensor([[-5.0, 0.0]]), torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]]))
    assert easy == 0
    assert criterion(torch.tensor([[5.0, 0.0]]), torch.tensor([[0.0, 1.0]]), masks) > 0


def test_splits(data_dir):
    tags, category_tags = build_vocabulary(data_dir)
    train_samples = load_samples(data_dir, 'train', tags, category_tags)
    test_samples = load_samples(data_dir, 'test', tags, category_tags)
    assert make_split(train_samples, test_samples)[1].paths == test_samples.paths

    seen = []
    for fold in range(4):
        train_part, test_part = make_split(train_samples, test_samples, 'pooled', fold, num_folds=4)
        assert len(train_part) + len(test_part) == 64 and not set(train_part.paths) & set(test_part.paths)
        assert set(test_part.categories) == {0, 1, 2, 3}  # stratified by category
        seen += test_part.paths
    assert sorted(seen) == sorted(train_samples.paths + test_samples.paths)  # every image is tested exactly once


def test_run_names():
    def name(*extra):
        return train.run_name(train.parse_args(['--backbone', 'resnet50', *extra]))
    assert name() == 'resnet50-bce-bias'
    assert name('--seed', '3') == 'resnet50-bce-bias-seed3'
    assert name('--split-mode', 'pooled', '--fold', '2') == 'resnet50-bce-bias-pooled-fold2'
    assert name('--image-size', '448', '--loss', 'asl') == 'resnet50-asl-bias-448px'
    assert name('--weight-decay', '0.01') == 'resnet50-bce-bias-wd0.01'
    assert name('--head-weight-decay', '0') == 'resnet50-bce-bias-wd0.0001-hwd0'
    args = train.parse_args(['--backbone', 'dinov2'])
    assert args.lr == 1e-5 and args.head_lr == 1e-3


def test_phase2_tools(tmp, data_dir):
    """run_experiment over seeds and pooled folds, aggregate, the three analyses and Grad-CAM."""
    checkpoints, results = os.path.join(tmp, 'exp-checkpoints'), os.path.join(tmp, 'exp-results')
    common = ['--data-dir', data_dir, '--checkpoint-dir', checkpoints, '--results-dir', results, '--num-workers', '0']
    model_args = ['--', '--backbone', 'resnet50', '--no-pretrained', '--epochs', '1', '--batch-size', '4',
                  '--image-size', '64', '--accumulate', '2']
    run_experiment.main(common + ['--seeds', '0', '1'] + model_args)
    run_experiment.main(common + ['--seeds', '0', '1'] + model_args)  # second time: everything is skipped
    run_experiment.main(common + ['--folds', '0', '1', '--num-folds', '4'] + model_args)

    table = aggregate.main([results])
    assert table.loc['resnet50-bce-bias-64px', 'runs'] == 2
    assert table.loc['resnet50-bce-bias-64px-pooled', 'runs'] == 2
    assert not os.path.exists(os.path.join(checkpoints, 'resnet50-bce-bias-64px-seed1-last.pth'))
    assert os.path.exists(os.path.join(results, 'aggregate_per_tag.csv'))

    predictions = os.path.join(results, 'resnet50-bce-bias-64px-seed1-predictions.csv')
    frame = pd.read_csv(predictions)
    assert len(frame) == 16 and {'path', 'category', 'city', 'prob:narrow', 'pred:narrow', 'true:narrow'} <= set(frame.columns)
    analyze.main(['errors', predictions])
    analyze.main(['shift', predictions, '--data-dir', data_dir])
    checkpoint = os.path.join(checkpoints, 'resnet50-bce-bias-64px-seed1.pth')
    analyze.main(['weights', checkpoint, '--data-dir', data_dir])
    for suffix in ('confusions.csv', 'misses.csv', 'exact-match.csv', 'cities.csv', 'shift.csv'):
        assert os.path.exists(predictions.replace('predictions.csv', suffix)), suffix
    assert os.path.exists(checkpoint.replace('.pth', '-weights.csv'))

    surface = frame[frame['category'] == 'SurfaceProblem']
    kind = 'tp' if ((surface['pred:cracks'] == 1) & (surface['true:cracks'] == 1)).any() else \
        'fp' if ((surface['pred:cracks'] == 1) & (surface['true:cracks'] == 0)).any() else 'fn'
    output = os.path.join(tmp, 'gradcam.png')
    gradcam.main([checkpoint, predictions, '--category', 'SurfaceProblem', '--tag', 'cracks', '--kind', kind,
                  '--count', '2', '--data-dir', data_dir, '--output', output])
    if ((surface['pred:cracks'] == 1) | (surface['true:cracks'] == 1)).any():
        assert os.path.exists(output)

    # Grad-CAM also has to find a layer in the CNN and the transformers.
    for backbone, size in (('cnn', 256), ('dinov2', 224), ('clip', 224)):
        model = SidewalkTagger(backbone, 6, size, pretrained=False).eval()
        cam, probability = gradcam.gradcam(model, torch.randn(1, 3, size, size), 1, 0)
        assert cam.dim() == 2 and cam.max() <= 1 and 0 <= probability <= 1, backbone


def test_feature_sweep(tmp, data_dir):
    features_dir, results = os.path.join(tmp, 'features'), os.path.join(tmp, 'sweep-results')
    extract_features.main(['--backbone', 'resnet50', '--image-size', '64', '--no-pretrained', '--data-dir', data_dir,
                           '--output-dir', features_dir, '--batch-size', '8', '--num-workers', '0'])
    features = os.path.join(features_dir, 'resnet50-64.npz')
    sweep = ['--heads', 'bias', 'separate', '--losses', 'bce', 'asl', '--weight-decays', '0', '0.01',
             '--seeds', '0', '--epochs', '2', '--batch-size', '16', '--results-dir', results]
    train_head.main([features] + sweep + ['--oversample', 'no', 'yes'])
    output = os.path.join(results, 'head_sweep-resnet50-64.csv')
    assert len(pd.read_csv(output)) == 16
    train_head.main([features] + sweep)  # already done: nothing is added
    assert len(pd.read_csv(output)) == 16
    train_head.main([features, '--folds', '0', '1', '--num-folds', '4', '--seeds', '0', '--epochs', '2',
                     '--results-dir', results])
    rows = pd.read_csv(output)
    assert len(rows) == 18 and (rows['split_mode'] == 'pooled').sum() == 2
    assert os.path.exists(output.replace('.csv', '-summary.csv'))


def test_linear_probe_freezes_backbone(tmp, data_dir):
    torch.manual_seed(0)
    args = train.parse_args(['--data-dir', data_dir, '--output-dir', os.path.join(tmp, 'probe'), '--no-pretrained',
                             '--backbone', 'resnet50', '--epochs', '1', '--batch-size', '4', '--image-size', '64', '--num-workers', '0',
                             '--linear-probe'])
    model = SidewalkTagger('resnet50', 6, 64, pretrained=False)
    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters()) and model.category_bias.requires_grad

    checkpoint = torch.load(train.train_model(args))
    for name in ('backbone.bn1.running_mean', 'backbone.layer4.1.bn2.num_batches_tracked'):
        assert (checkpoint['state_dict'][name] == 0).all(), name


def main():
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = os.path.join(tmp, 'raw')
        data_dir = os.path.join(tmp, 'processed')
        write_raw_dataset(raw_dir)
        prepare_data.main(['--raw-dir', raw_dir, '--output-dir', data_dir])

        test_crop(tmp)
        jpeg_dir = test_zip_source(tmp, raw_dir)
        test_vocabulary(data_dir)
        test_losses_ignore_invalid_tags()
        test_metrics()
        test_backbones()
        test_heads(tmp)
        test_cnn_defaults(tmp, data_dir)
        test_end_to_end(tmp, data_dir)
        test_linear_probe_freezes_backbone(tmp, data_dir)
        test_resume(tmp, jpeg_dir)
        test_asymmetric_loss()
        test_splits(data_dir)
        test_run_names()
        test_phase2_tools(tmp, data_dir)
        test_feature_sweep(tmp, data_dir)
    print('\nAll checks passed.')


if __name__ == '__main__':
    main()
