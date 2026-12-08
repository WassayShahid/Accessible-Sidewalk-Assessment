import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import (CATEGORIES, PROCESSED_DIR, REPO_DIR, SidewalkDataset, build_category_masks, build_transform,
                     city_of, load_split)
from metrics import BENCHMARK_MIN_SUPPORT, apply_thresholds, collect_predictions, per_tag_metrics, summarize
from model import load_checkpoint

# Rare and common bands for the long-tail question: is a change helping the 10-30 example tags or the big ones?
RARE_SUPPORT = (10, 30)
COMMON_SUPPORT = 100


def print_summary(name, summary):
    print(f"{name:<34} tags={summary['num_tags']:<3} macro F1={summary['macro_f1']:.4f}  "
          f"micro F1={summary['micro_f1']:.4f}  weighted F1={summary['weighted_f1']:.4f}")


def summary_record(results):
    """Headline numbers for one run, as aggregate.py and train_head.py report them."""
    benchmark = summarize(results, BENCHMARK_MIN_SUPPORT)
    record = {
        'benchmark_tags': benchmark['num_tags'],
        'benchmark_macro_f1': benchmark['macro_f1'],
        'benchmark_micro_f1': benchmark['micro_f1'],
        'benchmark_weighted_f1': benchmark['weighted_f1'],
        'all_macro_f1': summarize(results)['macro_f1'],
        'rare_macro_f1': summarize(results[results['support'] <= RARE_SUPPORT[1]], RARE_SUPPORT[0])['macro_f1'],
        'common_macro_f1': summarize(results[results['support'] > COMMON_SUPPORT])['macro_f1'],
    }
    kept = results[results['support'] >= BENCHMARK_MIN_SUPPORT]
    record['benchmark_precision'] = kept['tp'].sum() / max(kept['tp'].sum() + kept['fp'].sum(), 1)
    record['benchmark_recall'] = kept['tp'].sum() / max(kept['tp'].sum() + kept['fn'].sum(), 1)
    for category in CATEGORIES:
        record[f'{category}_macro_f1'] = summarize(results[results['category'] == category], BENCHMARK_MIN_SUPPORT)['macro_f1']
    return {key: float(value) for key, value in record.items()}


def predictions_frame(samples, probs, predictions, data_dir, tags):
    """One row per test image: its path relative to data_dir, category, city, and prob/pred/true for every tag."""
    frame = pd.DataFrame({
        'path': [os.path.relpath(path, data_dir).replace(os.sep, '/') for path in samples.paths],
        'category': [CATEGORIES[c] for c in samples.categories],
        'city': [city_of(path) for path in samples.paths],
    })
    columns = {}
    for t, tag in enumerate(tags):
        columns[f'prob:{tag}'] = np.round(probs[:, t], 5)
        columns[f'pred:{tag}'] = predictions[:, t].astype(int)
        columns[f'true:{tag}'] = samples.labels[:, t].astype(int)
    return pd.concat([frame, pd.DataFrame(columns)], axis=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint on the test set')
    parser.add_argument('checkpoint')
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--output-dir', default=os.path.join(REPO_DIR, 'results'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    tags, category_tags = checkpoint['tags'], checkpoint['category_tags']
    category_masks = build_category_masks(tags, category_tags)
    thresholds = np.array(checkpoint['thresholds'])

    # Checkpoints from before pooled splits existed have no 'args' and used the official split.
    train_args = checkpoint.get('args', {})
    split_mode = train_args.get('split_mode', 'official')
    _, samples = load_split(args.data_dir, tags, category_tags, split_mode,
                            train_args.get('fold', 0), train_args.get('num_folds', 5))
    test_set = SidewalkDataset(samples, build_transform(checkpoint['backbone'], checkpoint['image_size']))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    probs, labels, categories = collect_predictions(model, test_loader, device)
    predictions = apply_thresholds(probs, categories, thresholds, category_masks)
    results = per_tag_metrics(predictions, labels, categories, tags, category_tags)

    print(results.sort_values(['category', 'support'], ascending=[True, False]).to_string(index=False, float_format='%.4f'))
    print()
    print_summary(f'Benchmark (support >= {BENCHMARK_MIN_SUPPORT})', summarize(results, BENCHMARK_MIN_SUPPORT))
    print_summary('All tags with a test positive', summarize(results))
    for category in CATEGORIES:
        print_summary(f'{category} (benchmark tags)',
                      summarize(results[results['category'] == category], BENCHMARK_MIN_SUPPORT))

    name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    summary = summary_record(results)
    summary.update({
        'run_name': checkpoint.get('run_name', name),
        'config': checkpoint.get('config', name),
        'split_mode': split_mode,
        'fold': train_args.get('fold', 0),
        'seed': train_args.get('seed', 42),
        'epoch': checkpoint.get('epoch'),
        'category_tags': category_tags,  # analyze.py needs to know which tags are valid per category
    })

    os.makedirs(args.output_dir, exist_ok=True)
    results.to_csv(os.path.join(args.output_dir, f'{name}.csv'), index=False)
    predictions_frame(samples, probs, predictions, args.data_dir, tags).to_csv(
        os.path.join(args.output_dir, f'{name}-predictions.csv'), index=False)
    with open(os.path.join(args.output_dir, f'{name}-summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved {name}.csv (per tag), {name}-predictions.csv (per image) and {name}-summary.json to {args.output_dir}')


if __name__ == '__main__':
    main()
