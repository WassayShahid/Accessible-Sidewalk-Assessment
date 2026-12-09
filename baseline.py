"""Majority-vote baseline: for each category, predict every tag that is present on more than half of that
category's training images, and nothing else. No images are opened and no GPU is needed; it runs in seconds.

    python baseline.py

Prints the same tables as evaluate.py and saves results/majority-baseline.csv and -summary.json.
"""
import argparse
import json
import os

import numpy as np

import train
from dataset import CATEGORIES, PROCESSED_DIR, REPO_DIR, build_vocabulary, load_split
from evaluate import print_summary, summary_record
from metrics import BENCHMARK_MIN_SUPPORT, per_tag_metrics, summarize


def majority_predictions(train_samples, test_samples):
    """(num_test, num_tags) predictions: a tag is predicted for a category if most training images there have it."""
    predictions = np.zeros(test_samples.labels.shape, dtype=bool)
    for c in range(len(CATEGORIES)):
        in_train = train_samples.categories == c
        if in_train.any():
            predictions[test_samples.categories == c] = train_samples.labels[in_train].mean(axis=0) > 0.5
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--output-dir', default=os.path.join(REPO_DIR, 'results'))
    parser.add_argument('--exclude-tags', nargs='*', default=train.DEFAULT_EXCLUDED_TAGS)
    args = parser.parse_args(argv)

    tags, category_tags = build_vocabulary(args.data_dir, args.exclude_tags)
    train_samples, test_samples = load_split(args.data_dir, tags, category_tags)
    predictions = majority_predictions(train_samples, test_samples)
    results = per_tag_metrics(predictions, test_samples.labels, test_samples.categories, tags, category_tags)

    print('Always predicted:')
    for c, category in enumerate(CATEGORIES):
        always = [tag for tag in category_tags[category] if predictions[test_samples.categories == c, tags.index(tag)].any()]
        print(f'  {category}: {", ".join(always) or "nothing"}')
    print()
    print(results.sort_values(['category', 'support'], ascending=[True, False]).to_string(index=False, float_format='%.4f'))
    print()
    print_summary(f'Benchmark (support >= {BENCHMARK_MIN_SUPPORT})', summarize(results, BENCHMARK_MIN_SUPPORT))
    print_summary('All tags with a test positive', summarize(results))

    name = 'majority-baseline'
    summary = summary_record(results)
    summary.update({'run_name': name, 'config': name, 'category_tags': category_tags})
    os.makedirs(args.output_dir, exist_ok=True)
    results.to_csv(os.path.join(args.output_dir, f'{name}.csv'), index=False)
    with open(os.path.join(args.output_dir, f'{name}-summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved {name}.csv and {name}-summary.json to {args.output_dir}')


if __name__ == '__main__':
    main()
