"""Error analysis on the files evaluate.py writes. Each subcommand saves CSVs and plots next to its input.

    python analyze.py errors  results/resnet50-bce-bias-predictions.csv
    python analyze.py shift   results/resnet50-bce-bias-predictions.csv
    python analyze.py weights checkpoints/resnet50-bce-bias.pth

errors:  for each wrongly predicted tag, which tags were actually in the image, and for each missed tag, what
         was predicted instead; exact-match accuracy per category; macro F1 per city.
shift:   each tag's training rate vs its test rate vs how often the model predicts it, to separate train/test
         label shift from model mistakes.
weights: the size of each tag's output weights against its training count, to see whether weight decay shrinks
         rare tags.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dataset import CATEGORIES, PROCESSED_DIR, build_category_masks  # noqa: E402
from metrics import BENCHMARK_MIN_SUPPORT, f1_score  # noqa: E402


def load_predictions(path):
    """Returns the predictions frame and the summary evaluate.py saved next to it."""
    frame = pd.read_csv(path)
    with open(path.replace('-predictions.csv', '-summary.json')) as f:
        summary = json.load(f)
    return frame, summary


def matrix(frame, kind, tags):
    return frame[[f'{kind}:{tag}' for tag in tags]].to_numpy().astype(bool)


def output_prefix(path):
    return path.replace('-predictions.csv', '').replace('.pth', '')


def heatmap(table, title, path):
    fig, ax = plt.subplots(figsize=(1 + 0.45 * table.shape[1], 1 + 0.4 * table.shape[0]))
    image = ax.imshow(table.to_numpy(), cmap='Reds', vmin=0, vmax=1)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=60, ha='right', fontsize=8)
    ax.set_yticks(range(table.shape[0]), table.index, fontsize=8)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        if value >= 0.05:
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=6)
    ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def errors(args):
    frame, summary = load_predictions(args.predictions)
    prefix = output_prefix(args.predictions)
    confusions, misses, exact, cities = [], [], [], []

    for category in CATEGORIES:
        tags = summary['category_tags'][category]
        rows = frame[frame['category'] == category]
        pred, true = matrix(rows, 'pred', tags), matrix(rows, 'true', tags)
        exact.append({'category': category, 'images': len(rows), 'exact_match': float((pred == true).all(axis=1).mean()),
                      'hamming_loss': float((pred != true).mean())})

        false_pos, false_neg = pred & ~true, ~pred & true
        no_true_tag = ~true.any(axis=1)
        for a, tag_a in enumerate(tags):
            n_fp, n_fn = int(false_pos[:, a].sum()), int(false_neg[:, a].sum())
            # For each false positive of tag_a: which tags were really there (or none at all)?
            others = [(tag_b, int((false_pos[:, a] & true[:, b]).sum())) for b, tag_b in enumerate(tags) if b != a]
            others.append(('(no tag)', int((false_pos[:, a] & no_true_tag).sum())))
            for tag_b, count in others:
                confusions.append({'category': category, 'predicted': tag_a, 'actually_present': tag_b, 'count': count,
                                   'share_of_false_positives': count / n_fp if n_fp else 0.0, 'false_positives': n_fp})
            # For each miss of tag_a: what did the model predict instead?
            for b, tag_b in enumerate(tags):
                if b != a:
                    count = int((false_neg[:, a] & pred[:, b]).sum())
                    misses.append({'category': category, 'missed': tag_a, 'predicted_instead': tag_b, 'count': count,
                                   'share_of_misses': count / n_fn if n_fn else 0.0, 'misses': n_fn})

        for city, city_rows in rows.groupby('city'):
            p, t = matrix(city_rows, 'pred', tags), matrix(city_rows, 'true', tags)
            tp, fp, fn = (p & t).sum(axis=0), (p & ~t).sum(axis=0), (~p & t).sum(axis=0)
            supported = (tp + fn) >= args.min_city_support
            cities.append({'category': category, 'city': city, 'images': len(city_rows),
                           'tags_scored': int(supported.sum()),
                           'macro_f1': float(np.mean([f1_score(*x) for x in zip(tp[supported], fp[supported], fn[supported])]))
                           if supported.any() else np.nan,
                           'micro_f1': f1_score(tp.sum(), fp.sum(), fn.sum())})

    confusions, misses = pd.DataFrame(confusions), pd.DataFrame(misses)
    confusions.to_csv(f'{prefix}-confusions.csv', index=False)
    misses.to_csv(f'{prefix}-misses.csv', index=False)
    pd.DataFrame(exact).to_csv(f'{prefix}-exact-match.csv', index=False)
    pd.DataFrame(cities).to_csv(f'{prefix}-cities.csv', index=False)

    for category in CATEGORIES:
        table = confusions[confusions['category'] == category].pivot(
            index='predicted', columns='actually_present', values='share_of_false_positives')
        heatmap(table, f'{category}: share of each false positive where the column tag was really present',
                f'{prefix}-confusions-{category}.png')

    print(pd.DataFrame(exact).to_string(index=False, float_format='%.3f'))
    top = confusions[(confusions['false_positives'] >= args.min_errors)].sort_values('count', ascending=False)
    print('\nMost common false positives and what was really there:')
    print(top.head(args.top)[['category', 'predicted', 'actually_present', 'count', 'share_of_false_positives',
                              'false_positives']].to_string(index=False, float_format='%.2f'))
    top = misses[(misses['misses'] >= args.min_errors)].sort_values('count', ascending=False)
    print('\nMost common misses and what was predicted instead:')
    print(top.head(args.top)[['category', 'missed', 'predicted_instead', 'count', 'share_of_misses',
                              'misses']].to_string(index=False, float_format='%.2f'))
    print(f'\nSaved {prefix}-confusions.csv, -misses.csv, -exact-match.csv, -cities.csv and confusion heatmaps')


def shift(args):
    frame, summary = load_predictions(args.predictions)
    if summary.get('split_mode') == 'pooled':
        print('Note: this run used a pooled split, so its training rates are not the official train CSV rates.')
    prefix = output_prefix(args.predictions)
    rows = []
    for category in CATEGORIES:
        train_csv = pd.read_csv(os.path.join(args.data_dir, category, 'train.csv'))
        in_category = frame[frame['category'] == category]
        for tag in summary['category_tags'][category]:
            support = int(in_category[f'true:{tag}'].sum())
            predicted = int(in_category[f'pred:{tag}'].sum())
            rows.append({'category': category, 'tag': tag, 'support': support,
                         'train_rate': float(train_csv[tag].mean()), 'test_rate': support / len(in_category),
                         'predicted_rate': predicted / len(in_category)})
    table = pd.DataFrame(rows)
    table = table[table['support'] >= BENCHMARK_MIN_SUPPORT].copy()
    table['train_over_test'] = table['train_rate'] / table['test_rate']
    table['predicted_over_test'] = table['predicted_rate'] / table['test_rate']
    table = table.sort_values('predicted_over_test', ascending=False)
    table.to_csv(f'{prefix}-shift.csv', index=False)

    correlation = table['train_over_test'].corr(table['predicted_over_test'], method='spearman')
    print(table.to_string(index=False, float_format='%.3f'))
    print(f'\nSpearman correlation, label shift vs over-prediction: {correlation:.2f} over {len(table)} pairs')

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(table['train_over_test'], table['predicted_over_test'])
    for row in table.itertuples():
        if row.predicted_over_test > 1.8 or row.train_over_test > 1.8:
            ax.annotate(f'{row.category}/{row.tag}', (row.train_over_test, row.predicted_over_test), fontsize=7)
    ax.axhline(1, color='grey', lw=0.5)
    ax.axvline(1, color='grey', lw=0.5)
    ax.set_xlabel('training rate / test rate')
    ax.set_ylabel('predicted rate / test rate')
    ax.set_title(f'Label shift vs over-prediction (Spearman {correlation:.2f})')
    fig.tight_layout()
    fig.savefig(f'{prefix}-shift.png', dpi=150)
    print(f'Saved {prefix}-shift.csv and {prefix}-shift.png')


def weights(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state, tags, category_tags = checkpoint['state_dict'], checkpoint['tags'], checkpoint['category_tags']
    head = checkpoint.get('head', 'shared')
    weight = state['head.weight'].float()
    if head == 'separate':
        weight = weight.view(len(CATEGORIES), len(tags), -1)
    masks = build_category_masks(tags, category_tags)
    prefix = output_prefix(args.checkpoint)

    rows = []
    for c, category in enumerate(CATEGORIES):
        train_csv = pd.read_csv(os.path.join(args.data_dir, category, 'train.csv'))
        for t in np.flatnonzero(masks[c]):
            tag = tags[t]
            row_weights = weight[c, t] if head == 'separate' else weight[t]
            rows.append({'category': category, 'tag': tag, 'train_positives': int(train_csv[tag].sum()),
                         'weight_norm': float(row_weights.norm()),
                         'category_bias': float(state['category_bias'][c, t]) if head == 'bias' else np.nan})
    table = pd.DataFrame(rows).sort_values('train_positives')
    table.to_csv(f'{prefix}-weights.csv', index=False)
    learnable = table[table['train_positives'] > 0]
    correlation = learnable['train_positives'].corr(learnable['weight_norm'], method='spearman')
    print(table.to_string(index=False, float_format='%.3f'))
    print(f'\nSpearman correlation, training positives vs weight norm: {correlation:.2f}. '
          'Strongly positive means rare tags have smaller weights, which weight decay could be causing.')

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(learnable['train_positives'], learnable['weight_norm'])
    ax.set_xscale('log')
    ax.set_xlabel('training positives (log scale)')
    ax.set_ylabel('L2 norm of the tag\'s output weights')
    ax.set_title(f'{os.path.basename(prefix)}: Spearman {correlation:.2f}')
    fig.tight_layout()
    fig.savefig(f'{prefix}-weights.png', dpi=150)
    print(f'Saved {prefix}-weights.csv and {prefix}-weights.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('errors', help='confusions between tags, exact match, per-city scores')
    p.add_argument('predictions', help='a *-predictions.csv from evaluate.py')
    p.add_argument('--top', type=int, default=20)
    p.add_argument('--min-errors', type=int, default=10, help='only list tags with at least this many errors')
    p.add_argument('--min-city-support', type=int, default=5)
    p.set_defaults(func=errors)

    p = commands.add_parser('shift', help='training rate vs test rate vs predicted rate per tag')
    p.add_argument('predictions')
    p.add_argument('--data-dir', default=PROCESSED_DIR)
    p.set_defaults(func=shift)

    p = commands.add_parser('weights', help='output weight size vs training count per tag')
    p.add_argument('checkpoint')
    p.add_argument('--data-dir', default=PROCESSED_DIR)
    p.set_defaults(func=weights)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
