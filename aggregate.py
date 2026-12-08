"""Mean and standard deviation of test metrics over the runs of each setting (seeds and/or pooled folds).

Reads the *-summary.json and per-tag CSVs that evaluate.py writes, and saves
<results-dir>/aggregate.csv (one row per setting) and <results-dir>/aggregate_per_tag.csv.

    python aggregate.py results
    python aggregate.py results --configs resnet50-bce-bias resnet50-bce-shared
"""
import argparse
import glob
import json
import os

import pandas as pd

from dataset import REPO_DIR

METRICS = ['benchmark_macro_f1', 'benchmark_micro_f1', 'benchmark_precision', 'benchmark_recall', 'all_macro_f1',
           'rare_macro_f1', 'common_macro_f1', 'CurbRamp_macro_f1', 'SurfaceProblem_macro_f1', 'Obstacle_macro_f1',
           'Crosswalk_macro_f1']


def load_summaries(results_dir, configs=None):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, '*-summary.json'))):
        with open(path) as f:
            rows.append(json.load(f))
    frame = pd.DataFrame(rows)
    if configs and not frame.empty:
        frame = frame[frame['config'].isin(configs)]
    return frame


def aggregate(summaries):
    grouped = summaries.groupby('config')
    table = grouped[METRICS].agg(['mean', 'std'])
    table.columns = [f'{metric}_{stat}' for metric, stat in table.columns]
    table.insert(0, 'runs', grouped.size())
    return table.sort_values('benchmark_macro_f1_mean', ascending=False)


def aggregate_per_tag(summaries, results_dir):
    frames = []
    for row in summaries.itertuples():
        path = os.path.join(results_dir, f'{row.run_name}.csv')
        if os.path.exists(path):
            frames.append(pd.read_csv(path).assign(config=row.config, run_name=row.run_name))
    if not frames:
        return pd.DataFrame()
    per_tag = pd.concat(frames)
    table = per_tag.groupby(['config', 'category', 'tag']).agg(
        runs=('f1', 'size'), support=('support', 'mean'), f1_mean=('f1', 'mean'), f1_std=('f1', 'std'),
        precision_mean=('precision', 'mean'), recall_mean=('recall', 'mean'))
    return table.reset_index().sort_values(['config', 'category', 'support'], ascending=[True, True, False])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dir', nargs='?', default=os.path.join(REPO_DIR, 'results'))
    parser.add_argument('--configs', nargs='*', help='only these settings (config names from the summaries)')
    args = parser.parse_args(argv)

    summaries = load_summaries(args.results_dir, args.configs)
    if summaries.empty:
        print(f'No *-summary.json files in {args.results_dir}. Run evaluate.py first.')
        return None

    table = aggregate(summaries)
    shown = ['runs'] + [f'{metric}_{stat}' for metric in METRICS[:7] for stat in ('mean', 'std')]
    print(table[shown].to_string(float_format='%.3f'))
    table.to_csv(os.path.join(args.results_dir, 'aggregate.csv'))
    aggregate_per_tag(summaries, args.results_dir).to_csv(os.path.join(args.results_dir, 'aggregate_per_tag.csv'), index=False)
    print(f'\nSaved aggregate.csv and aggregate_per_tag.csv to {args.results_dir}')
    return table


if __name__ == '__main__':
    main()
