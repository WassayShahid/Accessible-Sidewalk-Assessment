"""Train and evaluate one setting over several seeds or pooled folds, then report mean and standard deviation.

Everything after -- is passed to train.py:

    python run_experiment.py --seeds 0 1 2 3 4 -- --backbone resnet50
    python run_experiment.py --folds 0 1 2 3 4 -- --backbone resnet50

--seeds repeats the run with different validation splits and initialisations on the official test set.
--folds uses pooled train+test and makes each fold the test set in turn (5-fold cross-validation).
Both can be given. Finished runs are skipped, so after a disconnect, rerun the same command to continue.
"""
import argparse
import os
import subprocess
import sys

import aggregate
import train
from dataset import PROCESSED_DIR, REPO_DIR


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    own, train_extra = (argv[:argv.index('--')], argv[argv.index('--') + 1:]) if '--' in argv else (argv, [])

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=[train.DEFAULT_SEED])
    parser.add_argument('--folds', type=int, nargs='+', help='pooled-split test folds, e.g. 0 1 2 3 4')
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--checkpoint-dir', default=os.path.join(REPO_DIR, 'checkpoints'))
    parser.add_argument('--results-dir', default=os.path.join(REPO_DIR, 'results'))
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--keep-last', action='store_true',
                        help='keep each run\'s -last.pth resume file (optimizer state) after it finishes')
    args = parser.parse_args(own)

    here = os.path.dirname(os.path.abspath(__file__))
    configs = set()
    for fold in args.folds or [None]:
        for seed in args.seeds:
            train_argv = train_extra + ['--data-dir', args.data_dir, '--output-dir', args.checkpoint_dir,
                                        '--num-workers', str(args.num_workers), '--seed', str(seed), '--resume']
            if fold is not None:
                train_argv += ['--split-mode', 'pooled', '--fold', str(fold), '--num-folds', str(args.num_folds)]
            train_args = train.parse_args(train_argv)
            name = train.run_name(train_args)
            configs.add(train.config_name(train_args))

            if os.path.exists(os.path.join(args.results_dir, f'{name}-summary.json')):
                print(f'{name}: already evaluated, skipping')
                continue

            print(f'\n===== {name} =====', flush=True)
            checkpoint = os.path.join(args.checkpoint_dir, f'{name}.pth')
            subprocess.run([sys.executable, os.path.join(here, 'train.py')] + train_argv, check=True)
            subprocess.run([sys.executable, os.path.join(here, 'evaluate.py'), checkpoint, '--data-dir', args.data_dir,
                            '--output-dir', args.results_dir, '--num-workers', str(args.num_workers)], check=True)

            last_path = os.path.join(args.checkpoint_dir, f'{name}-last.pth')
            if not args.keep_last and os.path.exists(last_path):
                os.remove(last_path)

    aggregate.main([args.results_dir, '--configs'] + sorted(configs))


if __name__ == '__main__':
    main()
