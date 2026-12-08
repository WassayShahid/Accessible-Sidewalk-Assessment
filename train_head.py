"""Fast sweeps on cached features (from extract_features.py). Only the output layer is trained, so this is a
linear probe; each run takes seconds, so many settings and seeds are affordable.

    python train_head.py features/dinov2-224.npz --weight-decays 0 1e-5 1e-4 1e-3 1e-2 1e-1 --seeds 0 1 2 3 4
    python train_head.py features/resnet50-224.npz --heads shared bias separate --losses bce weighted_bce focal asl
    python train_head.py features/dinov2-224.npz --folds 0 1 2 3 4

Every combination of --heads, --losses, --weight-decays, --oversample and --seeds (and --folds) is run.
Rows are appended to <results-dir>/head_sweep-<features name>.csv as they finish, and runs already in that
file are skipped. At the end, mean and standard deviation per setting are printed and saved.
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from dataset import (REPO_DIR, Samples, build_category_masks, category_prevalence, compute_pos_weight, make_split,
                     rare_tag_weights, train_val_split)
from evaluate import summary_record
from losses import LOSSES, build_criterion
from metrics import MIN_THRESHOLD, apply_thresholds, masked_bce, per_tag_metrics, tune_thresholds
from model import HEADS, SidewalkTagger, head_param_groups

SETTING = ['features', 'head', 'loss', 'weight_decay', 'oversample', 'split_mode']


def load_features(path):
    data = np.load(path)
    tags = [str(tag) for tag in data['tags']]
    category_tags = json.loads(str(data['category_tags']))
    splits = [Samples([str(p) for p in data[f'{split}_paths']], data[f'{split}_labels'], data[f'{split}_categories'],
                      data[f'{split}_features'].astype(np.float32)) for split in ('train', 'test')]
    return tags, category_tags, splits[0], splits[1]


def predict(model, samples, device, batch_size=4096):
    model.eval()
    features = torch.from_numpy(samples.features).to(device)
    categories = torch.from_numpy(samples.categories).to(device)
    with torch.no_grad():
        probs = [torch.sigmoid(model(features[i:i + batch_size], categories[i:i + batch_size]))
                 for i in range(0, len(samples), batch_size)]
    return torch.cat(probs).cpu().numpy()


def weight_norm_correlation(model, train_samples, tags, category_tags, head):
    """Spearman correlation between each valid pair's training positives and its output-weight norm."""
    weight = model.head.weight.detach().cpu()
    if head == 'separate':
        weight = weight.view(len(category_tags), len(tags), -1)
    counts, norms = [], []
    for c, category in enumerate(category_tags):
        for tag in category_tags[category]:
            t = tags.index(tag)
            positives = train_samples.labels[train_samples.categories == c, t].sum()
            if positives > 0:
                counts.append(positives)
                norms.append(float((weight[c, t] if head == 'separate' else weight[t]).norm()))
    return pd.Series(counts).corr(pd.Series(norms), method='spearman')


def run_head(train_samples, val_samples, test_samples, tags, category_tags, setting, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    category_masks = build_category_masks(tags, category_tags)
    masks = torch.from_numpy(category_masks).float().to(device)

    model = SidewalkTagger('none', len(tags), head=setting['head'], feature_dim=train_samples.features.shape[1]).to(device)
    model.init_category_bias(category_prevalence(train_samples))
    criterion = build_criterion(setting['loss'], compute_pos_weight(train_samples, category_masks)).to(device)
    optimizer = optim.AdamW(head_param_groups(model, args.lr, setting['weight_decay']))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    features = torch.from_numpy(train_samples.features).to(device)
    labels = torch.from_numpy(train_samples.labels).to(device)
    categories = torch.from_numpy(train_samples.categories).to(device)
    sample_weights = torch.as_tensor(rare_tag_weights(train_samples), dtype=torch.double)

    best_loss, best_state, best_epoch = np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = (torch.multinomial(sample_weights, len(train_samples), replacement=True) if setting['oversample']
                 else torch.randperm(len(train_samples))).to(device)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad()
            loss = criterion(model(features[batch], categories[batch]), labels[batch], masks[categories[batch]])
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_loss = masked_bce(predict(model, val_samples, device), val_samples.labels, val_samples.categories, category_masks)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = {name: value.clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_probs = predict(model, val_samples, device)
    thresholds = tune_thresholds(val_probs, val_samples.labels, val_samples.categories, category_masks, args.min_threshold)
    test_probs = predict(model, test_samples, device)
    predictions = apply_thresholds(test_probs, test_samples.categories, thresholds, category_masks)
    results = per_tag_metrics(predictions, test_samples.labels, test_samples.categories, tags, category_tags)

    record = summary_record(results)
    record.update({'val_loss': best_loss, 'best_epoch': best_epoch,
                   'weight_norm_spearman': weight_norm_correlation(model, train_samples, tags, category_tags, setting['head'])})
    return record, results


def summarize_sweep(frame):
    metrics = ['benchmark_macro_f1', 'rare_macro_f1', 'common_macro_f1', 'benchmark_precision', 'benchmark_recall',
               'weight_norm_spearman', 'val_loss']
    grouped = frame.groupby(SETTING)
    table = grouped[metrics].agg(['mean', 'std'])
    table.columns = [f'{metric}_{stat}' for metric, stat in table.columns]
    table.insert(0, 'runs', grouped.size())
    return table.sort_values('benchmark_macro_f1_mean', ascending=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('features', help='a .npz from extract_features.py')
    parser.add_argument('--heads', nargs='+', choices=HEADS, default=['bias'])
    parser.add_argument('--losses', nargs='+', choices=LOSSES, default=['bce'])
    parser.add_argument('--weight-decays', nargs='+', type=float, default=[1e-4])
    parser.add_argument('--oversample', nargs='+', choices=['no', 'yes'], default=['no'],
                        help="'no', 'yes', or both to compare")
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--folds', nargs='+', type=int, help='use pooled train+test with these test folds')
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--min-threshold', type=float, default=MIN_THRESHOLD)
    parser.add_argument('--results-dir', default=os.path.join(REPO_DIR, 'results'))
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tags, category_tags, train_samples, test_samples = load_features(args.features)
    features_name = os.path.splitext(os.path.basename(args.features))[0]
    os.makedirs(args.results_dir, exist_ok=True)
    output = os.path.join(args.results_dir, f'head_sweep-{features_name}.csv')
    done = pd.read_csv(output) if os.path.exists(output) else pd.DataFrame()

    split_mode = 'pooled' if args.folds else 'official'
    combinations = list(itertools.product(args.heads, args.losses, args.weight_decays, args.oversample,
                                          args.folds or [0], args.seeds))
    print(f'{len(combinations)} runs on {features_name} ({train_samples.features.shape[1]} features), {device}')

    for i, (head, loss, weight_decay, oversample, fold, seed) in enumerate(combinations, 1):
        setting = {'features': features_name, 'head': head, 'loss': loss, 'weight_decay': weight_decay,
                   'oversample': oversample == 'yes', 'split_mode': split_mode}
        key = {**setting, 'fold': fold, 'seed': seed}
        if not done.empty and (done[list(key)] == pd.Series(key)).all(axis=1).any():
            continue

        train_val, test = make_split(train_samples, test_samples, split_mode, fold, args.num_folds)
        train_part, val_part = train_val_split(train_val, seed=seed)
        record, _ = run_head(train_part, val_part, test, tags, category_tags, setting, seed, args, device)
        row = {**key, **record}
        print(f"[{i}/{len(combinations)}] {head} {loss} wd={weight_decay:g} oversample={oversample} fold={fold} "
              f"seed={seed}: benchmark macro F1 {record['benchmark_macro_f1']:.3f}, rare {record['rare_macro_f1']:.3f}",
              flush=True)
        pd.DataFrame([row]).to_csv(output, mode='a', header=not os.path.exists(output), index=False)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)

    table = summarize_sweep(pd.read_csv(output))
    print(table.to_string(float_format='%.3f'))
    table.to_csv(output.replace('.csv', '-summary.csv'))
    print(f'\nSaved {output} and its -summary.csv')


if __name__ == '__main__':
    main()
