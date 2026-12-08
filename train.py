import argparse
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import (PROCESSED_DIR, REPO_DIR, SPLIT_MODES, SidewalkDataset, build_category_masks, build_transform,
                     build_vocabulary, category_prevalence, compute_pos_weight, load_split, rare_tag_sampler,
                     train_val_split)
from losses import LOSSES, build_criterion
from metrics import (MIN_THRESHOLD, apply_thresholds, collect_predictions, masked_bce, per_tag_metrics, summarize,
                     tune_thresholds)
from model import HEADS, SidewalkTagger, head_param_groups


# The cnn values are the ones from classifier.py.
CNN_DEFAULTS = {'epochs': 60, 'batch_size': 64, 'image_size': 256, 'lr': 0.01, 'head_lr': 0.01, 'weight_decay': 5e-4}
RESNET_DEFAULTS = {'epochs': 15, 'batch_size': 32, 'image_size': 224, 'lr': 1e-4, 'head_lr': 1e-3, 'weight_decay': 1e-4}
# Fully fine-tuned ViTs need a lower backbone learning rate than ResNet-50, or they lose their pretrained features.
VIT_DEFAULTS = {'epochs': 15, 'batch_size': 32, 'image_size': 224, 'lr': 1e-5, 'head_lr': 1e-3, 'weight_decay': 1e-4}
BACKBONE_DEFAULTS = {'cnn': CNN_DEFAULTS, 'resnet50': RESNET_DEFAULTS, 'dinov2': VIT_DEFAULTS, 'clip': VIT_DEFAULTS}

# Train-only tag: 470 training positives (all from Chicago and Oradell) and none in the test set.
DEFAULT_EXCLUDED_TAGS = ['tactile-warning']
DEFAULT_SEED = 42


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train the category-masked sidewalk tagger')
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--output-dir', default=os.path.join(REPO_DIR, 'checkpoints'))
    parser.add_argument('--backbone', choices=['cnn', 'resnet50', 'dinov2', 'clip'], default='cnn')
    parser.add_argument('--head', choices=HEADS, default='bias', help='how outputs are shared across categories')
    parser.add_argument('--loss', choices=LOSSES, default='bce')
    parser.add_argument('--oversample', action='store_true', help='oversample images with rare tags')
    parser.add_argument('--linear-probe', action='store_true', help='freeze the backbone and train only the head')
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--exclude-tags', nargs='*', default=DEFAULT_EXCLUDED_TAGS,
                        help='tags to leave out of training and scoring; pass with no values to keep every tag')
    parser.add_argument('--min-threshold', type=float, default=MIN_THRESHOLD)
    parser.add_argument('--select-by', choices=['loss', 'macro_f1'], default='loss',
                        help='validation metric for keeping the best epoch')
    parser.add_argument('--split-mode', choices=SPLIT_MODES, default='official',
                        help='official train/test split, or pooled train+test with --fold as the test set')
    parser.add_argument('--fold', type=int, default=0, help='test fold for --split-mode pooled')
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--accumulate', type=int, default=1,
                        help='gradient accumulation steps; e.g. --batch-size 16 --accumulate 2 acts like batch 32')
    parser.add_argument('--image-size', type=int, help='cnn needs 256; dinov2 needs a multiple of 14 (224, 448)')
    parser.add_argument('--lr', type=float, help='backbone learning rate')
    parser.add_argument('--head-lr', type=float)
    parser.add_argument('--weight-decay', type=float, help='backbone weight decay')
    parser.add_argument('--head-weight-decay', type=float, help='weight decay on the head weights; defaults to --weight-decay')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='changes the validation split and initialisation')
    parser.add_argument('--resume', action='store_true',
                        help='continue from <run>-last.pth in --output-dir if it exists, e.g. after a Colab disconnect')
    args = parser.parse_args(argv)

    for name, value in BACKBONE_DEFAULTS[args.backbone].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.head_weight_decay is None:
        args.head_weight_decay = args.weight_decay

    if args.backbone == 'cnn' and args.image_size != 256:
        parser.error('--backbone cnn needs --image-size 256')
    if args.backbone == 'cnn' and args.linear_probe:
        parser.error('--linear-probe needs a pretrained backbone; cnn starts from random weights')
    if args.backbone == 'dinov2' and args.image_size % 14:
        parser.error('--backbone dinov2 needs an --image-size that is a multiple of 14, e.g. 224 or 448')
    if args.accumulate < 1:
        parser.error('--accumulate must be at least 1')
    return args


def config_name(args):
    """Names the experimental setting, without the seed or fold, so replicates can be grouped."""
    defaults = BACKBONE_DEFAULTS[args.backbone]
    parts = [args.backbone, args.loss, args.head]
    if args.oversample:
        parts.append('oversample')
    if args.linear_probe:
        parts.append('linear')
    if args.image_size != defaults['image_size']:
        parts.append(f'{args.image_size}px')
    if args.weight_decay != defaults['weight_decay'] or args.head_weight_decay != args.weight_decay:
        parts.append(f'wd{args.weight_decay:g}' + ('' if args.head_weight_decay == args.weight_decay
                                                    else f'-hwd{args.head_weight_decay:g}'))
    if args.split_mode == 'pooled':
        parts.append('pooled')
    return '-'.join(parts)


def run_name(args):
    parts = [config_name(args)]
    if args.split_mode == 'pooled':
        parts.append(f'fold{args.fold}')
    if args.seed != DEFAULT_SEED:
        parts.append(f'seed{args.seed}')
    return '-'.join(parts)


def validate(model, val_loader, device, tags, category_tags, category_masks, min_threshold):
    probs, labels, categories = collect_predictions(model, val_loader, device)
    thresholds = tune_thresholds(probs, labels, categories, category_masks, min_threshold)
    predictions = apply_thresholds(probs, categories, thresholds, category_masks)
    summary = summarize(per_tag_metrics(predictions, labels, categories, tags, category_tags))
    summary['loss'] = masked_bce(probs, labels, categories, category_masks)
    return summary, thresholds


def train_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tags, category_tags = build_vocabulary(args.data_dir, args.exclude_tags)
    category_masks = build_category_masks(tags, category_tags)
    masks_tensor = torch.from_numpy(category_masks).float().to(device)
    print(f'{run_name(args)}: {len(tags)} tags, {args.head} head'
          + (f', excluding {", ".join(args.exclude_tags)}' if args.exclude_tags else ''))

    samples, _ = load_split(args.data_dir, tags, category_tags, args.split_mode, args.fold, args.num_folds)
    train_samples, val_samples = train_val_split(samples, seed=args.seed)
    print(f'train: {len(train_samples)}, val: {len(val_samples)}')

    train_set = SidewalkDataset(train_samples, build_transform(args.backbone, args.image_size, train=True))
    val_set = SidewalkDataset(val_samples, build_transform(args.backbone, args.image_size))

    sampler = rare_tag_sampler(train_samples) if args.oversample else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.num_workers, drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            persistent_workers=args.num_workers > 0)

    model = SidewalkTagger(args.backbone, len(tags), args.image_size, args.pretrained, head=args.head).to(device)
    model.init_category_bias(category_prevalence(train_samples))
    criterion = build_criterion(args.loss, compute_pos_weight(train_samples, category_masks)).to(device)

    if args.linear_probe:
        model.freeze_backbone()
    param_groups = head_param_groups(model, args.head_lr, args.head_weight_decay)
    if not args.linear_probe:
        param_groups.append({'params': model.backbone.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay})
    if args.backbone == 'cnn':
        optimizer = optim.SGD(param_groups, lr=args.lr, momentum=0.9)
    else:
        optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, f'{run_name(args)}.pth')
    last_path = os.path.join(args.output_dir, f'{run_name(args)}-last.pth')
    best_score, best_epoch = -np.inf, None
    start_epoch = 0

    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start_epoch, best_score, best_epoch = state['epoch'], state['best_score'], state['best_epoch']
        print(f'Resuming from {last_path}: {start_epoch} of {args.epochs} epochs done, best so far epoch {best_epoch}')

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        model.train()
        if args.linear_probe:
            model.backbone.eval()  # keeps BatchNorm statistics frozen too
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (inputs, labels, categories) in enumerate(train_loader, 1):
            inputs, labels, categories = inputs.to(device), labels.to(device), categories.to(device)
            masks = masks_tensor[categories]
            with torch.amp.autocast(device.type, enabled=use_amp):
                outputs = model(inputs, categories)
                loss = criterion(outputs, labels, masks)
            scaler.scale(loss / args.accumulate).backward()
            if step % args.accumulate == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            running_loss += loss.item()

        summary, thresholds = validate(model, val_loader, device, tags, category_tags, category_masks, args.min_threshold)
        scheduler.step()
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {running_loss/len(train_loader):.4f}, Val loss: {summary['loss']:.4f}, "
              f"Val macro F1: {summary['macro_f1']:.4f}, Val micro F1: {summary['micro_f1']:.4f}, "
              f"{time.time() - epoch_start:.0f}s", flush=True)

        score = -summary['loss'] if args.select_by == 'loss' else summary['macro_f1']
        if score > best_score:
            best_score = score
            torch.save({
                'state_dict': model.state_dict(),
                'backbone': args.backbone,
                'head': args.head,
                'image_size': args.image_size,
                'tags': tags,
                'category_tags': category_tags,
                'excluded_tags': list(args.exclude_tags),
                'thresholds': thresholds.tolist(),
                'epoch': epoch + 1,
                'select_by': args.select_by,
                'val_loss': summary['loss'],
                'val_macro_f1': float(summary['macro_f1']),
                'config': config_name(args),
                'run_name': run_name(args),
                'args': vars(args),  # evaluate.py rebuilds the same split from these
            }, checkpoint_path)
            best_epoch = epoch + 1

        if args.resume:
            # Written to a temporary file first so a disconnect mid-save can't corrupt it.
            torch.save({
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'scaler': scaler.state_dict(),
                'epoch': epoch + 1,
                'best_score': float(best_score),
                'best_epoch': best_epoch,
            }, last_path + '.tmp')
            os.replace(last_path + '.tmp', last_path)

    print(f'Best epoch by val {args.select_by}: {best_epoch}, saved to {checkpoint_path}')
    return checkpoint_path


def main(argv=None):
    return train_model(parse_args(argv))


if __name__ == '__main__':
    main()
