"""Grad-CAM heatmaps showing which part of the image drove one tag's prediction.

Picks images from the predictions evaluate.py saved: the most confident true positives (tp), false positives (fp),
or the misses the model was surest about (fn), for one category and tag.

    python gradcam.py checkpoints/resnet50-bce-bias.pth results/resnet50-bce-bias-predictions.csv \\
        --category SurfaceProblem --tag bumpy --kind fp
"""
import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from dataset import CATEGORIES, PROCESSED_DIR, build_transform  # noqa: E402
from model import gradcam_layer, load_checkpoint  # noqa: E402


def gradcam(model, image_tensor, category, tag_index):
    """Returns the heatmap (h, w) scaled to 0..1 and the tag's probability."""
    store = {}

    def forward_hook(module, inputs, output):
        store['activations'] = output
        output.register_hook(lambda grad: store.__setitem__('gradients', grad))

    handle = gradcam_layer(model).register_forward_hook(forward_hook)
    try:
        model.zero_grad()
        logits = model(image_tensor, torch.tensor([category], device=image_tensor.device))
        logits[0, tag_index].backward()
    finally:
        handle.remove()

    activations, gradients = store['activations'], store['gradients']
    if activations.dim() == 3:
        # Transformer tokens (1, tokens, channels): drop the class and register tokens, reshape patches to a grid.
        prefix = getattr(model.backbone, 'num_prefix_tokens', 1)
        activations, gradients = activations[:, prefix:], gradients[:, prefix:]
        side = int(round(math.sqrt(activations.shape[1])))
        activations = activations.reshape(1, side, side, -1).permute(0, 3, 1, 2)
        gradients = gradients.reshape(1, side, side, -1).permute(0, 3, 1, 2)

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activations).sum(dim=1))[0]
    cam = cam / cam.max().clamp(min=1e-8)
    return cam.detach().cpu(), torch.sigmoid(logits[0, tag_index]).item()


def select_images(frame, category, tag, kind, count):
    rows = frame[frame['category'] == category]
    pred, true = rows[f'pred:{tag}'] == 1, rows[f'true:{tag}'] == 1
    chosen = {'tp': rows[pred & true], 'fp': rows[pred & ~true], 'fn': rows[~pred & true]}[kind]
    # Most confident first; for misses, the ones the model was surest were absent.
    return chosen.sort_values(f'prob:{tag}', ascending=kind == 'fn').head(count)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('predictions', help='the *-predictions.csv evaluate.py saved for this checkpoint')
    parser.add_argument('--category', choices=CATEGORIES, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--kind', choices=['tp', 'fp', 'fn'], default='fp')
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--data-dir', default=PROCESSED_DIR)
    parser.add_argument('--output', help='image to save; defaults to <predictions prefix>-gradcam-<category>-<tag>-<kind>.png')
    args = parser.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    tags, category_tags = checkpoint['tags'], checkpoint['category_tags']
    if args.tag not in category_tags[args.category]:
        parser.error(f'{args.tag} is not a {args.category} tag. Options: {", ".join(category_tags[args.category])}')
    tag_index, category = tags.index(args.tag), CATEGORIES.index(args.category)

    frame = pd.read_csv(args.predictions)
    rows = select_images(frame, args.category, args.tag, args.kind, args.count)
    if rows.empty:
        print(f'No {args.kind} images for {args.category}/{args.tag}.')
        return
    preprocess = build_transform(checkpoint['backbone'], checkpoint['image_size'])
    size = checkpoint['image_size']

    columns = min(3, len(rows))
    lines = math.ceil(len(rows) / columns)
    fig, axes = plt.subplots(lines, columns, figsize=(4.5 * columns, 4.8 * lines), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        image = Image.open(os.path.join(args.data_dir, row['path'])).convert('RGB')
        cam, probability = gradcam(model, preprocess(image).unsqueeze(0).to(device), category, tag_index)
        cam = F.interpolate(cam[None, None], size=(size, size), mode='bilinear', align_corners=False)[0, 0]
        present = [tag for tag in category_tags[args.category] if row[f'true:{tag}'] == 1]
        ax.imshow(image.resize((size, size)))
        ax.imshow(cam.numpy(), cmap='jet', alpha=0.4)
        ax.set_title(f"{args.tag}: {probability:.2f}\nreally present: {', '.join(present) or 'none'}", fontsize=8)

    fig.suptitle(f'{args.category} / {args.tag} / {args.kind} ({checkpoint.get("run_name", "")})', fontsize=10)
    fig.tight_layout()
    prefix = args.predictions.replace('-predictions.csv', '')
    output = args.output or f'{prefix}-gradcam-{args.category}-{args.tag}-{args.kind}.png'
    fig.savefig(output, dpi=120)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
