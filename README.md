# Accessible Sidewalk Assessment Using Multi-Label Classification

CS/SE 4AL3 project, Group 33. A single model that takes a Street View crop of a sidewalk feature and its category, and predicts which accessibility conditions are present (cracks, steep, pole, and so on).

Adapted from `classifier.py` in the [CIFAR-10 classifier](https://github.com/WassayShahid/Classifier). Nothing has been trained yet, so this repo has no results.

## Setup

Python 3.10 or newer. Install the PyTorch build for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test runs the whole pipeline on a tiny fake dataset. It needs no real data or pretrained weights.

## Data

We use the cleaned dataset from [sidewalk-tagger-ai](https://github.com/ProjectSidewalk/sidewalk-tagger-ai), hosted on [Hugging Face](https://huggingface.co/datasets/projectsidewalk/sidewalk-tagger-ai-validated).

The four zips in `Validated/` total about 71 GB, and the images inside are uncropped. This downloads each zip, unzips it into `data/raw/`, then deletes it. Run it from the repo folder in Git Bash. It resumes if interrupted, and needs about 100 GB free at peak:

```bash
mkdir -p data/raw
for name in Crosswalk Obstacle SurfaceProblem CurbRamp; do
  curl -L -C - -o data/raw/$name.zip "https://huggingface.co/datasets/projectsidewalk/sidewalk-tagger-ai-validated/resolve/6e3a116a3c228dd35bcd72f6e5fb921f6ebb6a50/Validated/$name.zip" &&
  unzip -q -o data/raw/$name.zip -d data/raw && rm data/raw/$name.zip
done
```

The URL is pinned to the commit the paper used. You should end up with `data/raw/CurbRamp/crops`, `data/raw/CurbRamp/csv`, and the same for the other three categories. Then crop:

```bash
python prepare_data.py
```

This writes 640x640 crops to `data/processed/`, using the same crop as the authors' `crop.py`. Labels near an image edge give a smaller crop. Once it finishes, `data/raw/` can be deleted.

`train.py` and `evaluate.py` read from `data/processed/` inside the repo, whatever folder you run them from.

To skip unzipping, point `--zip-dir` at the folder holding the zips. `--jpeg` saves the crops as JPEG, about 3.7 GB for the whole dataset instead of about 14 GB as PNG. `--categories` limits it to some of the four.

```bash
python prepare_data.py --zip-dir Validated --jpeg --categories Crosswalk
```

### Colab

[colab/train_colab.ipynb](colab/train_colab.ipynb) downloads, crops, trains and evaluates on a Colab GPU, keeping crops and checkpoints in Google Drive so a disconnect loses little. Run `python colab/package_code.py`, upload the resulting `colab/sidewalk-code.zip` to `My Drive/sidewalk/`, then open the notebook in Colab and run all. Pass `--resume` to `train.py` anywhere to continue an interrupted run.

To bill a Google Cloud project instead, use [colab/train_colab_enterprise.ipynb](colab/train_colab_enterprise.ipynb) in Colab Enterprise. It is the same notebook with a Cloud Storage bucket in place of Drive: upload the zip to the bucket and put the bucket name in the first cell.

| Category | Train | Test | Tag columns |
| --- | --- | --- | --- |
| CurbRamp | 8,674 | 2,183 | 10 |
| SurfaceProblem | 7,282 | 1,810 | 13 |
| Obstacle | 1,954 | 478 | 20 |
| Crosswalk | 1,306 | 321 | 10 |

10% of the training set is held out for validation, stratified by category.

## Training

```bash
# Default: the CNN from classifier.py, 60 epochs at 256x256, no pretrained weights
python train.py

# ResNet-50 baseline
python train.py --backbone resnet50

# Long-tail methods (these flags work with any backbone)
python train.py --backbone resnet50 --loss weighted_bce
python train.py --backbone resnet50 --loss focal
python train.py --backbone resnet50 --oversample

# Vision transformers: linear probing and full fine-tuning
python train.py --backbone dinov2 --linear-probe
python train.py --backbone dinov2
python train.py --backbone clip --linear-probe
python train.py --backbone clip

# Head ablation: compare against the default bias head
python train.py --backbone resnet50 --head shared
python train.py --backbone resnet50 --head separate
```

Each run keeps the epoch with the lowest validation loss in `checkpoints/`, along with thresholds tuned on the validation set. Checkpoints are named `<backbone>-<loss>-<head>`, for example `resnet50-bce-bias.pth`. Lower `--batch-size` if you run out of GPU memory.

| Option | Default | What it does |
| --- | --- | --- |
| `--head` | `bias` | `shared`: one output per tag name. `bias`: shared outputs plus a learned bias per (category, tag), started at that pair's training rate. `separate`: an output per (category, tag). |
| `--min-threshold` | `0.3` | Lowest threshold the per-pair tuning may pick |
| `--select-by` | `loss` | Keep the epoch with the lowest validation BCE (`loss`) or the highest validation macro F1 (`macro_f1`) |
| `--exclude-tags` | `tactile-warning` | Tags left out of training and scoring. Pass `--exclude-tags` with nothing after it to keep every tag. |

To reproduce the progress-report baseline, run `python train.py --backbone resnet50 --head shared --min-threshold 0.05 --select-by macro_f1 --exclude-tags`.

## Evaluation and prediction

```bash
python evaluate.py checkpoints/cnn-bce.pth
python predict.py checkpoints/cnn-bce.pth --category CurbRamp --image crop.png
```

`evaluate.py` prints per-tag precision, recall and F1, then macro, micro and weighted F1 overall and per category. It also saves the per-tag table to `results/`. Leave out `--image` in `predict.py` to open a file picker.

## How the model works

- **Unified model:** one shared backbone and one sigmoid output per tag name.
- **Category bias:** each (category, tag) pair adds its own learned bias to the shared output. A tag shared by two categories can have very different base rates: `narrow` is on 8.9% of training curb ramps but 60.4% of training obstacles.
- **Category mask:** each image's category decides which tags are valid. The loss ignores invalid tags, and at inference they are forced to zero.
- **Thresholds:** one threshold per (category, tag) pair, tuned on validation for F1, with a floor of 0.3. Rare pairs have only a few validation positives, as few as 2 to 4, so a low threshold fitted to them over-predicts on test.
- **Epoch selection:** by validation loss rather than tuned macro F1, which is noisy for the same reason.

### Excluded tag

`tactile-warning` has 470 training positives, all from Chicago and Oradell, and none in the test set, so it is excluded by default. It is also not a barrier. With it removed, the head has 45 outputs over 52 category/tag pairs.

### Number of tags

The proposal says 33 tags, but the dataset CSVs have 53 category/tag columns, which come to 46 unique tag names. Seven names appear in two categories (`narrow`, `bumpy`, `brick-cobblestone`, `construction`, `height-difference`, `rail-tram-track`, `uneven-slanted`).

33 is how many pairs have at least 10 positives in the test set. So 33 is a reporting cutoff, not the size of the output layer:

- The head has one output per tag name, so shared tags share one output, as the proposal intends. That is 45 with `tactile-warning` excluded.
- `evaluate.py` scores each (category, tag) pair separately. The `Benchmark` line covers the 33 pairs and is the one to compare with Liu et al. The line below it covers every pair with a test positive.

Four outputs can't learn anything because their tags have no positives in the training set: `parallel-lines`, `level-with-sidewalk`, `no-pedestrian-priority` and `too-close-to-traffic`. None of the four is in the 33.

## Changes from the CIFAR-10 code

| CIFAR-10 classifier | This repo |
| --- | --- |
| `CrossEntropyLoss`, softmax, top-1 prediction | Masked BCE or focal loss, sigmoid, tuned thresholds |
| Accuracy, `classification_report` | Per-tag precision, recall and F1, plus macro, micro and weighted F1 |
| `ConvNeuralNet` with 10 outputs | Same network with 46 outputs, plus ResNet-50, DINOv2 and CLIP as pretrained options |
| SGD with momentum | Same for `cnn`; AdamW for the pretrained backbones, with a lower rate for the backbone than the head |
| `torchvision.datasets.CIFAR10` | `SidewalkDataset`, reading the four category CSVs |
| Random crop and flip also applied to the test set | Augmentation on training data only |
| Test set used for validation, last epoch saved | Separate validation split, best epoch saved |
| CIFAR-10 normalisation, inconsistent between train and predict | Normalisation matched to each backbone, shared by train and predict |

The `cnn` run keeps the settings from `classifier.py`: 256x256 input, 60 epochs, batch size 64, learning rate 0.01, weight decay 5e-4, `CosineAnnealingLR`, dropout of 0.25. The file picker carries over too.

## Results so far

Progress-report baselines: plain BCE, shared head, thresholds from 0.05, epoch chosen by validation macro F1, all 46 tags.

| Metric | CNN (scratch) | ResNet-50 |
| --- | --- | --- |
| Macro F1, 33 benchmark pairs | 0.362 | 0.479 |
| Micro F1, 33 pairs | 0.484 | 0.585 |
| Micro precision / recall, 33 pairs | 0.40 / 0.61 | 0.51 / 0.68 |
| Macro F1, curb ramps | 0.250 | 0.299 |

Across the 33 pairs, tags whose training rate is far above their test rate over-predict the most (Spearman 0.63 for ResNet-50). For example, `bumpy` is on 22.5% of training surface problems but only 6.7% of test ones, and gives 631 false positives against 77 true positives. On crosswalks, where `bumpy` has a similar rate in both splits, it gives 27 false positives against 21 true positives.

## Not implemented

Holding out one city to test generalisation, which the proposal lists as "if time permits". The city is the second part of each filename (`gsv-seattle-...`).

## References

X. Liu et al. Towards Fine-Grained Sidewalk Accessibility Assessment with Deep Learning: Initial Benchmarks and an Open Dataset. ASSETS, 2024. https://doi.org/10.1145/3663548.3688531
