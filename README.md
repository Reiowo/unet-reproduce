# U-Net Reproduction

This project reproduces the valid-convolution U-Net architecture from:

**U-Net: Convolutional Networks for Biomedical Image Segmentation**

The first architecture check is:

```text
Input:  [B, 1, 572, 572]
Output: [B, 2, 388, 388]
```

## Project Layout

```text
unet-reproduce/
├── AGENTS.md
├── data/
│   ├── images/
│   └── masks/
├── notes/
├── outputs/
├── scripts/
│   └── train.py
├── src/
└── tests/
```

## Local Setup

Install dependencies in your Python environment:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
python -m pytest tests
```

## Data Format

Place grayscale or RGB image files in:

```text
data/images/
```

Place matching binary mask files in:

```text
data/masks/
```

Images and masks are matched by filename stem:

```text
data/images/sample001.png
data/masks/sample001.png
```

The dataset returns full-size masks. During training, masks are center-cropped to match the valid-convolution U-Net output.

## Train Locally

From the project root:

```bash
python scripts/train.py
```

Useful options:

```bash
python scripts/train.py --epochs 10 --batch-size 1 --lr 1e-4 --device auto
```

The script saves checkpoints to:

```text
outputs/checkpoints/
```

It saves the loss curve to:

```text
outputs/loss_curve.png
```

## Google Colab

Upload or clone this project into Colab, then install dependencies:

```bash
%cd /content/unet-reproduce
!pip install -r requirements.txt
```

Put your data in:

```text
/content/unet-reproduce/data/images/
/content/unet-reproduce/data/masks/
```

Then run:

```bash
!python scripts/train.py --epochs 10 --batch-size 1 --device auto
```

Colab GPU will be used automatically when CUDA is available. Checkpoints and the loss curve will be written under `outputs/`.
