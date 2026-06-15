# U-Net Reproduction Plan

## 1. Project Goal

Reproduce the core method from the paper:

```text
U-Net: Convolutional Networks for Biomedical Image Segmentation
```

The goal is to implement a PyTorch version of the original U-Net architecture and build a minimal training pipeline for biomedical image segmentation.

The first milestone is not to reproduce the exact leaderboard results.

The first milestone is:

```text
Input tensor shape:  [B, 1, 572, 572]
Output tensor shape: [B, 2, 388, 388]
```

This checks whether the valid-convolution architecture and crop-and-concat skip connections are implemented correctly.

## 2. Target Framework

Use:

```text
Python 3.10+
PyTorch
torchvision
numpy
Pillow
matplotlib
pytest
tqdm
```

Optional later:

```text
scipy
opencv-python
albumentations
```

## 3. Recommended Project Structure

```text
unet-reproduce/
├── AGENTS.md
├── README.md
├── requirements.txt
├── paper/
│   └── U-Net.pdf
├── notes/
│   ├── paper_summary.md
│   ├── reproduction_plan.md
│   └── experiment_log.md
├── src/
│   ├── __init__.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── segmentation_dataset.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── unet_valid.py
│   ├── losses/
│   │   ├── __init__.py
│   │   └── weighted_cross_entropy.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── segmentation_metrics.py
│   └── utils/
│       ├── __init__.py
│       ├── crop.py
│       └── seed.py
├── scripts/
│   ├── train.py
│   ├── predict.py
│   └── overfit_one_batch.py
├── tests/
│   ├── test_model_forward.py
│   ├── test_crop.py
│   └── test_loss.py
├── data/
│   ├── images/
│   └── masks/
└── outputs/
```

## 4. Stage 1: Create Project Skeleton

Tasks:

1. Create the project directories.
2. Create README.md.
3. Create requirements.txt.
4. Create placeholder Python modules.
5. Add basic import checks.

Acceptance criteria:

```bash
python -m pytest tests
```

should run without import errors.

## 5. Stage 2: Implement Original Valid-Convolution U-Net

Implement:

```text
src/models/unet_valid.py
```

Required modules:

1. DoubleConv
2. Down
3. Up
4. center_crop
5. UNetValid

Architecture details:

Contracting path:

```text
Input channels: 1
64 channels: two 3x3 valid conv + ReLU
MaxPool 2x2
128 channels: two 3x3 valid conv + ReLU
MaxPool 2x2
256 channels: two 3x3 valid conv + ReLU
MaxPool 2x2
512 channels: two 3x3 valid conv + ReLU
MaxPool 2x2
1024 channels: two 3x3 valid conv + ReLU
```

Expansive path:

```text
UpConv 1024 -> 512
Crop and concat with contracting 512 feature map
Two 3x3 valid conv + ReLU

UpConv 512 -> 256
Crop and concat with contracting 256 feature map
Two 3x3 valid conv + ReLU

UpConv 256 -> 128
Crop and concat with contracting 128 feature map
Two 3x3 valid conv + ReLU

UpConv 128 -> 64
Crop and concat with contracting 64 feature map
Two 3x3 valid conv + ReLU
```

Final layer:

```text
1x1 conv: 64 -> num_classes
```

Default parameters:

```text
in_channels = 1
num_classes = 2
```

Important:

Use `padding=0` for 3x3 convolutions.

Acceptance criteria:

```python
import torch
from src.models.unet_valid import UNetValid

model = UNetValid(in_channels=1, num_classes=2)
x = torch.randn(1, 1, 572, 572)
y = model(x)

assert y.shape == (1, 2, 388, 388)
```

## 6. Stage 3: Add Shape and Crop Tests

Create:

```text
tests/test_model_forward.py
tests/test_crop.py
```

Test cases:

1. Input 572 x 572 gives output 388 x 388.
2. Batch size 2 also works.
3. center_crop returns the correct target size.
4. skip connection concatenation does not raise shape errors.

Run:

```bash
python -m pytest tests/test_model_forward.py tests/test_crop.py
```

## 7. Stage 4: Implement Dataset

Create:

```text
src/datasets/segmentation_dataset.py
```

Dataset assumptions:

```text
data/images/
data/masks/
```

Each image should have a matching mask with the same filename stem.

For example:

```text
data/images/img001.png
data/masks/img001.png
```

Dataset output:

```python
image: torch.FloatTensor with shape [1, H, W]
mask: torch.LongTensor with shape [H, W]
```

Image processing:

1. Convert image to grayscale.
2. Normalize to [0, 1].
3. Convert to tensor.

Mask processing:

1. Convert mask to integer class labels.
2. Background = 0
3. Foreground = 1

Important:

Because the model output is smaller than the input, either:

1. Crop the target mask inside the training loop to match the output size, or
2. Make dataset return both full mask and cropped mask.

Recommended first implementation:

```text
Crop mask in training loop based on model output shape.
```

## 8. Stage 5: Implement Loss

First version:

```python
torch.nn.CrossEntropyLoss()
```

Use:

```text
logits shape: [B, 2, H_out, W_out]
target shape: [B, H_out, W_out]
```

Later version:

```text
weighted cross entropy with pixel-wise weight map
```

Do not implement weight map first. Keep the first training pipeline simple.

## 9. Stage 6: Implement Metrics

Create:

```text
src/metrics/segmentation_metrics.py
```

Implement:

1. Dice score
2. IoU score
3. Pixel accuracy

For two-class segmentation:

```python
pred = logits.argmax(dim=1)
```

Then compare with target mask.

## 10. Stage 7: Implement Training Script

Create:

```text
scripts/train.py
```

Requirements:

1. Load dataset from `data/images` and `data/masks`.
2. Build UNetValid.
3. Use CrossEntropyLoss.
4. Use SGD or Adam.
5. Crop target masks to match output logits.
6. Save checkpoints to `outputs/checkpoints`.
7. Log training loss.
8. Save basic loss curve.

Suggested initial hyperparameters:

```text
optimizer: Adam
learning rate: 1e-4
batch size: 1
epochs: 10
```

The original paper used SGD in Caffe, large input tiles, batch size 1, and high momentum. For first PyTorch implementation, Adam is acceptable for easier debugging.

After the pipeline works, add an option for:

```text
SGD with momentum 0.99
```

## 11. Stage 8: One-Batch Overfit Test

Create:

```text
scripts/overfit_one_batch.py
```

Goal:

Check whether the model can overfit a single image-mask pair.

Expected behavior:

```text
loss should decrease clearly over iterations
Dice or IoU should improve
```

This test is more important than full training at the beginning.

Acceptance criteria:

1. Script runs without shape errors.
2. Loss decreases.
3. Output prediction image is saved to `outputs/`.

## 12. Stage 9: Add Paper-Specific Details

Only after the basic version works, add:

1. Weighted cross entropy.
2. Pixel-wise weight map.
3. Class-frequency balancing.
4. Border emphasis between touching cells.
5. Elastic deformation.
6. Overlap-tile inference.
7. Mirroring at image borders.
8. SGD with momentum 0.99.

## 13. Stage 10: Experiment Log

Create:

```text
notes/experiment_log.md
```

Every experiment should record:

```text
Date:
Dataset:
Model:
Input size:
Output size:
Loss:
Optimizer:
Learning rate:
Batch size:
Epochs:
Augmentation:
Result:
Problem:
Next step:
```

## 14. First Prompt for Codex

Use this prompt first:

```text
Please read AGENTS.md, notes/paper_summary.md, and notes/reproduction_plan.md.
Do not modify any files yet.

Summarize:
1. The reproduction goal
2. The expected U-Net architecture
3. The implementation stages
4. The first coding step you recommend

Wait for my confirmation before editing files.
```

## 15. Second Prompt for Codex

After confirming Codex's understanding, use:

```text
Now implement Stage 1 and Stage 2 only.

Tasks:
1. Create the project skeleton if missing.
2. Implement src/models/unet_valid.py.
3. Implement center_crop.
4. Add tests/test_model_forward.py.
5. Verify that input [1, 1, 572, 572] produces output [1, 2, 388, 388].

Important rules:
- Use valid 3x3 convolutions with padding=0.
- Use crop and concat skip connections.
- Do not implement dataset or training yet.
- Run the relevant tests.
- Report every file you changed.
```

## 16. Definition of Done for MVP

The MVP is done when:

1. `UNetValid` is implemented.
2. Input `[1, 1, 572, 572]` gives output `[1, 2, 388, 388]`.
3. Dataset can read image-mask pairs.
4. One batch can run through model, loss, backward, optimizer step.
5. One-batch overfit script shows decreasing loss.
6. Basic prediction image can be saved.
