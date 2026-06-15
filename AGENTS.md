# AGENTS.md

## Project Goal

This project reproduces the core method from:

```text
U-Net: Convolutional Networks for Biomedical Image Segmentation
```

The goal is to implement a faithful PyTorch version of the original U-Net architecture and build a minimal biomedical image segmentation training pipeline.

The first target is:

```text
Input:  [B, 1, 572, 572]
Output: [B, 2, 388, 388]
```

This confirms that the original valid-convolution U-Net has been implemented correctly.

## Important Paper Details

Follow these details unless explicitly told otherwise:

1. Use valid 3x3 convolutions with `padding=0`.
2. Use ReLU after each 3x3 convolution.
3. Use 2x2 max pooling with stride 2 in the contracting path.
4. Double the number of channels after each downsampling step.
5. Use 2x2 up-convolution in the expansive path.
6. Halve the number of channels after each up-convolution.
7. Use crop-and-concat skip connections.
8. Use a final 1x1 convolution to map 64 channels to the number of classes.
9. For faithful reproduction, use `num_classes=2` for binary segmentation.
10. The model output is smaller than the input because the original paper uses unpadded convolutions.

## Implementation Rules

Do not make broad changes without first explaining the plan.

Prefer small, testable steps.

After editing code, run the smallest relevant test.

Do not add unnecessary dependencies.

Do not silently switch to a modern padded U-Net unless explicitly requested.

If the paper is ambiguous, record the assumption in:

```text
notes/experiment_log.md
```

When making changes, always report:

1. Files changed
2. Why they changed
3. Tests run
4. Test results
5. Remaining issues

## Development Order

Follow this order:

1. Project skeleton
2. Valid-convolution U-Net model
3. Shape tests
4. Dataset
5. Loss
6. Metrics
7. Training script
8. One-batch overfit script
9. Weighted loss and weight maps
10. Elastic deformation
11. Overlap-tile inference

## Validation Requirements

Before moving to training, verify:

```python
x = torch.randn(1, 1, 572, 572)
y = model(x)
assert y.shape == (1, 2, 388, 388)
```

Before full experiments, verify:

1. Dataset can read one image-mask pair.
2. Model forward works.
3. Loss computes without shape mismatch.
4. Backward pass works.
5. One-batch overfit test shows decreasing loss.

## Coding Style

Use clear PyTorch code.

Prefer readable modules over clever abstractions.

Write shape comments for important tensors.

Use type hints where practical.

Use `pathlib.Path` for file paths.

Keep scripts runnable from the project root.

## Testing

Use pytest.

Run tests with:

```bash
python -m pytest tests
```

For model-only tests:

```bash
python -m pytest tests/test_model_forward.py tests/test_crop.py
```

## Dependency Policy

Start with minimal dependencies:

```text
torch
torchvision
numpy
Pillow
matplotlib
pytest
tqdm
```

Only add new dependencies after explaining why they are needed.

## First Task

Before writing code, read:

```text
notes/paper_summary.md
notes/reproduction_plan.md
AGENTS.md
```

Then summarize the plan and wait for confirmation.
