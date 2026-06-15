# U-Net Paper Summary

Paper: U-Net: Convolutional Networks for Biomedical Image Segmentation  
Authors: Olaf Ronneberger, Philipp Fischer, Thomas Brox  
Task: Biomedical image segmentation

## 1. Core Idea

U-Net is a fully convolutional network for biomedical image segmentation.

The main problem addressed by the paper is that biomedical segmentation often has very few annotated training images, but each pixel needs to be classified. U-Net solves this with:

1. A contracting path to capture context.
2. An expansive path to recover spatial localization.
3. Skip connections between matching resolution levels.
4. Strong data augmentation, especially elastic deformation.
5. Pixel-wise loss with optional weight maps to emphasize important regions such as borders between touching cells.

## 2. Architecture Overview

The network has a U-shaped structure.

### Contracting Path

The contracting path is the left side of U-Net.

Each block contains:

1. 3x3 convolution
2. ReLU
3. 3x3 convolution
4. ReLU
5. 2x2 max pooling with stride 2

At every downsampling step, the number of feature channels is doubled.

Channel progression in the original figure:

```text
1 -> 64 -> 128 -> 256 -> 512 -> 1024
```

The original paper uses unpadded 3x3 convolutions. This means feature maps become smaller after every convolution.

### Bottleneck

The bottom part contains two 3x3 convolutions with ReLU.

In the original architecture, the lowest level has 1024 channels.

### Expansive Path

The expansive path is the right side of U-Net.

Each upsampling block contains:

1. 2x2 up-convolution
2. Halving of feature channels
3. Crop the corresponding feature map from the contracting path
4. Concatenate the cropped contracting feature map with the upsampled feature map
5. 3x3 convolution
6. ReLU
7. 3x3 convolution
8. ReLU

Channel progression:

```text
1024 -> 512 -> 256 -> 128 -> 64
```

### Final Layer

The final layer is a 1x1 convolution.

It maps each 64-dimensional feature vector to the desired number of output classes.

For binary segmentation, the output channels can be:

```text
2 classes: background and foreground
```

or in a modern simplified version:

```text
1 channel with sigmoid
```

For faithful reproduction of the paper, use 2 output channels with softmax-style cross entropy.

## 3. Important Implementation Detail: Valid Convolution

The original U-Net uses valid convolution, meaning no padding is applied.

For a 3x3 convolution:

```text
H_out = H_in - 2
W_out = W_in - 2
```

Because of this, the output segmentation map is smaller than the input image.

Original example:

```text
Input: 572 x 572
Output: 388 x 388
```

This also means skip connection feature maps from the contracting path must be cropped before concatenation with the corresponding feature maps in the expansive path.

## 4. Skip Connection: Crop and Concatenate

Because valid convolutions shrink the feature maps, the feature maps from the contracting path are larger than those in the expansive path.

Therefore, before concatenation:

```text
contracting feature map -> center crop -> concatenate with upsampled feature map
```

This is a key difference from many modern U-Net tutorials, which use padding and do not need cropping.

## 5. Training Objective

The paper uses pixel-wise softmax followed by cross entropy loss.

The loss is weighted by a pixel-wise weight map.

Purpose of weight map:

1. Balance class frequencies.
2. Give higher weight to separation borders between touching cells.

The weight map formula is:

```text
w(x) = wc(x) + w0 * exp(-((d1(x) + d2(x))^2) / (2 * sigma^2))
```

where:

```text
wc(x): class balancing weight
d1(x): distance to the border of the nearest cell
d2(x): distance to the border of the second nearest cell
w0: border weight, paper uses 10
sigma: paper uses about 5 pixels
```

For the first implementation, the weighted loss can be optional. Start with normal CrossEntropyLoss, then add weighted loss later.

## 6. Data Augmentation

The paper strongly emphasizes data augmentation because biomedical datasets often contain very few annotated images.

Important augmentations:

1. Random shifts
2. Random rotations
3. Gray value variations
4. Elastic deformations

Elastic deformation is especially important in the paper.

The paper generates smooth random deformations using:

```text
coarse 3 x 3 grid
random displacement vectors
Gaussian distribution with 10 pixels standard deviation
bicubic interpolation to compute per-pixel displacement
```

For the first implementation, use simple augmentations first. Add elastic deformation later.

## 7. Inference Strategy: Overlap-Tile

The original network uses valid convolution, so border regions need additional context.

For large images, the paper uses an overlap-tile strategy:

1. Divide the large image into overlapping input tiles.
2. Predict only the valid central region for each tile.
3. Use mirroring to extrapolate missing context at image borders.
4. Stitch the predicted central regions together.

This is useful for large biomedical images that cannot fit into GPU memory.

For the first implementation, overlap-tile inference can be added after the basic model and training pipeline work.

## 8. Dataset Used in Paper

The paper evaluates U-Net on biomedical segmentation tasks.

Examples include:

1. EM segmentation challenge
2. ISBI cell tracking challenge
3. PhC-U373 cell segmentation
4. DIC-HeLa cell segmentation

For initial reproduction, it is acceptable to use a simpler public biomedical segmentation dataset or a small custom image-mask folder dataset.

## 9. Reproduction Priorities

The first goal is not to exactly reproduce all reported scores.

The first goal is:

```text
Implement a faithful PyTorch version of the original valid-convolution U-Net and verify that input 572 x 572 produces output 388 x 388.
```

Then implement:

```text
Dataset -> Loss -> Training loop -> Metrics -> One-batch overfit test -> Small experiment
```

## 10. Key Reproduction Pitfalls

1. Do not accidentally implement the modern padded U-Net if the goal is faithful reproduction.
2. Skip connections require center cropping.
3. Output size is smaller than input size.
4. Target masks must be cropped to match the output size.
5. CrossEntropyLoss expects output shape [B, C, H, W] and target shape [B, H, W].
6. For binary segmentation with 2 output classes, masks should contain class indices 0 and 1.
7. Elastic deformation and weight maps are important paper details, but they can be implemented after the basic pipeline works.
8. Always verify tensor shapes with tests before training.
