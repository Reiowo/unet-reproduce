from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets.segmentation_dataset import SegmentationDataset


def _write_image(path: Path, values: np.ndarray) -> None:
    Image.fromarray(values.astype(np.uint8)).save(path)


def test_dataset_reads_image_mask_pair_from_default_folders(tmp_path: Path) -> None:
    image_dir = tmp_path / "data" / "images"
    mask_dir = tmp_path / "data" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    _write_image(image_dir / "sample.png", np.array([[0, 127], [255, 64]]))
    _write_image(mask_dir / "sample.png", np.array([[0, 255], [1, 0]]))

    dataset = SegmentationDataset(root=tmp_path)
    image, mask = dataset[0]

    assert len(dataset) == 1
    assert image.shape == (1, 2, 2)
    assert image.dtype == torch.float32
    assert torch.all(image >= 0)
    assert torch.all(image <= 1)
    assert torch.isclose(image[0, 0, 0], torch.tensor(0.0))
    assert torch.isclose(image[0, 1, 0], torch.tensor(1.0))

    assert mask.shape == (2, 2)
    assert mask.dtype == torch.long
    assert torch.equal(mask, torch.tensor([[0, 1], [1, 0]], dtype=torch.long))


def test_dataset_matches_files_by_sorted_stem(tmp_path: Path) -> None:
    image_dir = tmp_path / "data" / "images"
    mask_dir = tmp_path / "data" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    _write_image(image_dir / "b.png", np.full((2, 2), 20))
    _write_image(mask_dir / "b.png", np.zeros((2, 2)))
    _write_image(image_dir / "a.png", np.full((2, 2), 10))
    _write_image(mask_dir / "a.png", np.ones((2, 2)))

    dataset = SegmentationDataset(root=tmp_path)
    image, mask = dataset[0]

    assert image.shape == (1, 2, 2)
    assert torch.isclose(image.mean(), torch.tensor(10 / 255))
    assert torch.equal(mask, torch.ones((2, 2), dtype=torch.long))


def test_dataset_rejects_unmatched_stems(tmp_path: Path) -> None:
    image_dir = tmp_path / "data" / "images"
    mask_dir = tmp_path / "data" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    _write_image(image_dir / "image_only.png", np.zeros((2, 2)))
    _write_image(mask_dir / "mask_only.png", np.zeros((2, 2)))

    with pytest.raises(ValueError, match="stems must match"):
        SegmentationDataset(root=tmp_path)

