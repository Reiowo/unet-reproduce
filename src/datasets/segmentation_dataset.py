from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Image-mask segmentation dataset matched by filename stem."""

    def __init__(
        self,
        root: str | Path = ".",
        image_dir: str | Path = "data/images",
        mask_dir: str | Path = "data/masks",
    ) -> None:
        self.root = Path(root)
        self.image_dir = self._resolve_dir(image_dir)
        self.mask_dir = self._resolve_dir(mask_dir)
        self.pairs = self._collect_pairs()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]

        image = Image.open(image_path).convert("L")
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).unsqueeze(0)

        mask = Image.open(mask_path).convert("L")
        mask_array = np.asarray(mask)
        mask_tensor = torch.from_numpy((mask_array > 0).astype(np.int64))

        return image_tensor, mask_tensor

    def _resolve_dir(self, directory: str | Path) -> Path:
        path = Path(directory)
        if path.is_absolute():
            return path
        return self.root / path

    def _collect_pairs(self) -> list[tuple[Path, Path]]:
        image_paths = self._files_by_stem(self.image_dir)
        mask_paths = self._files_by_stem(self.mask_dir)

        missing_masks = sorted(set(image_paths) - set(mask_paths))
        missing_images = sorted(set(mask_paths) - set(image_paths))
        if missing_masks or missing_images:
            raise ValueError(
                "Image and mask stems must match. "
                f"Missing masks for: {missing_masks}. Missing images for: {missing_images}."
            )

        return [(image_paths[stem], mask_paths[stem]) for stem in sorted(image_paths)]

    @staticmethod
    def _files_by_stem(directory: Path) -> dict[str, Path]:
        if not directory.exists():
            raise FileNotFoundError(f"Directory does not exist: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"Expected a directory: {directory}")

        files: dict[str, Path] = {}
        for path in sorted(p for p in directory.iterdir() if p.is_file()):
            if path.stem in files:
                raise ValueError(f"Multiple files share stem '{path.stem}' in {directory}")
            files[path.stem] = path
        return files

