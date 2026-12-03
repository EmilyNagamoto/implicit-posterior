"""Data module for training on a prior (QR / implicit-posterior setup).

Replaces ``ChesapeakeCVPRPriorDataModule``. It reads your own NAIP + prior rasters
with current torchgeo, and optionally high-res labels, which are used only for metrics.

Samples (after ``on_after_batch_transfer``), same keys as the old code plus ``valid``:
    image            (B, bands, H, W)  float, scaled to 0-1
    mask             (B, n_classes, H, W)  the prior: L1-normalised, smoothed, renormalised
    valid            (B, H, W)  bool, False where NAIP is nodata (all bands zero)
    high_res_labels  (B, H, W)  long, only if every pair in the split has labels;
                     0..n_classes-1, with ``n_classes`` as the ignore / nodata index

Example ``experiment.datamodule`` config (pilot: one pair, train only)::

    datamodule:
      root_dir: ${program.data_dir}
      pairs:
        pilot_tile:
          naip: naip/pilot_naip.tif
          prior: priors/pilot_prior.tif
          # labels: labels/pilot_labels.tif   # optional
      train_splits: [pilot_tile]
      val_splits: []
      test_splits: []
      patch_size: 128
      patches_per_tile: 400
      batch_size: 64
      num_workers: 4
      prior_smoothing_constant: 1e-4

Later, add more entries under ``pairs`` and list their names in the splits.
Run this file directly for a quick check of one pair (see ``__main__``).
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import rasterio
import torch
import torch.nn.functional as F
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader
from torchgeo.datasets import RasterDataset
from torchgeo.samplers import GridGeoSampler, RandomPatchSampler


class ImageRaster(RasterDataset):
    """Multiband imagery (NAIP), returned under the ``image`` key."""

    is_image = True


class FloatMaskRaster(RasterDataset):
    """A raster returned under the ``mask`` key as float32 (priors are probabilities,
    so they must not be cast to integer class labels)."""

    is_image = False
    dtype = torch.float32  # type: ignore[assignment]


def _collate(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Stack only the tensors we use; drop CRS / bounds metadata."""
    return {k: torch.stack([s[k] for s in samples]) for k in ("image", "mask")}


class PriorDataModule(LightningDataModule):
    """LightningDataModule for NAIP + prior (+ optional high-res labels)."""

    def __init__(
        self,
        pairs: dict[str, dict[str, str]],
        train_splits: list[str],
        val_splits: list[str] | None = None,
        test_splits: list[str] | None = None,
        root_dir: str = ".",
        patch_size: int = 128,
        patches_per_tile: int = 400,
        batch_size: int = 64,
        num_workers: int = 4,
        test_stride: int | None = None,
        prior_smoothing_constant: float = 1e-4,
        image_scale: float = 255.0,
        n_classes: int | None = None,
        label_map: dict[int, int] | None = None,
        res: float | None = None,
        seed: int | None = None,  # accepted for config compatibility; unused
        **kwargs: Any,
    ) -> None:
        """Initialize the data module.

        Args:
            pairs: name -> {"naip": path, "prior": path, optional "labels": path}
            train_splits / val_splits / test_splits: lists of names from ``pairs``.
                An empty list skips that stage.
            root_dir: prefix for relative paths in ``pairs``
            patch_size: patch size in pixels (train, val and test)
            patches_per_tile: random training patches per pair per epoch
            test_stride: grid stride for val/test (default: patch_size, as in the
                old code; use less than patch_size for overlapping windows)
            prior_smoothing_constant: additive smoothing applied to the prior
            image_scale: divide NAIP by this (255 for uint8)
            n_classes: prior channels; read from the first prior file if None
            label_map: raw label value -> class index (0-based). Anything unmapped
                becomes the ignore index (= n_classes). None: values below
                n_classes are kept as they are.
            res: optional resolution to resample to (same for every layer)
        """
        super().__init__()
        if kwargs:
            warnings.warn(f"PriorDataModule ignoring unused options: {sorted(kwargs)}")
        self.pairs = pairs
        self.train_splits = list(train_splits)
        self.val_splits = list(val_splits or [])
        self.test_splits = list(test_splits or [])
        for name in self.train_splits + self.val_splits + self.test_splits:
            if name not in pairs:
                raise KeyError(f"split names '{name}' but it is not defined in `pairs`")
        self.root_dir = root_dir
        self.patch_size = patch_size
        self.patches_per_tile = patches_per_tile
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.test_stride = test_stride or patch_size
        self.prior_smoothing_constant = prior_smoothing_constant
        self.image_scale = image_scale
        self.res = res
        self.n_classes = n_classes or self._count_prior_bands()
        self.ignore_index = self.n_classes
        self.lut = self._make_label_lut(label_map)
        self.train_dataset = self.val_dataset = self.test_dataset = None

    # ---- helpers ---------------------------------------------------------
    def _path(self, name: str, key: str) -> str:
        p = self.pairs[name][key]
        return p if os.path.isabs(p) else os.path.join(self.root_dir, p)

    def _count_prior_bands(self) -> int:
        first = (self.train_splits + self.val_splits + self.test_splits)[0]
        with rasterio.open(self._path(first, "prior")) as src:
            return int(src.count)

    def _make_label_lut(self, label_map: dict[int, int] | None) -> torch.Tensor:
        lut = torch.full((256,), self.ignore_index, dtype=torch.long)
        if label_map is None:
            lut[: self.n_classes] = torch.arange(self.n_classes)
        else:
            for raw, new in label_map.items():
                lut[int(raw)] = int(new)
        return lut

    def _has_labels(self, names: list[str]) -> bool:
        flags = [bool(self.pairs[n].get("labels")) for n in names]
        if any(flags) and not all(flags):
            raise ValueError(f"only some pairs in {names} have labels; all or none must")
        return all(flags)

    def _build(self, names: list[str]) -> Any:
        kw: dict[str, Any] = {} if self.res is None else {"res": self.res}
        ds = ImageRaster([self._path(n, "naip") for n in names], **kw)
        ds = ds & FloatMaskRaster([self._path(n, "prior") for n in names], **kw)
        if self._has_labels(names):
            ds = ds & FloatMaskRaster([self._path(n, "labels") for n in names], **kw)
        return ds

    def _loader(self, ds: Any, sampler: Any) -> DataLoader[Any]:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            collate_fn=_collate,
        )

    # ---- Lightning API ---------------------------------------------------
    def setup(self, stage: str | None = None) -> None:
        """Build datasets. Val/test are None when their split list is empty."""
        if stage in ("fit", None):
            if not self.train_splits:
                raise ValueError("train_splits is empty; nothing to train on")
            self.train_dataset = self._build(self.train_splits)
            if self.val_splits:
                self.val_dataset = self._build(self.val_splits)
        if stage in ("test", None) and self.test_splits:
            self.test_dataset = self._build(self.test_splits)

    def train_dataloader(self) -> DataLoader[Any]:
        """Random patches; `patches_per_tile` per pair per epoch."""
        length = self.patches_per_tile * len(self.train_splits)
        sampler = RandomPatchSampler(self.train_dataset, size=self.patch_size, length=length)
        return self._loader(self.train_dataset, sampler)

    def val_dataloader(self) -> Any:
        """Grid over the val pairs, so val_loss is comparable across epochs."""
        if self.val_dataset is None:
            return []
        sampler = GridGeoSampler(self.val_dataset, size=self.patch_size, stride=self.test_stride)
        return self._loader(self.val_dataset, sampler)

    def test_dataloader(self) -> Any:
        """Grid over the test pairs."""
        if self.test_dataset is None:
            return []
        sampler = GridGeoSampler(self.test_dataset, size=self.patch_size, stride=self.test_stride)
        return self._loader(self.test_dataset, sampler)

    def on_after_batch_transfer(self, batch: dict[str, torch.Tensor], dataloader_idx: int = 0) -> dict[str, torch.Tensor]:
        """Preprocess a whole batch (this is the old ``preprocess``, batched)."""
        image = batch["image"].float() / self.image_scale
        mask = batch["mask"].float()
        n = self.n_classes
        if mask.shape[1] not in (n, n + 1):
            raise RuntimeError(
                f"mask has {mask.shape[1]} channels, expected {n} (prior) or {n + 1} "
                "(prior + labels). Check that the layers were concatenated as expected."
            )
        prior = torch.nan_to_num(mask[:, :n], nan=0.0)
        prior = F.normalize(prior, p=1, dim=1)
        prior = F.normalize(prior + self.prior_smoothing_constant, p=1, dim=1)

        out = {
            "image": image,
            "mask": prior,
            "valid": batch["image"].sum(dim=1) > 0,
        }
        if mask.shape[1] == n + 1:
            raw = mask[:, n].round().long().clamp(0, 255)
            out["high_res_labels"] = self.lut.to(raw.device)[raw]
        return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Check the data module on one pair.")
    ap.add_argument("--naip", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--patch-size", type=int, default=128)
    args = ap.parse_args()

    pair = {"naip": args.naip, "prior": args.prior}
    if args.labels:
        pair["labels"] = args.labels
    dm = PriorDataModule(
        pairs={"check": pair}, train_splits=["check"], patch_size=args.patch_size,
        patches_per_tile=8, batch_size=4, num_workers=0,
    )
    dm.setup("fit")
    raw = next(iter(dm.train_dataloader()))
    print("n_classes (from prior bands):", dm.n_classes)
    for k, v in raw.items():
        print(f"raw {k}: shape={tuple(v.shape)} dtype={v.dtype} min={v.min():.4g} max={v.max():.4g}")
    rp = raw["mask"][:, : dm.n_classes]
    if rp.max() <= 1 and bool((rp == rp.round()).all()):
        print("WARNING: raw prior is all 0/1. If it should hold fractions, it was cast to integers.")
    out = dm.on_after_batch_transfer(raw)
    for k, v in out.items():
        print(f"out {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    s = out["mask"].sum(dim=1)
    print(f"prior sums to 1 across classes: {bool(torch.allclose(s, torch.ones_like(s), atol=1e-4))}")
    print(f"valid fraction: {out['valid'].float().mean():.3f}")
    if "high_res_labels" in out:
        print("label values:", torch.unique(out["high_res_labels"]).tolist())
