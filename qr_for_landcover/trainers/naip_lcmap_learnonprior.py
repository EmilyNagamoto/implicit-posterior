"""LightningModule for training on a prior (QR / implicit-posterior setup).

Replaces ``ChesapeakeCVPRPriorSegmentationTask``. The loss compares the model output q
with the prior. High-res labels are optional and used only for metrics.

Losses (``loss``): ``mse`` (q vs prior), ``qr_forward``, ``qr_reverse``.
The old ``nll`` option could never work (the target is a probability map) and is gone.

Always logged: ``{stage}_loss``, ``{stage}_agree_q_prior`` (argmax q == argmax prior),
``{stage}_agree_r_prior`` (argmax r == argmax prior, r = z(q) * prior), and during
training ``train_loss_epoch``, ``train_qbar_entropy`` and ``qbar/<class>`` (the class
marginal of q; a QR run that is collapsing shows up here first).
Logged only when the batch has ``high_res_labels``: ``{stage}_acc_q/_r``, ``{stage}_iou_q/_r``.

Example ``experiment.module`` config::

    module:
      n_classes: 8
      in_channels: 4
      segmentation_model: fcn          # fcn | fcn_batchnorm | unet | deeplabv3+
      loss: mse                        # mse | qr_forward | qr_reverse
      num_filters: 128
      learning_rate: 1e-4
      learning_rate_schedule_patience: 4
      output_smooth: 1e-4
      class_names: [Developed, Cropland, Grass/Shrub, Tree Cover, Water, Wetland, Ice/Snow, Barren]
      class_colors: [[255,50,50],[190,140,90],[230,240,210],[28,99,48],[0,112,255],[179,217,255],[255,255,255],[179,174,163]]
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from matplotlib.patches import Patch
from torch import Tensor
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex

# fcn.py and qr_losses.py live in ../scripts, relative to this file (not the cwd)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from fcn import FCN_modified, FCN_modified_batchnorm  # noqa: E402
from qr_losses import loss_on_prior_reversed_kl_simple, loss_on_prior_simple  # noqa: E402


def _mse(q: Tensor, prior: Tensor) -> Tensor:
    return F.mse_loss(q, prior)


LOSSES = {
    "mse": _mse,
    "qr_forward": loss_on_prior_simple,
    "qr_reverse": loss_on_prior_reversed_kl_simple,
}


def class_normalize(q: Tensor) -> Tensor:
    """z: q normalised over batch and space, per class (old F.normalize(dim=(0, 2, 3)))."""
    return q / q.sum(dim=(0, 2, 3), keepdim=True).clamp_min(1e-12)


def default_palette(n: int) -> np.ndarray:
    """n distinct RGB colours in 0-1, used when no class_colors are configured."""
    cmap = matplotlib.colormaps["tab10" if n <= 10 else "tab20"]
    return np.array([cmap(i % cmap.N)[:3] for i in range(n)])


def probs_to_rgb(p: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """(C, H, W) class probabilities -> (H, W, 3) colour blend (the old vis_lc)."""
    p = p / np.clip(p.sum(0, keepdims=True), 1e-12, None)
    return np.clip(np.einsum("chw,cd->hwd", p, colors), 0, 1)


def labels_to_rgb(lab: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """(H, W) integer labels -> (H, W, 3); the ignore index (= n_classes) is black."""
    lut = np.concatenate([colors, np.zeros((1, 3))])
    return lut[np.clip(lab, 0, len(colors))]


class PriorSegmentationTask(LightningModule):
    """Train a segmentation model whose target is a prior, not labels."""

    def __init__(
        self,
        n_classes: int,
        in_channels: int = 4,
        segmentation_model: str = "fcn",
        loss: str = "mse",
        learning_rate: float = 1e-3,
        learning_rate_schedule_patience: int = 4,
        monitor: str = "val_loss",
        num_filters: int = 128,
        output_smooth: float = 1e-4,
        encoder_name: str = "resnet18",
        encoder_weights: str | None = None,
        class_names: list[str] | None = None,
        class_colors: list[list[int]] | None = None,
        vis_every_n_epochs: int = 5,
        n_val_vis_batches: int = 2,
        figure_dir: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the module.

        Args:
            n_classes: prior channels (must match the datamodule's ``n_classes``)
            monitor: metric the LR scheduler watches. ``val_loss`` when there is a
                validation split, otherwise ``train_loss_epoch`` (train.py sets this).
            vis_every_n_epochs: training figure frequency (first batch of the epoch)
            n_val_vis_batches: validation batches to render figures for each epoch
            class_names / class_colors: for plots and ``qbar/*`` logging; colours are
                RGB 0-255. Defaults: ``class_<i>`` and a matplotlib palette.
        """
        super().__init__()
        self.save_hyperparameters()
        if kwargs:
            warnings.warn(f"PriorSegmentationTask ignoring unused options: {sorted(kwargs)}")
        if loss not in LOSSES:
            raise ValueError(f"loss '{loss}' is not valid; choose from {sorted(LOSSES)}")
        self.loss_fn = LOSSES[loss]

        self.class_names = class_names or [f"class_{i}" for i in range(n_classes)]
        if class_colors is None:
            self.palette = default_palette(n_classes)
        else:
            self.palette = np.array(class_colors, dtype=float)[:, :3] / 255.0
        if len(self.class_names) != n_classes or len(self.palette) != n_classes:
            raise ValueError("class_names / class_colors must each have n_classes entries")

        self._build_model()
        self._make_metrics()
        self._vis_cache: dict[str, np.ndarray] | None = None

    # ---- setup -----------------------------------------------------------
    def _build_model(self) -> None:
        h = self.hparams
        if h.segmentation_model in ("fcn", "fcn_batchnorm"):
            cls = FCN_modified if h.segmentation_model == "fcn" else FCN_modified_batchnorm
            self.model = cls(
                in_channels=h.in_channels,
                classes=h.n_classes,
                num_filters=h.num_filters,
                output_smooth=h.output_smooth,
                log_outputs=False,
            )
            self.smooth_in_forward = False  # the FCN smooths and normalises itself
            self.pad = 5  # receptive-field radius of five 3x3 convs
        elif h.segmentation_model in ("unet", "deeplabv3+"):
            import segmentation_models_pytorch as smp

            cls = smp.Unet if h.segmentation_model == "unet" else smp.DeepLabV3Plus
            self.model = cls(
                encoder_name=h.encoder_name,
                encoder_weights=h.encoder_weights,
                in_channels=h.in_channels,
                classes=h.n_classes,
            )
            self.smooth_in_forward = True
            self.pad = 0
        else:
            raise ValueError(f"segmentation_model '{h.segmentation_model}' is not valid")

    def _make_metrics(self) -> None:
        # n + 1 classes with ignore_index = n: the label datamodule marks nodata as n
        n = self.hparams.n_classes
        metrics = {}
        for stage in ("train", "val", "test"):
            for which in ("q", "r"):
                metrics[f"{stage}_acc_{which}"] = MulticlassAccuracy(
                    num_classes=n + 1, ignore_index=n, average="micro"
                )
                metrics[f"{stage}_iou_{which}"] = MulticlassJaccardIndex(
                    num_classes=n + 1, ignore_index=n
                )
        self.metrics = nn.ModuleDict(metrics)

    # ---- model -----------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        """Per-pixel class probabilities q (smoothed, so strictly positive)."""
        q = self.model(x)
        if self.smooth_in_forward:
            q = F.normalize(q.softmax(1) + self.hparams.output_smooth, p=1, dim=1)
        return q

    def _crop(self, x: Tensor) -> Tensor:
        p = self.pad
        return x if p == 0 else x[..., p:-p, p:-p]

    # ---- steps -----------------------------------------------------------
    def _step(self, batch: dict[str, Tensor], stage: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        n = self.hparams.n_classes
        if batch["mask"].shape[1] != n:
            raise ValueError(f"prior has {batch['mask'].shape[1]} channels but n_classes={n}")
        bs = batch["image"].shape[0]
        prior = self._crop(batch["mask"])
        q = self._crop(self(batch["image"]))
        loss = self.loss_fn(q, prior)

        with torch.no_grad():
            r = F.normalize(class_normalize(q) * prior, p=1, dim=1)
            q_hard, r_hard, p_hard = q.argmax(1), r.argmax(1), prior.argmax(1)
            ## baseline for the agreement metrics: always predicting the prior's top class scores this:
            top_frac = p_hard.flatten().bincount(minlength=n).max().float() / p_hard.numel()
            self.log(f"{stage}_prior_top_class_frac", top_frac, on_step=False, on_epoch=True, batch_size=bs)
            for which, hard in (("q", q_hard), ("r", r_hard)):
                agree = (hard == p_hard).float().mean()
                self.log(f"{stage}_agree_{which}_prior", agree, on_step=False, on_epoch=True, batch_size=bs)
            if "high_res_labels" in batch:
                y = self._crop(batch["high_res_labels"])
                for which, hard in (("q", q_hard), ("r", r_hard)):
                    for kind in ("acc", "iou"):
                        metric = self.metrics[f"{stage}_{kind}_{which}"]
                        metric(hard, y)
                        self.log(f"{stage}_{kind}_{which}", metric, on_step=False, on_epoch=True)
        return loss, q, r, prior

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        """One training step."""
        loss, q, r, prior = self._step(batch, "train")
        bs = batch["image"].shape[0]
        self.log("train_loss", loss, on_step=True, on_epoch=False, batch_size=bs)
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, batch_size=bs)
        with torch.no_grad():
            qbar = q.mean(dim=(0, 2, 3))
            entropy = -(qbar * qbar.log()).sum()
            self.log("train_qbar_entropy", entropy, on_step=True, on_epoch=False, batch_size=bs)
            for i, name in enumerate(self.class_names):
                key = "qbar/" + name.replace("/", "_").replace(" ", "_")
                self.log(key, qbar[i], on_step=True, on_epoch=False, batch_size=bs)
            pbar = prior.mean(dim=(0, 2, 3))
            for i, name in enumerate(self.class_names):
                key = "pbar/" + name.replace("/", "_").replace(" ", "_")
                self.log(key, pbar[i], on_step=True, on_epoch=False, batch_size=bs)
        if batch_idx == 0 and self.current_epoch % self.hparams.vis_every_n_epochs == 0:
            self._vis_cache = self._pack(batch, q, r, prior)
        return loss

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        """One validation step."""
        loss, q, r, prior = self._step(batch, "val")
        self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=batch["image"].shape[0])
        if batch_idx < self.hparams.n_val_vis_batches:
            self._log_figure(f"val/{batch_idx}", self._render(self._pack(batch, q, r, prior)))

    def test_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        """One test step."""
        loss, _, _, _ = self._step(batch, "test")
        self.log("test_loss", loss, on_step=False, on_epoch=True, batch_size=batch["image"].shape[0])

    def on_train_epoch_end(self) -> None:
        """Log the figure cached from this epoch's first batch, if any."""
        if self._vis_cache is not None:
            self._log_figure("train/0", self._render(self._vis_cache))
            self._vis_cache = None

    # ---- figures ---------------------------------------------------------
    def _pack(self, batch: dict[str, Tensor], q: Tensor, r: Tensor, prior: Tensor) -> dict[str, np.ndarray]:
        out = {
            "image": self._crop(batch["image"])[0, :3].float().cpu().numpy(),
            "prior": prior[0].float().cpu().numpy(),
            "q": q[0].detach().float().cpu().numpy(),
            "r": r[0].float().cpu().numpy(),
        }
        if "high_res_labels" in batch:
            out["labels"] = self._crop(batch["high_res_labels"])[0].cpu().numpy()
        return out

    def _render(self, d: dict[str, np.ndarray]) -> plt.Figure:
        panels = [
            ("NAIP", np.clip(np.moveaxis(d["image"], 0, -1), 0, 1)),
            ("prior", probs_to_rgb(d["prior"], self.palette)),
            ("q (model)", probs_to_rgb(d["q"], self.palette)),
            ("r = z(q) * prior", probs_to_rgb(d["r"], self.palette)),
        ]
        if "labels" in d:
            panels.append(("high-res labels", labels_to_rgb(d["labels"], self.palette)))
        fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4))
        for ax, (title, img) in zip(axs, panels):
            ax.imshow(img, interpolation="none")
            ax.set_title(title)
            ax.axis("off")
        handles = [Patch(facecolor=self.palette[i], edgecolor="gray", label=name)
                   for i, name in enumerate(self.class_names)]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 9), fontsize=8, frameon=False)
        fig.subplots_adjust(bottom=0.14)
        return fig

    def _log_figure(self, tag: str, fig: plt.Figure) -> None:
        exp = getattr(self.logger, "experiment", None)
        try:
            if self.hparams.figure_dir:
                os.makedirs(self.hparams.figure_dir, exist_ok=True)
                name = f"{tag.replace('/', '_')}_epoch{self.current_epoch:03d}.png"
                fig.savefig(os.path.join(self.hparams.figure_dir, name), dpi=100, bbox_inches="tight")
            if exp is not None and hasattr(exp, "add_figure"):  # TensorBoard
                exp.add_figure(tag, fig, global_step=self.global_step)
            elif exp is not None and type(exp).__module__.startswith("wandb"):  # Weights & Biases
                import wandb

                exp.log({tag: wandb.Image(fig), "trainer/global_step": self.global_step})
        finally:
            plt.close(fig)

    # ---- optimiser -------------------------------------------------------
    def configure_optimizers(self) -> dict[str, Any]:
        """Adam with ReduceLROnPlateau on ``monitor`` (same as the old code)."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hparams.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, patience=self.hparams.learning_rate_schedule_patience)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": self.hparams.monitor}}


if __name__ == "__main__":
    # Quick check on random tensors (no data files needed): every loss runs and backprops.
    torch.manual_seed(0)
    n = 8
    for loss_name in LOSSES:
        task = PriorSegmentationTask(n_classes=n, loss=loss_name, num_filters=16)
        x = torch.rand(2, 4, 64, 64)
        prior = F.normalize(F.normalize(torch.rand(2, n, 64, 64), p=1, dim=1) + 1e-4, p=1, dim=1)
        q = task._crop(task(x))
        loss = task.loss_fn(q, task._crop(prior))
        loss.backward()
        print(f"{loss_name:11s} q={tuple(q.shape)} loss={loss.item():.5f} q_sums_to_1={bool(torch.allclose(q.sum(1), torch.ones_like(q[:, 0]), atol=1e-4))}")
