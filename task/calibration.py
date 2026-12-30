import warnings
from collections.abc import Callable

import lightning as L
import torch
from timm.optim import create_optimizer_v2
from torch import nn, optim
from torchmetrics import MeanMetric

from configs.config_models import CalibrationTrainConfig
from models import ModelImplem


def gaussian_heatmaps(
    points: torch.Tensor,
    mask: torch.Tensor,
    size: tuple[int, int],
    sigma: float,
) -> torch.Tensor:
    """(B, C, K, 2) normalized x, y and (B, C, K) mask -> (B, C, H, W)."""
    h, w = size
    xs = torch.arange(w, device=points.device, dtype=torch.float32)
    ys = torch.arange(h, device=points.device, dtype=torch.float32)

    gx = torch.exp(-((xs - points[..., 0:1] * w) ** 2) / (2 * sigma**2))
    gy = torch.exp(-((ys - points[..., 1:2] * h) ** 2) / (2 * sigma**2))
    gx = gx * mask[..., None]

    heatmaps = gy[..., :, None] * gx[..., None, :]  # (B, C, K, H, W)
    return heatmaps.amax(dim=2)


class BasicCalibration(L.LightningModule):
    """Heatmap regression for the keypoint and line models.

    Batch:
        image:        (B, 3, H, W)
        points:       (B, C, K, 2), normalized. K=1 keypoints, K=2 lines.
        mask:         (B, C, K), True where the point exists.
        channel_mask: (B, C), optional. False = unknown, excluded from loss.

    The model returns logits (B, C, H/stride, W/stride), plus one trailing
    background channel when background=True.
    """

    def __init__(
        self,
        config: CalibrationTrainConfig,
    ):
        super().__init__()
        self.config = config
        self.preprocessing = None
        self.metrics = nn.ModuleDict(
            {
                f"{stage}_{name}": MeanMetric()
                for stage in ("val", "test")
                for name in ("l2_px", "precision", "recall")
            }
        )

    def select_model(
        self, model: ModelImplem, preprocessing: Callable | None = None
    ):
        self.model = model
        self.model.train(True)
        self.preprocessing = preprocessing

    def forward(self, x):
        x = self.preprocessing(x) if self.preprocessing else x
        return self.model(x)

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        logits = self(batch["image"]).float()
        points = batch["points"]
        inside = ((points >= 0) & (points <= 1)).all(dim=-1)
        mask = batch["mask"] & inside

        target = gaussian_heatmaps(
            points, mask, logits.shape[-2:], self.config.sigma
        )
        channel_mask = batch.get("channel_mask")
        if channel_mask is None:
            channel_mask = torch.ones_like(mask[..., 0])

        if self.config.background:
            bg = 1.0 - target.amax(dim=1, keepdim=True)
            target = torch.cat([target, bg], dim=1)
            channel_mask = nn.functional.pad(channel_mask, (0, 1), value=True)
            probs = logits.softmax(dim=1)
        else:
            probs = logits.sigmoid()

        if probs.shape != target.shape:
            raise ValueError(
                f"Model output {tuple(probs.shape)} does not match "
                f"target {tuple(target.shape)}"
            )

        per_channel = (probs - target).square().mean(dim=(-2, -1))
        weights = channel_mask.float()
        loss = (per_channel * weights).sum() / weights.sum().clamp(min=1.0)

        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            batch_size=len(logits),
            sync_dist=stage != "train",
        )
        if stage != "train":
            num_channels = points.shape[1]
            self._update_metrics(
                stage,
                probs[:, :num_channels].detach(),
                points,
                mask,
                channel_mask[:, :num_channels],
                batch["image"].shape[-2:],
            )
        return loss

    def _update_metrics(
        self, stage, probs, points, mask, channel_mask, image_size
    ):
        """Scores the highest peak of each channel against its nearest GT."""
        h, w = probs.shape[-2:]
        conf, index = probs.flatten(2).max(dim=-1)
        pred = torch.stack([(index % w) / w, (index // w) / h], dim=-1)

        scale = pred.new_tensor([image_size[1], image_size[0]])
        dist = ((pred[:, :, None] - points) * scale).norm(dim=-1)
        dist = dist.masked_fill(~mask, float("inf")).amin(dim=-1)

        present = mask.any(dim=-1) & channel_mask
        detected = (conf > self.config.conf_threshold) & channel_mask
        correct = detected & (dist <= self.config.dist_threshold)

        for name, values, select in (
            ("l2_px", dist, present),
            ("precision", correct.float(), detected),
            ("recall", correct.float(), present),
        ):
            metric = self.metrics[f"{stage}_{name}"]
            if select.any():
                metric.update(values[select])
            self.log(f"{stage}/{name}", metric, on_step=False, on_epoch=True)

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        start_lr = (
            self.config.base_lr
            * self.config.batch_size
            / self.config.base_batch_size
            if self.config.linear_scaling_lr
            else self.config.start_lr
        )
        if (
            "lamb" in self.config.optimizer.lower()
            and self.config.batch_size < 2048
        ):
            warnings.warn(
                f"LAMB is designed for large-batch training (≥2048). "
                f"Current batch_size={self.config.batch_size}.",
                UserWarning,
            )

        optimizer = create_optimizer_v2(
            self.parameters(),
            opt=self.config.optimizer,
            lr=start_lr,
            **self.config.optimizer_params,
        )
        if self.config.lr_scheduler == "plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=self.config.plateau_factor,
                patience=self.config.plateau_patience,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                },
            }

        warmup_epochs = max(1, min(int(self.config.epochs * 0.1), 5))
        main_epochs = max(1, self.config.epochs - warmup_epochs)

        match self.config.lr_scheduler:
            case "cosine":
                main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=main_epochs
                )
            case "step":
                main_scheduler = optim.lr_scheduler.StepLR(
                    optimizer, step_size=max(1, main_epochs // 3)
                )
            case other:
                raise ValueError(f"Unknown lr_scheduler: {other}")

        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_epochs
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_epochs],
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
