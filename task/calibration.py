import warnings
from collections.abc import Callable

import lightning as L
import torch
from timm.optim import create_optimizer_v2
from torch import nn, optim

from configs.config_models import CalibrationTrainConfig
from models import ModelImplem
from utils.metrics import KeypointL2Metric
from utils.visualize import plot_prediction_overlays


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
        self._val_vis_batch: tuple | None = None
        self.metrics = nn.ModuleDict(
            {
                stage: KeypointL2Metric(
                    num_keypoints=config.num_keypoints,
                    conf_threshold=config.conf_threshold,
                )
                for stage in ("val", "test")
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

        sq_err = (probs - target).square()
        if self.config.pos_weight > 1.0:
            fg_target = target[:, : points.shape[1]]
            pixel_w = torch.ones_like(target)
            pixel_w[:, : points.shape[1]] = (
                1.0 + (self.config.pos_weight - 1.0) * fg_target
            )
            per_channel = (sq_err * pixel_w).sum(dim=(-2, -1)) / pixel_w.sum(
                dim=(-2, -1)
            )
        else:
            per_channel = sq_err.mean(dim=(-2, -1))

        weights = channel_mask.float()
        loss = (per_channel * weights).sum() / weights.sum().clamp(min=1.0)
        # TODO: integrate EvalAIMetric once a pred2cam solver is implemented
        # TODO: add temporal smoothing / optical-flow propagation for video

        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            on_step=stage == "train",
            on_epoch=True,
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
        """Scores each channel's highest peak against its nearest GT point."""
        h, w = probs.shape[-2:]
        conf, index = probs.flatten(2).max(dim=-1)
        pred_norm = torch.stack([(index % w) / w, (index // w) / h], dim=-1)

        scale = pred_norm.new_tensor([image_size[1], image_size[0]])
        pred_px = pred_norm * scale
        pts_px = points * scale

        dist = (pred_px[:, :, None] - pts_px).norm(dim=-1)
        dist = dist.masked_fill(~mask, float("inf"))
        nearest_idx = dist.argmin(dim=-1)
        gt_px = torch.gather(
            pts_px,
            dim=2,
            index=nearest_idx[..., None, None].expand(-1, -1, 1, 2),
        ).squeeze(2)

        gt_valid = mask.any(dim=-1) & channel_mask
        gt_px = gt_px.masked_fill(~gt_valid[..., None], -1.0)
        conf = conf.masked_fill(~channel_mask, 0.0)

        preds_kpts = torch.cat([pred_px, conf[..., None]], dim=-1)
        targets_kpts = torch.cat(
            [gt_px, gt_valid[..., None].to(gt_px.dtype)], dim=-1
        )
        self.metrics[stage].update(preds_kpts, targets_kpts)

    def _log_epoch_metrics(self, stage: str) -> None:
        metric = self.metrics[stage]
        summary = metric.compute_summary()
        for name, value in summary.items():
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True)
        metric.reset()

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics("val")
        if self._val_vis_batch is not None:
            import matplotlib.pyplot as plt

            images, probs, points, mask, frame_ids = self._val_vis_batch
            self._val_vis_batch = None
            fig = plot_prediction_overlays(
                images,
                probs,
                points,
                mask,
                conf_threshold=self.config.conf_threshold,
                frame_ids=frame_ids,
                max_samples=4,
            )
            if self.logger is not None and hasattr(
                self.logger.experiment, "log"
            ):
                import wandb

                self.logger.experiment.log(
                    {"val/predictions": wandb.Image(fig)}
                )
            else:
                fig.savefig(
                    f"val_predictions_epoch{self.current_epoch + 1}.png",
                    dpi=140,
                    bbox_inches="tight",
                )
            plt.close(fig)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics("test")

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def _should_log_val_vis(self) -> bool:
        every = self.config.val_vis_every_n_epochs
        return (
            every > 0
            and self._trainer is not None
            and not self.trainer.sanity_checking
            and (self.current_epoch + 1) % every == 0
        )

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")
        if batch_idx == 0 and self._should_log_val_vis():
            with torch.no_grad():
                logits = self(batch["image"][:4]).float()
            probs = (
                logits.softmax(dim=1)[:, : batch["points"].shape[1]]
                if self.config.background
                else logits.sigmoid()
            )
            points = batch["points"][:4]
            inside = ((points >= 0) & (points <= 1)).all(dim=-1)
            self._val_vis_batch = (
                batch["image"][:4].detach().cpu(),
                probs.detach().cpu(),
                points.detach().cpu(),
                (batch["mask"][:4] & inside).detach().cpu(),
                list(batch.get("frame_id", [])[:4]) or None,
            )

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def _build_param_groups(
        self, start_lr: float, weight_decay: float
    ) -> list[dict]:
        """Split params into backbone/head and decay/no-decay groups."""
        buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_backbone = "backbone." in name
            no_decay = param.ndim <= 1 or name.endswith(".bias")
            key = (is_backbone, no_decay)
            buckets.setdefault(key, []).append(param)

        groups = []
        for (is_backbone, no_decay), params in buckets.items():
            lr = (
                start_lr * self.config.backbone_lr_mult
                if is_backbone
                else start_lr
            )
            groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "weight_decay": 0.0 if no_decay else weight_decay,
                }
            )
        return groups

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

        opt_params = dict(self.config.optimizer_params)
        weight_decay = float(opt_params.pop("weight_decay", 0.0))
        param_groups = self._build_param_groups(start_lr, weight_decay)

        optimizer = create_optimizer_v2(
            param_groups,
            opt=self.config.optimizer,
            lr=start_lr,
            **opt_params,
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

        has_trainer = self._trainer is not None
        if has_trainer:
            total_units = int(self.trainer.estimated_stepping_batches)
            interval = "step"
        else:
            total_units = self.config.epochs
            interval = "epoch"

        warmup_units = max(1, int(total_units * self.config.warmup_ratio))
        main_units = max(1, total_units - warmup_units)

        match self.config.lr_scheduler:
            case "cosine":
                main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=main_units,
                    eta_min=self.config.min_lr,
                )
            case "step":
                main_scheduler = optim.lr_scheduler.StepLR(
                    optimizer, step_size=max(1, main_units // 3)
                )
            case other:
                raise ValueError(f"Unknown lr_scheduler: {other}")

        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_units
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_units],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": interval,
                "frequency": 1,
            },
        }
