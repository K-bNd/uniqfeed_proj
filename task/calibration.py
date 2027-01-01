import warnings

import lightning as L
import torch
from timm.optim import create_optimizer_v2
from torch import nn, optim

from configs.config_models import CalibrationTrainConfig
from models import ModelImplem
from utils.heatmaps import (
    extract_peaks,
    gaussian_heatmaps,
    logits_to_probs,
    polyline_heatmaps,
)
from utils.metrics import EvalAIMetric, KeypointL2Metric
from utils.solver import ContinuousLineCameraSolver, KeypointCameraSolver
from utils.visualize import plot_prediction_overlays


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
        self._val_vis_batch: tuple | None = None
        self._warned_bg_overlap = False
        self.metrics = nn.ModuleDict(
            {
                stage: KeypointL2Metric(
                    num_keypoints=config.num_keypoints,
                    conf_threshold=config.conf_threshold,
                )
                for stage in ("val", "test")
            }
        )
        self.evalai_metrics = nn.ModuleDict()
        img_size = (config.image_width, config.image_height)
        for stage in ("val", "test"):
            if config.target_mode == "sportlight57":
                solver = KeypointCameraSolver(
                    method=config.solver_method,
                    img_size=img_size,
                    conf_threshold=config.conf_threshold,
                )
            else:
                solver = ContinuousLineCameraSolver(
                    method=config.solver_method,
                    img_size=img_size,
                    conf_threshold=config.conf_threshold,
                )
            self.evalai_metrics[stage] = EvalAIMetric(
                pred2cam=solver,
                threshold=config.dist_threshold,
                img_size=img_size,
                normalized_annots=True,
                max_workers=1,
            )

    def select_model(self, model: ModelImplem) -> None:
        self.model = model
        self.model.train(True)

    def forward(self, x):
        return self.model(x)

    def _shared_step(
        self, batch: dict, stage: str, batch_idx: int = 0
    ) -> torch.Tensor:
        logits = self(batch["image"])
        points = batch["points"]
        if self.config.target_mode == "soccernet26":
            # Keep out-of-frame endpoints so cv2.polylines clips segments
            # accurately across the visible image boundary.
            mask = batch["mask"]
            target = polyline_heatmaps(
                points, mask, logits.shape[-2:], self.config.sigma
            )
        else:
            inside = ((points >= 0) & (points <= 1)).all(dim=-1)
            mask = batch["mask"] & inside
            target = gaussian_heatmaps(
                points, mask, logits.shape[-2:], self.config.sigma
            )
        channel_mask = batch.get("channel_mask")
        if channel_mask is None:
            channel_mask = torch.ones_like(mask[..., 0])

        probs = logits_to_probs(logits, self.config.background)
        if self.config.background:
            if (
                not self._warned_bg_overlap
                and (target > 0.5).sum(dim=1).max().item() > 1
            ):
                self._warned_bg_overlap = True
                warnings.warn(
                    "background=True (softmax) is enabled, but multiple "
                    "foreground channels overlap at the same pixel (e.g. "
                    "intersecting lines/corners). Softmax forces channels "
                    "to sum to 1.0, capping overlapping peaks. Use "
                    "background=False (sigmoid) for overlapping targets.",
                    UserWarning,
                    stacklevel=2,
                )
            bg = 1.0 - target.amax(dim=1, keepdim=True)
            target = torch.cat([target, bg], dim=1)
            channel_mask = nn.functional.pad(channel_mask, (0, 1), value=True)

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
            fg_probs = probs[:, :num_channels].detach()
            self._update_metrics(
                stage,
                fg_probs,
                points,
                mask,
                channel_mask[:, :num_channels],
                batch["image"].shape[-2:],
                raw_annots=batch.get("raw_annot"),
                frame_ids=batch.get("frame_id"),
            )
            if (
                stage == "val"
                and batch_idx == 0
                and self._should_log_val_vis()
            ):
                self._val_vis_batch = (
                    batch["image"][:4].detach().cpu(),
                    fg_probs[:4].cpu(),
                    points[:4].detach().cpu(),
                    mask[:4].detach().cpu(),
                    list(batch.get("frame_id", [])[:4]) or None,
                )
        return loss

    def _update_metrics(
        self,
        stage: str,
        probs: torch.Tensor,
        points: torch.Tensor,
        mask: torch.Tensor,
        channel_mask: torch.Tensor,
        image_size: tuple[int, int],
        raw_annots: list[dict] | None = None,
        frame_ids: list[str] | None = None,
    ) -> None:
        """Score each channel's highest peak against its nearest GT point.

        Args:
            stage (str): Evaluation stage (``"val"`` or ``"test"``).
            probs (torch.Tensor): Foreground probability maps ``(B, C, H, W)``.
            points (torch.Tensor): Normalized GT coords ``(B, C, P, 2)``.
            mask (torch.Tensor): Boolean GT point validity mask ``(B, C, P)``.
            channel_mask (torch.Tensor): Boolean channel mask ``(B, C)``.
            image_size (tuple[int, int]): Input image ``(H, W)`` size.
            raw_annots (list[dict] | None): Raw JSON annotations per frame.
            frame_ids (list[str] | None): Frame identifiers matching batch.
        """
        pred_norm, conf = extract_peaks(probs)

        scale = pred_norm.new_tensor([image_size[1] - 1, image_size[0] - 1])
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
        if stage in self.evalai_metrics and raw_annots is not None:
            names = frame_ids or [str(i) for i in range(len(raw_annots))]
            solver_input = (
                preds_kpts
                if self.config.target_mode == "sportlight57"
                else probs
            )
            self.evalai_metrics[stage].update(solver_input, raw_annots, names)

    def _log_epoch_metrics(self, stage: str) -> None:
        metric = self.metrics[stage]
        summary = metric.compute_summary()
        for name, value in summary.items():
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True)
        metric.reset()
        if stage in self.evalai_metrics:
            evalai_metric = self.evalai_metrics[stage]
            evalai_summary = evalai_metric.compute_summary()
            for name, value in evalai_summary.items():
                self.log(
                    f"{stage}/{name}", value, on_step=False, on_epoch=True
                )
            evalai_metric.reset()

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
        self._shared_step(batch, "val", batch_idx)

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
