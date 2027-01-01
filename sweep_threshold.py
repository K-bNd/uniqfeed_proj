"""Single-pass ``conf_threshold`` sweep over validation or test predictions.

Runs the model forward pass once, caches per-channel peak predictions and GT
targets, then evaluates ``KeypointL2Metric`` (and ``EvalAIMetric`` for
``sportlight57``) across a grid of confidence thresholds.
"""

from __future__ import annotations

from argparse import ArgumentParser

import torch
from tqdm import tqdm

from configs import CalibrationTrainConfig
from task import BasicCalibration
from utils.heatmaps import extract_peaks, logits_to_probs
from utils.metrics import EvalAIMetric, KeypointL2Metric
from utils.runtime import (
    build_model,
    load_config,
    pick_dataset,
    resolve_amp_dtype,
    strip_compile_prefix,
)
from utils.solver import KeypointCameraSolver


def _collect_predictions(
    task: BasicCalibration,
    loader: torch.utils.data.DataLoader,
    config: CalibrationTrainConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_batches: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, list[dict], list[str]]:
    """Run one inference pass and cache peaks, targets, and annotations.

    Args:
        task (BasicCalibration): Loaded calibration LightningModule.
        loader (torch.utils.data.DataLoader): Validation or test DataLoader.
        config (CalibrationTrainConfig): Task configuration.
        device (torch.device): Device to run inference on.
        amp_dtype (torch.dtype | None): Optional autocast dtype.
        max_batches (int): Optional cap on batches (0 processes all).

    Returns:
        tuple[torch.Tensor, torch.Tensor, list[dict], list[str]]:
            ``(preds_kpts, targets_kpts, raw_annots, frame_ids)``.
    """
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_annots: list[dict] = []
    all_ids: list[str] = []
    keep_annots = config.target_mode == "sportlight57"

    task.eval()
    task.to(device)
    with torch.inference_mode():
        for idx, batch in enumerate(tqdm(loader, desc="Caching predictions")):
            if max_batches and idx >= max_batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            points = batch["points"].to(device, non_blocking=True)
            inside = ((points >= 0) & (points <= 1)).all(dim=-1)
            mask = batch["mask"].to(device, non_blocking=True) & inside
            channel_mask = batch.get("channel_mask")
            if channel_mask is None:
                channel_mask = torch.ones_like(mask[..., 0])
            else:
                channel_mask = channel_mask.to(device, non_blocking=True)

            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = task(images)
            else:
                logits = task(images)

            probs = logits_to_probs(logits.float(), config.background)
            num_ch = points.shape[1]
            fg_probs = probs[:, :num_ch]
            pred_norm, conf = extract_peaks(fg_probs)

            h, w = images.shape[-2:]
            scale = pred_norm.new_tensor([w - 1, h - 1])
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

            gt_valid = mask.any(dim=-1) & channel_mask[:, :num_ch]
            gt_px = gt_px.masked_fill(~gt_valid[..., None], -1.0)
            conf = conf.masked_fill(~channel_mask[:, :num_ch], 0.0)

            preds_kpts = torch.cat([pred_px, conf[..., None]], dim=-1)
            targets_kpts = torch.cat(
                [gt_px, gt_valid[..., None].to(gt_px.dtype)], dim=-1
            )
            all_preds.append(preds_kpts.cpu())
            all_targets.append(targets_kpts.cpu())
            if keep_annots:
                all_annots.extend(batch["raw_annot"])
                all_ids.extend(batch["frame_id"])

    return (
        torch.cat(all_preds, dim=0),
        torch.cat(all_targets, dim=0),
        all_annots,
        all_ids,
    )


def _evaluate_thresholds(
    preds_kpts: torch.Tensor,
    targets_kpts: torch.Tensor,
    raw_annots: list[dict],
    frame_ids: list[str],
    thresholds: list[float],
    config: CalibrationTrainConfig,
    skip_evalai: bool = False,
) -> list[dict[str, float]]:
    """Score cached predictions across a list of confidence thresholds.

    Args:
        preds_kpts (torch.Tensor): Cached ``(N, C, 3)`` predictions.
        targets_kpts (torch.Tensor): Cached ``(N, C, 3)`` GT targets.
        raw_annots (list[dict]): Raw annotation dicts (for ``sportlight57``).
        frame_ids (list[str]): Frame identifiers matching ``raw_annots``.
        thresholds (list[float]): Confidence thresholds to evaluate.
        config (CalibrationTrainConfig): Task configuration.
        skip_evalai (bool): If True, skip ``EvalAIMetric`` evaluation.

    Returns:
        list[dict[str, float]]: Metric summary dict per threshold.
    """
    use_evalai = (
        not skip_evalai
        and config.target_mode == "sportlight57"
        and bool(raw_annots)
    )
    img_size = (config.image_width, config.image_height)
    rows: list[dict[str, float]] = []

    for thr in tqdm(thresholds, desc="Sweeping thresholds"):
        kpt_metric = KeypointL2Metric(
            num_keypoints=config.num_keypoints, conf_threshold=thr
        )
        kpt_metric.update(preds_kpts, targets_kpts)
        row = {"thr": thr, **kpt_metric.compute_summary()}

        if use_evalai:
            solver = KeypointCameraSolver(
                method=config.solver_method,
                img_size=img_size,
                conf_threshold=thr,
            )
            evalai_metric = EvalAIMetric(
                pred2cam=solver,
                threshold=config.dist_threshold,
                img_size=img_size,
                normalized_annots=True,
                max_workers=1,
            )
            evalai_metric.update(preds_kpts, raw_annots, frame_ids)
            row.update(evalai_metric.compute_summary())

        rows.append(row)
        msg = f"thr={thr:.2f} | pck@2={row['pcks-2.0']:.3f}"
        if use_evalai:
            msg += (
                f" | compl={row['completeness']:.3f}"
                f" | evalai={row['evalai']:.3f}"
            )
        tqdm.write(msg)
    return rows


def main() -> None:
    """Run a single-pass ``conf_threshold`` sweep for a trained checkpoint."""
    parser = ArgumentParser(
        description="Sweep conf_threshold on cached val/test peak predictions."
    )
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument(
        "--split", type=str, default="val", choices=["val", "test"]
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--skip_evalai", action="store_true")
    args = parser.parse_args()

    config = load_config(args.dataset, config_path=args.config)
    if not isinstance(config, CalibrationTrainConfig):
        raise TypeError("sweep_threshold.py requires a CalibrationTrainConfig")
    if args.backbone:
        config.backbone = args.backbone

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x]
    datamodule, _ = pick_dataset(args.dataset, config)
    stage = "validate" if args.split == "val" else "test"
    datamodule.setup(stage)
    loader = (
        datamodule.val_dataloader()
        if args.split == "val"
        else datamodule.test_dataloader()
    )

    model = build_model(args.model, config, pretrained=False)
    task = BasicCalibration(config)
    task.select_model(model)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    task.load_state_dict(strip_compile_prefix(ckpt["state_dict"]), strict=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.precision, device)

    preds_kpts, targets_kpts, raw_annots, frame_ids = _collect_predictions(
        task, loader, config, device, amp_dtype, max_batches=args.max_batches
    )
    rows = _evaluate_thresholds(
        preds_kpts,
        targets_kpts,
        raw_annots,
        frame_ids,
        thresholds,
        config,
        skip_evalai=args.skip_evalai,
    )

    has_evalai = "evalai" in rows[0]
    header = "| thr | prec | rec | acc | pck@2 | pck@5 | l2 " + (
        "| compl | eval_acc | evalai |" if has_evalai else "|"
    )
    sep = "|---:|---:|---:|---:|---:|---:|---:" + (
        "|---:|---:|---:|" if has_evalai else "|"
    )
    print("\n" + header)
    print(sep)
    for r in rows:
        base = (
            f"| {r['thr']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} "
            f"| {r['accuracy']:.3f} | {r['pcks-2.0']:.3f} "
            f"| {r['pcks-5.0']:.3f} | {r['l2']:.2f} "
        )
        extra = (
            f"| {r['completeness']:.3f} | {r['eval_accuracy']:.3f} "
            f"| {r['evalai']:.3f} |"
            if has_evalai
            else "|"
        )
        print(base + extra)

    best_key = "evalai" if has_evalai else "pcks-2.0"
    best = max(rows, key=lambda r: r[best_key])
    print(
        f"\nBest by {best_key}: conf_threshold={best['thr']:.2f} "
        f"({best_key}={best[best_key]:.4f})"
    )


if __name__ == "__main__":
    main()
