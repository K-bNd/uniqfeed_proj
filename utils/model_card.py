import math
from typing import Any

from huggingface_hub import EvalResult, ModelCard, ModelCardData

from configs.config_models import CalibrationTrainConfig, TrainConfig

_TARGET_MODE_NOTES: dict[str, str] = {
    "sportlight57": (
        "**`sportlight57` (57 keypoints):** Predicts 57 SoccerNet pitch "
        "keypoints (including derived line/circle intersections) as "
        "per-channel 2D Gaussian heatmaps, following the Sportlight "
        "formulation."
    ),
    "soccernet26": (
        "**`soccernet26` (26 pitch line classes):** Predicts 26 continuous "
        "pitch marking classes rendered as antialiased polyline heatmaps "
        "blurred with a Gaussian kernel."
    ),
}

_DATASET_IDS: dict[str, str] = {
    "sn-calibration-2023": "SoccerNet/SN-Calibration-2023",
}

_METRIC_LABELS: dict[str, str] = {
    # Legacy / generic keys
    "test/loss": "Loss",
    "test/acc": "Accuracy",
    "test/iou": "Mean IoU",
    # KeypointL2Metric
    "test/l2": "Keypoint L2 Error (px)",
    "l2": "Keypoint L2 Error (px)",
    "test/precision": "Keypoint Precision",
    "precision": "Keypoint Precision",
    "test/recall": "Keypoint Recall",
    "recall": "Keypoint Recall",
    "test/pcks-2.0": "PCK@2px",
    "pcks-2.0": "PCK@2px",
    "test/pcks-5.0": "PCK@5px",
    "pcks-5.0": "PCK@5px",
    "test/pcks-10.0": "PCK@10px",
    "pcks-10.0": "PCK@10px",
    "test/pcks-50.0": "PCK@50px",
    "pcks-50.0": "PCK@50px",
    # EvalAIMetric (camera calibration)
    "test/evalai": "EvalAI Score (CR x Acc)",
    "evalai": "EvalAI Score (CR x Acc)",
    "test/completeness": "Completeness Ratio (CR)",
    "completeness": "Completeness Ratio (CR)",
    "test/eval_accuracy": "Camera Accuracy",
    "eval_accuracy": "Camera Accuracy",
    "test/eval_precision": "Line Reproj. Precision",
    "eval_precision": "Line Reproj. Precision",
    "test/eval_recall": "Line Reproj. Recall",
    "eval_recall": "Line Reproj. Recall",
    "test/l2_reprojection": "Line Reprojection Error (px)",
    "l2_reprojection": "Line Reprojection Error (px)",
}


def _label_for_metric(key: str) -> str:
    if key in _METRIC_LABELS:
        return _METRIC_LABELS[key]
    stripped = key.removeprefix("test/").removeprefix("val/")
    if stripped in _METRIC_LABELS:
        return _METRIC_LABELS[stripped]
    if stripped.startswith("pcks-"):
        return f"PCK@{stripped.removeprefix('pcks-')}px"
    return key


def _format_metric_value(value: float) -> str:
    if math.isnan(value):
        return "N/A"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.4f}"


def create_model_card(
    model_name: str,
    dataset: str,
    pipeline_tag: str,
    config: TrainConfig,
    test_metrics: dict[str, float],
    val_metrics: dict[str, float] | None = None,
    erf_metrics: dict[str, float] | None = None,
    wandb_url: str | None = None,
    calibration_threshold_px: float | None = None,
    repo_id: str | None = None,
) -> ModelCard:
    """Build a HuggingFace ModelCard from calibration evaluation results.

    Args:
        model_name (str): Short model identifier (e.g. "hrnet_w48.ms_in1k").
        dataset (str): Dataset name (e.g. "sn-calibration-2023").
        pipeline_tag (str): HuggingFace pipeline tag (e.g.
            "keypoint-detection").
        config (TrainConfig): Pydantic TrainConfig used for the run.
        test_metrics (dict[str, float]): Logged test metrics dict.
        val_metrics (dict[str, float] | None): Optional validation metrics
            from the best checkpoint.
        erf_metrics (dict[str, float] | None): Optional Effective Receptive
            Field summary metrics per pyramid stride.
        wandb_url (str | None): Optional WandB run URL for training logs.
        calibration_threshold_px (float | None): Optional reprojection
            threshold in pixels.
        repo_id (str | None): Optional HuggingFace repo ID for the usage
            snippet.

    Returns:
        ModelCard: Card ready to push to the HuggingFace Hub.
    """
    dataset_id = _DATASET_IDS.get(dataset, dataset)

    eval_results: list[EvalResult] = []
    for key, value in test_metrics.items():
        if not math.isfinite(value):
            continue
        metric_type = key.replace("/", "_")
        eval_results.append(
            EvalResult(
                task_type=pipeline_tag,
                dataset_type=dataset_id,
                dataset_name=dataset_id,
                metric_type=metric_type,
                metric_value=round(float(value), 4),
                metric_name=_label_for_metric(key),
            )
        )

    card_data = ModelCardData(
        language="en",
        license="mit",
        library_name="pytorch",
        model_name=model_name,
        tags=[
            pipeline_tag,
            "pytorch",
            "lightning",
            "soccernet",
            "camera-calibration",
            dataset,
        ],
        datasets=[dataset_id],
        pipeline_tag=pipeline_tag,
        eval_results=eval_results or None,
    )

    config_dict: dict[str, Any] = config.model_dump()
    config_rows = "\n".join(
        f"| `{k}` | `{v}` |" for k, v in config_dict.items()
    )

    # Group calibration vs. keypoint metrics when present
    calibration_keys = {
        "evalai",
        "completeness",
        "eval_accuracy",
        "eval_precision",
        "eval_recall",
        "l2_reprojection",
    }
    keypoint_items: list[tuple[str, float]] = []
    calibration_items: list[tuple[str, float]] = []

    for key, value in test_metrics.items():
        base = key.removeprefix("test/").removeprefix("val/")
        if base in calibration_keys:
            calibration_items.append((key, value))
        else:
            keypoint_items.append((key, value))

    headline_sections: list[str] = []
    if calibration_items:
        cal_rows = "\n".join(
            f"| {_label_for_metric(k)} | {_format_metric_value(v)} |"
            for k, v in calibration_items
        )
        thresh_note = (
            f" (reprojection threshold: `{calibration_threshold_px:g}px`)"
            if calibration_threshold_px is not None
            else ""
        )
        headline_sections.append(
            f"## Camera Calibration Results (EvalAI){thresh_note}\n\n"
            f"| Metric | Value |\n|--------|-------|\n{cal_rows}"
        )

    if keypoint_items:
        kpt_rows = "\n".join(
            f"| {_label_for_metric(k)} | {_format_metric_value(v)} |"
            for k, v in keypoint_items
        )
        headline_sections.append(
            f"## Test Results (Keypoint Detection)\n\n"
            f"| Metric | Value |\n|--------|-------|\n{kpt_rows}"
        )

    detail_sections: list[str] = []
    if val_metrics:
        val_rows = "\n".join(
            f"| {_label_for_metric(k)} | {_format_metric_value(v)} |"
            for k, v in val_metrics.items()
        )
        detail_sections.append(
            f"## Validation Results (Best Checkpoint)\n\n"
            f"| Metric | Value |\n|--------|-------|\n{val_rows}"
        )

    if erf_metrics:
        erf_rows = "\n".join(
            f"| `{k}` | {_format_metric_value(v)} |"
            for k, v in erf_metrics.items()
        )
        detail_sections.append(
            f"## Effective Receptive Field (ERF)\n\n"
            f"| Metric | Value |\n|--------|-------|\n{erf_rows}"
        )

    headline_section = "\n\n".join(headline_sections)
    details_section = "\n\n".join(detail_sections)

    wandb_section = (
        f"## Training Logs\n\n"
        f"Full training curves available on [WandB]({wandb_url})."
        if wandb_url
        else ""
    )

    display_repo = repo_id or f"<hf-username>/{model_name}"
    quickstart_section = ""
    design_section = ""
    limitations_section = ""
    if isinstance(config, CalibrationTrainConfig):
        quickstart_section = (
            "## Quickstart\n\n"
            "```python\n"
            "import torch\n"
            "from models import TimmHeatmap\n"
            "from utils.heatmaps import extract_peaks, logits_to_probs\n\n"
            f'model = TimmHeatmap.from_pretrained("{display_repo}").eval()\n'
            f"x = torch.randn(1, 3, {config.image_height}, "
            f"{config.image_width})\n"
            "with torch.inference_mode():\n"
            "    logits = model(x)\n"
            f"probs = logits_to_probs(logits, {config.background}, "
            f"{config.num_keypoints})\n"
            "coords_norm, conf = extract_peaks(probs)\n"
            "```\n\n"
        )
        mode_note = _TARGET_MODE_NOTES.get(
            config.target_mode,
            f"**`{config.target_mode}`** ({config.num_keypoints} channels).",
        )
        if config.background:
            act_note = (
                "**Softmax** (with an explicit background channel; "
                f"`{config.num_keypoints + 1}` output channels). Treats each "
                "pixel as mutually exclusive across classes, following "
                "Sportlight §4.2.1."
            )
        else:
            act_note = (
                "**Sigmoid** (no background channel; "
                f"`{config.num_keypoints}` output channels). Models each "
                "channel independently so overlapping markings or closely "
                "spaced keypoints can all peak at 1.0 without softmax "
                "competition."
            )
        design_section = (
            "## Keypoint Method & Output Head\n\n"
            f"- **Target mode:** {mode_note}\n"
            f"- **Activation:** {act_note}\n"
            f"- **Output stride:** `{config.output_stride}` "
            f"(`{config.image_height // config.output_stride}x"
            f"{config.image_width // config.output_stride}` heatmaps for "
            f"`{config.image_height}x{config.image_width}` input)\n"
            f"- **Camera solver:** `{config.solver_method}` "
            f"(confidence threshold: `{config.conf_threshold}`)\n\n"
        )
        limitations_section = (
            "## Limitations & Known Failure Modes\n\n"
            "- **Single-frame model:** No temporal smoothing is applied; "
            "broadcast video benefits from downstream filtering/tracking.\n"
            "- **Hard broadcast shots:** Accuracy degrades on extreme zoom, "
            "heavy motion blur, replays, and severe player occlusion where "
            "few pitch markings are visible.\n"
            "- **Resolution vs. latency:** Lower `output_stride` improves "
            "localization precision at the cost of higher memory and latency."
            "\n\n"
        )

    config_section = (
        f"## Training Configuration\n\n"
        f"| Parameter | Value |\n"
        f"|-----------|-------|\n"
        f"{config_rows}"
    )
    extra_blocks = [
        b
        for b in (
            config_section,
            details_section,
            wandb_section,
        )
        if b
    ]
    trailing_section = "\n\n".join(extra_blocks)

    content = f"""---
{card_data.to_yaml()}
---

# {model_name} trained on {dataset_id}

Trained with the [cv_101](https://github.com/K-bNd/cv_101) framework.

- **Task:** {pipeline_tag}
- **Architecture:** {model_name}
- **Dataset:** [{dataset_id}](https://huggingface.co/datasets/{dataset_id})
- **Framework:** PyTorch + PyTorch Lightning + TorchMetrics

{headline_section}

{quickstart_section}{design_section}{limitations_section}{trailing_section}
"""
    return ModelCard(content.strip() + "\n")
