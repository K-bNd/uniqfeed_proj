from argparse import ArgumentParser

import lightning as L
import matplotlib.pyplot as plt
import torch

from configs import CalibrationTrainConfig
from models import TimmHeatmap
from task import BasicCalibration
from utils.erf import compute_pyramid_erf
from utils.model_card import create_model_card
from utils.runtime import (
    build_model,
    format_repo_id,
    load_config,
    pick_dataset,
    resolve_trainer_precision,
    strip_compile_prefix,
)

# Keep alias for backwards compatibility with scripts/tests.
_strip_compile_prefix = strip_compile_prefix


def main() -> None:
    """Evaluate a checkpoint and upload the model and card to HF Hub."""
    parser = ArgumentParser(
        description="Evaluate a checkpoint and upload model + card to HF Hub."
    )
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--hf_username", type=str, default="kevin-nd")
    parser.add_argument("--wandb_url", type=str, default=None)
    parser.add_argument("--skip_erf", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.dataset, config_path=args.config)
    is_calib = isinstance(config, CalibrationTrainConfig)
    if args.backbone and is_calib:
        config.backbone = args.backbone
    if args.conf_threshold is not None and is_calib:
        config.conf_threshold = args.conf_threshold

    datamodule, _ = pick_dataset(args.dataset, config)
    # Weights come from the checkpoint, so skip downloading pretrained weights.
    model = build_model(args.model, config, pretrained=False)
    task = BasicCalibration(config)  # type: ignore[arg-type]
    task.select_model(model)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    task.load_state_dict(strip_compile_prefix(ckpt["state_dict"]), strict=True)

    precision = resolve_trainer_precision(config.precision)
    trainer = L.Trainer(precision=precision, logger=False)
    val_results = trainer.validate(task, datamodule=datamodule)
    test_results = trainer.test(task, datamodule=datamodule)

    val_metrics = {
        k: float(v)
        for k, v in (val_results[0] if val_results else {}).items()
        if k.startswith("val/")
    }
    test_metrics = {
        k: float(v)
        for k, v in (test_results[0] if test_results else {}).items()
        if k.startswith("test/")
    }

    erf_metrics: dict[str, float] | None = None
    if not args.skip_erf and is_calib and isinstance(task.model, TimmHeatmap):
        print("Computing pyramid ERF on 32 validation frames...", flush=True)
        datamodule.setup("validate")
        _, erf_metrics, erf_fig = compute_pyramid_erf(
            task.model, datamodule.val_dataloader(), num_samples=32
        )
        plt.close(erf_fig)

    raw_model_name = config.backbone if is_calib else args.model
    suffix = (
        f"{config.target_mode}-{'sm' if config.background else 'sig'}"
        if is_calib
        else None
    )
    repo_id = format_repo_id(
        args.hf_username, raw_model_name, args.dataset, suffix=suffix
    )

    card = create_model_card(
        raw_model_name,
        args.dataset,
        "keypoint-detection",
        config,
        test_metrics,
        val_metrics=val_metrics,
        erf_metrics=erf_metrics,
        wandb_url=args.wandb_url,
        repo_id=repo_id,
    )

    if args.dry_run:
        print(f"DRY RUN — target repo: {repo_id}\n")
        print(card.content)
        return

    print(f"Uploading model and card to {repo_id}...", flush=True)
    task.model.push_to_hub(repo_id)
    card.push_to_hub(repo_id)
    print(f"Uploaded model and card to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
