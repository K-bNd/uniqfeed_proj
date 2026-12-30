from argparse import ArgumentParser

import lightning as L
import matplotlib.pyplot as plt
import torch

from configs import CalibrationTrainConfig
from main import get_config, pick_dataset, pick_model
from task import BasicCalibration
from utils.erf import compute_pyramid_erf
from utils.model_card import create_model_card


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove torch.compile '_orig_mod.' prefixes from checkpoint keys."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def main() -> None:
    parser = ArgumentParser(
        description="Evaluate a checkpoint and upload model + card to HF Hub."
    )
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--hf_username", type=str, default="kevin-nd")
    parser.add_argument("--wandb_url", type=str, default=None)
    parser.add_argument("--skip_erf", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    config = get_config(args.model, args.dataset, config_path=args.config)
    if args.backbone and isinstance(config, CalibrationTrainConfig):
        config.backbone = args.backbone

    datamodule, _ = pick_dataset(args.dataset, config)
    is_calib = isinstance(config, CalibrationTrainConfig)
    out_channels = (
        config.num_keypoints + int(config.background)
        if is_calib
        else config.num_classes
    )
    # Weights come from the checkpoint, so skip downloading pretrained weights.
    model = pick_model(
        args.model,
        config.in_channels,
        out_channels,
        config.image_width,
        config.image_height,
        pretrained=False,
        backbone=config.backbone if is_calib else None,
        head_channels=config.head_channels if is_calib else 256,
        output_stride=config.output_stride if is_calib else 4,
        pad_multiple=config.pad_multiple if is_calib else 32,
    )
    task = BasicCalibration(config)
    task.select_model(model)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state_dict = _strip_compile_prefix(ckpt["state_dict"])
    task.load_state_dict(state_dict, strict=True)

    precision = config.precision
    if not torch.cuda.is_available():
        precision = "32-true"
    elif precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        precision = "16-mixed"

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
    if not args.skip_erf and is_calib and args.model == "timm":
        datamodule.setup("validate")
        _, erf_metrics, erf_fig = compute_pyramid_erf(
            task.model, datamodule.val_dataloader(), num_samples=32
        )
        plt.close(erf_fig)

    raw_model_name = config.backbone if is_calib else args.model
    repo_slug = raw_model_name.replace(".", "-").replace("/", "-")
    repo_id = f"{args.hf_username}/{repo_slug}_{args.dataset}"

    card = create_model_card(
        raw_model_name,
        args.dataset,
        "keypoint-detection",
        config,
        test_metrics,
        val_metrics=val_metrics,
        erf_metrics=erf_metrics,
        wandb_url=args.wandb_url,
    )

    if args.dry_run:
        print(f"DRY RUN — target repo: {repo_id}\n")
        print(card.content)
        return

    task.model.push_to_hub(repo_id)
    card.push_to_hub(repo_id)
    print(f"Uploaded model and card to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
