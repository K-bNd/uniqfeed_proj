from argparse import ArgumentParser, Namespace
from typing import Literal

import lightning as L
import matplotlib.pyplot as plt
import torch
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger

from configs import CalibrationTrainConfig, TrainConfig
from models import HRNET_BACKBONES, MockNN, ModelImplem, TimmHeatmap
from task import BasicCalibration
from utils.ema import EMACallback
from utils.erf import compute_pyramid_erf
from utils.heatmaps import logits_to_probs
from utils.model_card import create_model_card
from utils.runtime import (
    build_model,
    configure_matmul_precision,
    format_repo_id,
    load_config,
    resolve_trainer_precision,
    unwrap_compiled,
)
from utils.runtime import pick_dataset as _pick_dataset
from utils.visualize import plot_prediction_overlays


def pick_dataset(
    dataset: str, config: TrainConfig | CalibrationTrainConfig
) -> tuple[L.LightningDataModule, Literal["camera-calibration"]]:
    """Init datamodule based on the dataset name.

    Args:
        dataset (str): Dataset identifier (e.g. ``"sn-calibration-2023"``).
        config (TrainConfig | CalibrationTrainConfig): Dataset/training config.

    Returns:
        tuple[L.LightningDataModule, Literal["camera-calibration"]]:
            Instantiated datamodule and task identifier.
    """
    return _pick_dataset(dataset, config)


def pick_model(
    model: str,
    in_channels: int,
    out_channels: int,
    image_width: int = 224,
    image_height: int = 224,
    pretrained: bool = True,
    backbone: str | None = None,
    head_channels: int = 256,
    output_stride: int = 4,
    pad_multiple: int = 32,
) -> ModelImplem:
    """Init model based on the model name (kept for script compatibility).

    Args:
        model (str): Model selector (``"timm"``, ``"mock"``, or HRNet alias).
        in_channels (int): Number of input image channels.
        out_channels (int): Number of output heatmap channels.
        image_width (int): Unused compatibility parameter.
        image_height (int): Unused compatibility parameter.
        pretrained (bool): Whether to load pretrained backbone weights.
        backbone (str | None): ``timm`` backbone identifier.
        head_channels (int): Intermediate fusion neck channels.
        output_stride (int): Finest pyramid output stride.
        pad_multiple (int): Multiple to pad input dimensions to.

    Returns:
        ModelImplem: Instantiated model.
    """
    del image_width, image_height
    if model == "timm" or model in HRNET_BACKBONES:
        resolved = HRNET_BACKBONES.get(model, backbone)
        if not resolved:
            raise ValueError(
                "backbone must be set in config or via --backbone for 'timm'"
            )
        return TimmHeatmap(
            backbone=resolved,
            in_channels=in_channels,
            out_channels=out_channels,
            pretrained=pretrained,
            head_channels=head_channels,
            output_stride=output_stride,
            pad_multiple=pad_multiple,
        )
    if model == "mock":
        return MockNN(
            in_channels=in_channels,
            hidden_channels=16,
            out_channels=out_channels,
        )
    choices = ", ".join(["mock", "timm", *HRNET_BACKBONES.keys()])
    raise NotImplementedError(
        f"The chosen model is invalid, please choose from: {choices}"
    )


def get_config(
    model: str, dataset: str, config_path: str | None = None
) -> TrainConfig | CalibrationTrainConfig:
    """Load YAML config for the dataset (kept for script compatibility).

    Args:
        model (str): Unused compatibility parameter.
        dataset (str): Dataset identifier.
        config_path (str | None): Optional explicit YAML config path.

    Returns:
        TrainConfig | CalibrationTrainConfig: Parsed Pydantic config.
    """
    del model
    return load_config(dataset, config_path=config_path)


def parse_args() -> Namespace:
    """Parse command-line arguments for training and evaluation.

    Returns:
        Namespace: Parsed CLI arguments.
    """
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="mock")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument(
        "--target_mode",
        type=str,
        choices=["soccernet26", "sportlight57"],
        default=None,
    )
    parser.add_argument("--upload_model", action="store_true")
    parser.add_argument("--hf_username", type=str, default="kevin-nd")
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_compile", action="store_true")
    return parser.parse_args()


def run_post_eval(
    task: BasicCalibration,
    datamodule: L.LightningDataModule,
    config: CalibrationTrainConfig,
    wandb_logger: WandbLogger | None,
) -> dict[str, float] | None:
    """Run one-off ERF analysis and test-frame prediction overlays.

    Args:
        task (BasicCalibration): Trained calibration Lightning module.
        datamodule (L.LightningDataModule): Dataset module for val/test splits.
        config (CalibrationTrainConfig): Calibration configuration.
        wandb_logger (WandbLogger | None): Active WandB logger, or None.

    Returns:
        dict[str, float] | None: Computed ERF metrics if pyramid model,
            otherwise None.
    """
    import wandb

    erf_metrics: dict[str, float] | None = None
    if isinstance(unwrap_compiled(task.model), TimmHeatmap):
        datamodule.setup("validate")
        _, erf_metrics, erf_fig = compute_pyramid_erf(
            task.model,
            datamodule.val_dataloader(),
            num_samples=32,
        )
        if wandb_logger is not None:
            wandb_logger.experiment.log(
                {**erf_metrics, "erf/pyramid": wandb.Image(erf_fig)}
            )
        else:
            for k, v in erf_metrics.items():
                print(f"{k}: {v:.4f}")
        plt.close(erf_fig)

    datamodule.setup("test")
    batch = next(iter(datamodule.test_dataloader()))
    device = next(task.parameters()).device
    task.eval()
    with torch.no_grad():
        logits = task(batch["image"].to(device))
    probs = logits_to_probs(logits, config.background, config.num_keypoints)
    points = batch["points"]
    inside = ((points >= 0) & (points <= 1)).all(dim=-1)
    pred_fig = plot_prediction_overlays(
        batch["image"],
        probs.cpu(),
        points,
        batch["mask"] & inside,
        conf_threshold=config.conf_threshold,
        frame_ids=batch["frame_id"],
        max_samples=4,
    )
    if wandb_logger is not None:
        wandb_logger.experiment.log(
            {"eval/predictions": wandb.Image(pred_fig)}
        )
    else:
        pred_fig.savefig("eval_predictions.png", dpi=140, bbox_inches="tight")
    plt.close(pred_fig)
    return erf_metrics


def upload_trained_model(
    trainer: L.Trainer,
    task: BasicCalibration,
    datamodule: L.LightningDataModule,
    config: TrainConfig | CalibrationTrainConfig,
    args: Namespace,
    wandb_logger: WandbLogger | None,
    erf_metrics: dict[str, float] | None,
) -> None:
    """Evaluate best checkpoint metrics and push model + card to HF Hub.

    Args:
        trainer (L.Trainer): Finished Lightning Trainer.
        task (BasicCalibration): Trained calibration Lightning module.
        datamodule (L.LightningDataModule): Dataset module for val/test splits.
        config (TrainConfig | CalibrationTrainConfig): Run configuration.
        args (Namespace): Parsed CLI arguments.
        wandb_logger (WandbLogger | None): Active WandB logger, or None.
        erf_metrics (dict[str, float] | None): Optional ERF summary metrics.
    """
    is_calib = isinstance(config, CalibrationTrainConfig)
    raw_model_name = config.backbone if is_calib else args.model
    suffix = (
        f"{config.target_mode}-{'sm' if config.background else 'sig'}"
        if is_calib
        else None
    )
    repo_id = format_repo_id(
        args.hf_username, raw_model_name, args.dataset, suffix=suffix
    )

    val_metrics: dict[str, float] | None = None
    if not args.fast_dev_run:
        val_results = trainer.validate(
            task, datamodule=datamodule, ckpt_path="best"
        )
        if val_results:
            val_metrics = {
                k: float(v)
                for k, v in val_results[0].items()
                if k.startswith("val/")
            }

    test_metrics = {
        k: v.item()
        for k, v in trainer.callback_metrics.items()
        if k.startswith("test/")
    }
    wandb_url = (
        wandb_logger.experiment.url
        if wandb_logger is not None and wandb_logger.experiment
        else None
    )
    card = create_model_card(
        raw_model_name,
        args.dataset,
        "keypoint-detection",
        config,
        test_metrics,
        val_metrics=val_metrics,
        erf_metrics=erf_metrics,
        wandb_url=wandb_url,
    )
    # Push model first so our custom ModelCard overwrites the default card.
    unwrap_compiled(task.model).push_to_hub(repo_id)
    card.push_to_hub(repo_id)


def main() -> None:
    """Run training, testing, post-eval diagnostics, and optional upload."""
    configure_matmul_precision()
    args = parse_args()
    config = load_config(args.dataset, config_path=args.config)
    is_calib = isinstance(config, CalibrationTrainConfig)
    if args.backbone and is_calib:
        config.backbone = args.backbone
        if args.model == "mock":
            args.model = "timm"
    if args.target_mode and is_calib:
        config.target_mode = args.target_mode

    datamodule, task_type = pick_dataset(args.dataset, config)
    use_pretrained = (
        config.pretrained and not args.no_pretrained
        if is_calib
        else not args.no_pretrained
    )
    model = build_model(args.model, config, pretrained=use_pretrained)

    match task_type:
        case "camera-calibration":
            task = BasicCalibration(config)  # type: ignore[arg-type]
        case _:
            raise NotImplementedError()

    precision = resolve_trainer_precision(config.precision)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    if config.use_compile and not args.no_compile and not args.fast_dev_run:
        model = torch.compile(model)
    task.select_model(model)

    wandb_logger = None
    if not args.no_wandb:
        run_label = config.backbone if is_calib else args.model
        act_tag = "sm" if is_calib and config.background else "sig"
        run_name = (
            f"{run_label}-{config.target_mode}-{act_tag}"
            f"-s{config.output_stride}-bs{config.batch_size}"
            if is_calib
            else f"{run_label}-bs{config.batch_size}"
        )
        wandb_logger = WandbLogger(
            project=args.dataset.capitalize(), name=run_name
        )
        config_dict = {
            **config.model_dump(),
            "model_name": args.model,
            "resolved_precision": precision,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }
        wandb_logger.experiment.config.update(config_dict)

    # TODO: add a line-based pred2cam solver for soccernet26 so both modes can
    # monitor val/evalai directly
    use_evalai = (
        isinstance(config, CalibrationTrainConfig)
        and config.target_mode == "sportlight57"
    )
    if use_evalai:
        monitor_metric = "val/evalai"
        ckpt_filename = (
            "{epoch}-val_evalai{val/evalai:.3f}-val_pcks2{val/pcks-2.0:.3f}"
        )
    else:
        monitor_metric = "val/pcks-2.0"
        ckpt_filename = (
            "{epoch}-val_pcks2{val/pcks-2.0:.3f}-val_l2{val/l2:.2f}"
        )
    checkpoint_callback = ModelCheckpoint(
        filename=ckpt_filename,
        monitor=monitor_metric,
        mode="max",
        save_top_k=5,
        save_last=True,
    )
    callbacks: list[Callback] = [checkpoint_callback]
    if wandb_logger is not None:
        callbacks.insert(0, LearningRateMonitor("step"))
    if config.use_ema:
        callbacks.append(EMACallback(decay=config.ema_decay))
    if config.early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor_metric,
                mode="max",
                patience=config.early_stopping_patience,
                min_delta=config.early_stopping_min_delta,
            )
        )
    # TODO: add post-training sweep on valid split to tune conf_threshold

    datamodule.prepare_data()
    datamodule.setup("fit")
    trainer = L.Trainer(
        max_epochs=config.epochs,
        precision=precision,
        logger=wandb_logger if wandb_logger is not None else False,
        callbacks=callbacks,
        log_every_n_steps=min(50, max(1, len(datamodule.train_dataloader()))),
        gradient_clip_val=config.gradient_clip_val,
        fast_dev_run=args.fast_dev_run,
    )
    trainer.fit(model=task, datamodule=datamodule)
    trainer.test(
        task,
        datamodule=datamodule,
        ckpt_path=None if args.fast_dev_run else "best",
    )

    erf_metrics = (
        run_post_eval(task, datamodule, config, wandb_logger)
        if not args.fast_dev_run and is_calib
        else None
    )
    if args.upload_model:
        upload_trained_model(
            trainer, task, datamodule, config, args, wandb_logger, erf_metrics
        )


if __name__ == "__main__":
    main()
