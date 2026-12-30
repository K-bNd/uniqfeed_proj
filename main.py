from typing import Literal

import lightning as L
import torch

from datamodules import SoccerNetCalibrationDataModule
from models import (
    HRNET_BACKBONES,
    HRNetHeatmap,
    MockNN,
    ModelImplem,
    TimmHeatmap,
)
from task import BasicCalibration

if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability()[0]
    if capability >= 9:  # Hopper / Blackwell — BF16 Tensor Cores
        torch.set_float32_matmul_precision("medium")
    elif capability >= 8:  # Ampere — TF32 Tensor Cores
        torch.set_float32_matmul_precision("high")
    # else: Pascal/Volta/Turing — no TF32, keep default "highest"
from argparse import ArgumentParser

from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from yaml import FullLoader, load

from configs import CalibrationTrainConfig, TrainConfig
from utils.ema import EMACallback
from utils.erf import compute_pyramid_erf
from utils.model_card import create_model_card
from utils.visualize import plot_prediction_overlays


def pick_dataset(
    dataset: str, config: TrainConfig | CalibrationTrainConfig
) -> tuple[L.LightningDataModule, Literal["camera-calibration"]]:
    """Init datamodule based on the dataset name
    Args:
        dataset (str): The name of the dataset
        config (TrainConfig): config info
    Returns:
        datamodule (L.LightningDataModule): The datamodule
        task_type (Literal["camera-calibration"]): The HF pipeline tag
    """
    task_type = "camera-calibration"
    match dataset:
        case "sn-calibration-2023":
            datamodule = SoccerNetCalibrationDataModule(config)  # type: ignore
        case _:
            raise NotImplementedError(
                "The chosen dataset is invalid, please choose from the "
                "following: sn-calibration-2023"
            )

    return datamodule, task_type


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
    """Init model based on the model name"""
    if model == "timm":
        if not backbone:
            raise ValueError(
                "backbone must be set in config or via --backbone for 'timm'"
            )
        return TimmHeatmap(
            backbone=backbone,
            in_channels=in_channels,
            out_channels=out_channels,
            pretrained=pretrained,
            head_channels=head_channels,
            output_stride=output_stride,
            pad_multiple=pad_multiple,
        )
    if model in HRNET_BACKBONES:
        return HRNetHeatmap(
            in_channels=in_channels,
            out_channels=out_channels,
            backbone=HRNET_BACKBONES[model],
            pretrained=pretrained,
        )
    match model:
        case "mock":
            return MockNN(
                in_channels=in_channels,
                hidden_channels=16,
                out_channels=out_channels,
            )
        case _:
            choices = ", ".join(["mock", "timm", *HRNET_BACKBONES.keys()])
            raise NotImplementedError(
                "The chosen model is invalid, please choose from the "
                f"following: {choices}"
            )
    # TODO: add SegFormerHeatmap (see arXiv:2504.06357) for comparison vs HRNet


def get_config(
    model: str, dataset: str, config_path: str | None = None
) -> TrainConfig | CalibrationTrainConfig:
    config_class = None
    match [dataset, model]:
        case ["sn-calibration-2023", _]:
            config_class = CalibrationTrainConfig
        case _:
            config_class = TrainConfig
    path = config_path or f"configs/{dataset}.yaml"
    with open(path, "r") as f:
        return config_class(**load(f, Loader=FullLoader))


if __name__ == "__main__":
    parser = ArgumentParser()

    # Trainer arguments
    parser.add_argument(
        "--dataset", type=str, default="sn-calibration-2023"
    )
    parser.add_argument("--model", type=str, default="mock")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--upload_model", action="store_true")
    parser.add_argument("--hf_username", type=str, default="kevin-nd")
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_compile", action="store_true")

    # Parse the user inputs and defaults (returns a argparse.Namespace)
    args = parser.parse_args()
    config = get_config(args.model, args.dataset, config_path=args.config)
    if args.backbone and isinstance(config, CalibrationTrainConfig):
        config.backbone = args.backbone
        if args.model == "mock":
            args.model = "timm"

    datamodule, task_type = pick_dataset(args.dataset, config)
    is_calib = isinstance(config, CalibrationTrainConfig)
    out_channels = (
        config.num_keypoints + int(config.background)
        if is_calib
        else config.num_classes
    )
    use_pretrained = (
        config.pretrained and not args.no_pretrained
        if is_calib
        else not args.no_pretrained
    )
    model = pick_model(
        args.model,
        config.in_channels,
        out_channels,
        config.image_width,
        config.image_height,
        pretrained=use_pretrained,
        backbone=config.backbone if is_calib else None,
        head_channels=config.head_channels if is_calib else 256,
        output_stride=config.output_stride if is_calib else 4,
        pad_multiple=config.pad_multiple if is_calib else 32,
    )
    task = None
    match [task_type, args.model]:
        case ["camera-calibration", _]:
            task = BasicCalibration(config)
        case _:
            raise NotImplementedError()

    precision = config.precision
    if not torch.cuda.is_available():
        precision = "32-true"
    elif precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        precision = "16-mixed"

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    if config.use_compile and not args.no_compile and not args.fast_dev_run:
        model = torch.compile(model)
    task.select_model(model)
    config_dict = config.model_dump()
    config_dict["model_name"] = args.model
    config_dict["resolved_precision"] = precision
    config_dict["total_params"] = total_params
    config_dict["trainable_params"] = trainable_params
    wandb_logger = None
    if not args.no_wandb:
        run_label = config.backbone if is_calib else args.model
        run_name = (
            f"{run_label}-s{config.output_stride}-bs{config.batch_size}"
            if is_calib
            else f"{run_label}-bs{config.batch_size}"
        )
        wandb_logger = WandbLogger(
            project=args.dataset.capitalize(), name=run_name
        )
        wandb_logger.experiment.config.update(config_dict)
    checkpoint_callback = ModelCheckpoint(
        filename="{epoch}-val_pcks5{val/pcks-5.0:.3f}-val_l2{val/l2:.2f}",
        monitor="val/pcks-5.0",
        mode="max",
        save_top_k=5,
        save_last=True,
    )
    callbacks: list[Callback] = [
        checkpoint_callback,
    ]
    if wandb_logger is not None:
        callbacks.insert(0, LearningRateMonitor("step"))
    if config.use_ema:
        callbacks.append(EMACallback(decay=config.ema_decay))
    if config.early_stopping:
        callbacks.append(
            EarlyStopping("val/loss", patience=config.early_stopping_patience)
        )
    # TODO: add post-training sweep on valid split to tune conf_threshold

    # these steps are necessary to get the dataloader info for logging purposes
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

    erf_metrics: dict[str, float] | None = None
    if not args.fast_dev_run and is_calib and args.model == "timm":
        import matplotlib.pyplot as plt
        import wandb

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

    if not args.fast_dev_run and is_calib:
        import matplotlib.pyplot as plt
        import wandb

        datamodule.setup("test")
        batch = next(iter(datamodule.test_dataloader()))
        device = next(task.parameters()).device
        images = batch["image"].to(device)
        task.eval()
        with torch.no_grad():
            logits = task(images).float()
        if config.background:
            probs = logits.softmax(dim=1)[:, : config.num_keypoints]
        else:
            probs = logits.sigmoid()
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
            pred_fig.savefig(
                "eval_predictions.png", dpi=140, bbox_inches="tight"
            )
        plt.close(pred_fig)

    if args.upload_model:
        raw_model_name = (
            config.backbone if is_calib else args.model
        )
        repo_slug = raw_model_name.replace(".", "-").replace("/", "-")
        repo_id = f"{args.hf_username}/{repo_slug}_{args.dataset}"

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
        raw_model = getattr(task.model, "_orig_mod", task.model)
        # Push model first so our custom ModelCard overwrites the default card.
        raw_model.push_to_hub(repo_id)
        card.push_to_hub(repo_id)
