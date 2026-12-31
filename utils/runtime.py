from typing import Literal

import lightning as L
import torch
import yaml

from configs import CalibrationTrainConfig, TrainConfig
from datamodules import SoccerNetCalibrationDataModule
from models import HRNET_BACKBONES, MockNN, ModelImplem, TimmHeatmap


def configure_matmul_precision() -> None:
    """Tune float32 matmul precision based on CUDA compute capability."""
    if not torch.cuda.is_available():
        return
    capability = torch.cuda.get_device_capability()[0]
    if capability >= 9:  # Hopper / Blackwell — BF16 Tensor Cores
        torch.set_float32_matmul_precision("medium")
    elif capability >= 8:  # Ampere — TF32 Tensor Cores
        torch.set_float32_matmul_precision("high")


def resolve_trainer_precision(requested: str) -> str:
    """Resolve a Lightning Trainer precision string for the current device.

    Args:
        requested (str): Requested precision string (e.g. ``"bf16-mixed"``).

    Returns:
        str: Supported Lightning Trainer precision string.
    """
    if not torch.cuda.is_available():
        return "32-true"
    if requested == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        return "16-mixed"
    return requested


def resolve_amp_dtype(
    requested: str, device: torch.device
) -> torch.dtype | None:
    """Resolve a torch.autocast dtype for inference scripts.

    Args:
        requested (str): One of ``"auto"``, ``"bf16"``, ``"fp16"``, or fp32.
        device (torch.device): Target inference device.

    Returns:
        torch.dtype | None: Autocast dtype, or None for full fp32.
    """
    if requested == "auto":
        if device.type != "cuda":
            return None
        return (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    return None


def strip_compile_prefix(state_dict: dict) -> dict:
    """Remove torch.compile '_orig_mod.' prefixes from checkpoint keys.

    Args:
        state_dict (dict): Raw checkpoint state dict.

    Returns:
        dict: State dict with ``_orig_mod.`` prefixes removed.
    """
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def unwrap_compiled(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module if wrapped by torch.compile.

    Args:
        model (torch.nn.Module): Possibly compiled PyTorch module.

    Returns:
        torch.nn.Module: Unwrapped underlying module.
    """
    return getattr(model, "_orig_mod", model)


def format_repo_id(
    hf_username: str,
    model_name: str,
    dataset: str,
    suffix: str | None = None,
) -> str:
    """Build a Hugging Face repo ID safe for Hub URLs.

    Args:
        hf_username (str): Hugging Face user or organization name.
        model_name (str): Model or backbone identifier.
        dataset (str): Dataset identifier.
        suffix (str | None): Optional experiment suffix (e.g.
            ``"soccernet26-sig"``) to avoid overwriting earlier runs.

    Returns:
        str: Sanitized ``"<username>/<model>[-<suffix>]_<dataset>"`` repo ID.
    """
    slug = model_name.replace(".", "-").replace("/", "-")
    if suffix:
        slug = f"{slug}-{suffix}"
    return f"{hf_username}/{slug}_{dataset}"


def load_config(
    dataset: str, config_path: str | None = None
) -> TrainConfig | CalibrationTrainConfig:
    """Load a YAML config into the matching Pydantic config model.

    Args:
        dataset (str): Dataset identifier selecting config class/default file.
        config_path (str | None): Optional explicit YAML config path.

    Returns:
        TrainConfig | CalibrationTrainConfig: Parsed Pydantic config.
    """
    config_class = (
        CalibrationTrainConfig
        if dataset == "sn-calibration-2023"
        else TrainConfig
    )
    path = config_path or f"configs/{dataset}.yaml"
    with open(path, "r") as f:
        return config_class(**yaml.safe_load(f))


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
    match dataset:
        case "sn-calibration-2023":
            datamodule = SoccerNetCalibrationDataModule(config)  # type: ignore[arg-type]
        case _:
            raise NotImplementedError(
                "The chosen dataset is invalid, please choose from the "
                "following: sn-calibration-2023"
            )
    return datamodule, "camera-calibration"


def build_model(
    model_name: str,
    config: TrainConfig | CalibrationTrainConfig,
    pretrained: bool | None = None,
) -> ModelImplem:
    """Build a model from a config object and model selector name.

    Args:
        model_name (str): Model alias (``"timm"``, ``"mock"``, or HRNet key).
        config (TrainConfig | CalibrationTrainConfig): Model/training config.
        pretrained (bool | None): Optional override for pretrained weights.

    Returns:
        ModelImplem: Instantiated model ready for training or inference.
    """
    is_calib = isinstance(config, CalibrationTrainConfig)
    out_channels = (
        config.num_keypoints + int(config.background)
        if is_calib
        else config.num_classes
    )
    if pretrained is None:
        use_pretrained = config.pretrained if is_calib else True
    else:
        use_pretrained = pretrained

    if model_name == "timm" or model_name in HRNET_BACKBONES:
        backbone = HRNET_BACKBONES.get(
            model_name, config.backbone if is_calib else None
        )
        if not backbone:
            raise ValueError(
                "backbone must be set in config or via --backbone for 'timm'"
            )
        return TimmHeatmap(
            backbone=backbone,
            in_channels=config.in_channels,
            out_channels=out_channels,
            pretrained=use_pretrained,
            head_channels=config.head_channels if is_calib else 256,
            output_stride=config.output_stride if is_calib else 4,
            pad_multiple=config.pad_multiple if is_calib else 32,
        )
    if model_name == "mock":
        return MockNN(
            in_channels=config.in_channels,
            hidden_channels=16,
            out_channels=out_channels,
        )
    choices = ", ".join(["mock", "timm", *HRNET_BACKBONES.keys()])
    raise NotImplementedError(
        f"The chosen model is invalid, please choose from: {choices}"
    )
    # TODO: add SegFormerHeatmap (see arXiv:2504.06357) for comparison vs HRNet


def load_checkpoint_into_model(
    model: torch.nn.Module, ckpt_path: str
) -> None:
    """Load a Lightning checkpoint or raw state dict into a model.

    Args:
        model (torch.nn.Module): Target model instance.
        ckpt_path (str): Path to ``.ckpt`` or state-dict file.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = strip_compile_prefix(ckpt.get("state_dict", ckpt))
    model_sd = {
        k.removeprefix("model."): v
        for k, v in sd.items()
        if k.startswith("model.")
    }
    model.load_state_dict(model_sd or sd, strict=True)
