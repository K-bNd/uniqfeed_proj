import timm
import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelImplem

HRNET_BACKBONES = {
    "hrnet_w18": "hrnet_w18.ms_in1k",
    "hrnet_w32": "hrnet_w32.ms_in1k",
    "hrnet_w48": "hrnet_w48.ms_in1k",
}


def validate_timm_backbone(
    backbone: str,
    output_stride: int = 4,
    pretrained: bool = True,
    in_channels: int = 3,
) -> nn.Module:
    """Create and validate a hierarchical timm backbone for heatmap fusion.

    Args:
        backbone (str): ``timm`` model identifier.
        output_stride (int): Finest required pyramid reduction stride.
        pretrained (bool): Whether to require and load pretrained weights.
        in_channels (int): Number of input image channels.

    Returns:
        nn.Module: Validated ``features_only=True`` ``timm`` backbone.

    Raises:
        ValueError: If the model name is unknown, lacks pretrained weights
            (when requested), does not support ``features_only=True``, or does
            not form a multi-scale pyramid starting at ``output_stride``.
    """
    if not timm.is_model(backbone):
        raise ValueError(
            f"Unknown timm backbone '{backbone}'. "
            "List available ones with timm.list_models(pretrained=True)."
        )
    if pretrained and not timm.is_model_pretrained(backbone):
        raise ValueError(
            f"timm backbone '{backbone}' has no pretrained weights. "
            "Pass --no_pretrained or choose a pretrained tag."
        )

    try:
        model = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True,
        )
    except (RuntimeError, TypeError) as exc:
        raise ValueError(
            f"Backbone '{backbone}' failed to initialize with "
            f"features_only=True: {exc}"
        ) from exc

    reductions = list(model.feature_info.reduction())
    base_stride = (
        output_stride
        if output_stride in reductions
        else (4 if output_stride == 2 and 4 in reductions else output_stride)
    )
    pyramid = [r for r in reductions if r >= base_stride]
    if base_stride not in reductions or len(pyramid) < 2:
        raise ValueError(
            f"Backbone '{backbone}' has feature strides {reductions}, "
            f"which does not form a multi-scale pyramid starting at "
            f"output_stride={output_stride}. Plain ViTs (e.g. patch-14/16) "
            "need a dedicated DPT/upsampling decoder instead of multi-scale "
            "stride fusion."
        )
    return model


class TimmHeatmap(
    ModelImplem,
    pipeline_tag="keypoint-detection",
    tags=["arxiv:2410.07401", "arxiv:2404.08401"],
):
    """Generic multi-scale fusion heatmap head for hierarchical timm models.

    Selects all feature stages with ``reduction >= output_stride``, upsamples
    them to the ``output_stride`` stage resolution, fuses via 1x1 conv -> BN ->
    ReLU -> 1x1 conv, and crops back to ``(ceil(H/stride), ceil(W/stride))``.
    """

    def __init__(
        self,
        backbone: str = "hrnet_w48.ms_in1k",
        in_channels: int = 3,
        out_channels: int = 27,
        pretrained: bool = True,
        head_channels: int = 256,
        output_stride: int = 4,
        pad_multiple: int = 32,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.output_stride = output_stride
        self.pad_multiple = pad_multiple

        self.backbone = validate_timm_backbone(
            backbone=backbone,
            output_stride=output_stride,
            pretrained=pretrained,
            in_channels=in_channels,
        )
        reductions = list(self.backbone.feature_info.reduction())
        channels = list(self.backbone.feature_info.channels())
        # Always fuse the multi-scale pyramid at >=4 when output_stride == 2
        # to avoid upsampling high-channel deep stages to stride-2 (huge VRAM
        # spike). Then 2x upsample the compact head_channels tensor and fuse
        # the native stride-2 stem skip if the backbone provides one
        # (matching Sportlight arXiv:2410.07401 Fig. 5).
        self.base_stride = (
            4 if output_stride == 2 and 4 in reductions else output_stride
        )
        self.stage_indices = [
            i for i, r in enumerate(reductions) if r >= self.base_stride
        ]
        self.skip_index: int | None = (
            reductions.index(output_stride)
            if output_stride < self.base_stride and output_stride in reductions
            else None
        )
        fused_channels = sum(channels[i] for i in self.stage_indices)

        self.neck = nn.Sequential(
            nn.Conv2d(
                fused_channels, head_channels, kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.upsample_refine: nn.Module | None = None
        if self.base_stride > output_stride:
            refine_in = head_channels + (
                channels[self.skip_index]
                if self.skip_index is not None
                else 0
            )
            self.upsample_refine = nn.Sequential(
                nn.Conv2d(
                    refine_in,
                    head_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(head_channels),
                nn.ReLU(inplace=True),
            )
        # TODO: multi-task shared backbone with dual 1x1 heads (point + line
        # detection) for faster single-pass inference on sn-gamestate video
        self.head = nn.Conv2d(head_channels, out_channels, kernel_size=1)

    def _pad_to_multiple(self, x: torch.Tensor) -> torch.Tensor:
        multiple = self.pad_multiple
        if multiple <= 1:
            return x
        h, w = x.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x_pad = self._pad_to_multiple(x)
        all_stages = self.backbone(x_pad)
        stages = [all_stages[i] for i in self.stage_indices]
        target_size = stages[0].shape[-2:]
        upsampled = [stages[0]] + [
            F.interpolate(
                feat,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            for feat in stages[1:]
        ]
        fused = self.neck(torch.cat(upsampled, dim=1))
        if self.upsample_refine is not None:
            if self.skip_index is not None:
                skip = all_stages[self.skip_index]
                fused = F.interpolate(
                    fused,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                fused = torch.cat([fused, skip], dim=1)
            else:
                scale = self.base_stride // self.output_stride
                fused = F.interpolate(
                    fused,
                    scale_factor=scale,
                    mode="bilinear",
                    align_corners=False,
                )
            fused = self.upsample_refine(fused)
        s = self.output_stride
        out_h, out_w = (h + s - 1) // s, (w + s - 1) // s
        return fused[..., :out_h, :out_w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))
