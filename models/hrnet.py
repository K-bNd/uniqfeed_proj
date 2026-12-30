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


class HRNetHeatmap(
    ModelImplem,
    pipeline_tag="camera-calibration",
    tags=["arxiv:2410.07401", "arxiv:2404.08401"],
):
    """HRNetV2 multi-scale fusion head producing stride-4 heatmaps.

    Pads inputs to a multiple of 32 internally (so non-multiple sizes like
    540x960 work without aspect-ratio distortion) and crops output back to
    ``(ceil(H/4), ceil(W/4))``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 27,
        backbone: str = "hrnet_w48.ms_in1k",
        pretrained: bool = True,
        head_channels: int = 256,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True,
        )
        # Fuse strides 4, 8, 16, 32 (feature stages 1..4).
        # TODO: optional stride-2 upsample + stem skip (NBJW / PnLCalib)
        fused_channels = sum(self.backbone.feature_info.channels()[1:])
        self.neck = nn.Sequential(
            nn.Conv2d(
                fused_channels, head_channels, kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(head_channels, out_channels, kernel_size=1)

    def _pad_to_multiple(
        self, x: torch.Tensor, multiple: int = 32
    ) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x_pad = self._pad_to_multiple(x, multiple=32)
        stages = self.backbone(x_pad)[1:]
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
        out_h, out_w = (h + 3) // 4, (w + 3) // 4
        return fused[..., :out_h, :out_w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))
