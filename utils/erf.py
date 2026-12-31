from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.runtime import unwrap_compiled


def _energy_area_fraction(erf: np.ndarray, target_fraction: float) -> float:
    """Fraction of pixels holding `target_fraction` of total ERF energy."""
    flat = np.sort(erf.ravel())[::-1]
    total = float(flat.sum())
    if total <= 0.0:
        return 0.0
    cumsum = np.cumsum(flat) / total
    idx = int(np.searchsorted(cumsum, target_fraction))
    return float(min(idx + 1, len(flat)) / len(flat))


def compute_pyramid_erf(
    model: torch.nn.Module,
    dataloader: DataLoader,
    num_samples: int = 32,
    device: torch.device | str | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, float], plt.Figure]:
    """Compute Effective Receptive Field maps for each pyramid stage.

    Expects a model exposing ``backbone``, ``stage_indices``, and
    ``_pad_to_multiple`` (e.g. ``TimmHeatmap``).

    Args:
        model (torch.nn.Module): Hierarchical pyramid model.
        dataloader (DataLoader): Validation/test dataloader yielding batches.
        num_samples (int): Number of frames to average ERF maps over.
        device (torch.device | str | None): Device for forward/backward passes.

    Returns:
        tuple[dict[int, np.ndarray], dict[str, float], plt.Figure]:
            ``(erf_maps_by_stride, erf_area_metrics, figure)``.
    """
    raw = unwrap_compiled(model)
    if not (
        hasattr(raw, "backbone")
        and hasattr(raw, "stage_indices")
        and hasattr(raw, "_pad_to_multiple")
    ):
        raise TypeError(
            "ERF analysis requires a pyramid model like TimmHeatmap."
        )

    was_training = raw.training
    orig_device = next(raw.parameters()).device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    raw.to(device).eval()

    reductions = list(raw.backbone.feature_info.reduction())
    stage_indices: list[int] = list(raw.stage_indices)
    strides = [reductions[i] for i in stage_indices]

    accum: dict[int, np.ndarray] = {}
    seen = 0
    pbar = tqdm(total=num_samples, desc="Computing ERF", leave=False)

    try:
        for batch in dataloader:
            images = batch["image"].to(device)
            for i in range(images.shape[0]):
                if seen >= num_samples:
                    break
                img = images[i : i + 1].detach().clone()
                h, w = img.shape[-2:]
                img.requires_grad_(True)

                x_pad = raw._pad_to_multiple(img)
                all_stages = raw.backbone(x_pad)

                for s_idx, stride in zip(
                    stage_indices, strides, strict=True
                ):
                    feat = all_stages[s_idx]
                    fh, fw = feat.shape[-2:]
                    center = feat[:, :, fh // 2, fw // 2].sum()
                    grad = torch.autograd.grad(
                        center, img, retain_graph=True
                    )[0]
                    erf = grad.detach().abs().mean(dim=1)[0, :h, :w]
                    erf_np = erf.float().cpu().numpy()
                    if stride in accum:
                        accum[stride] += erf_np
                    else:
                        accum[stride] = erf_np.copy()
                seen += 1
                pbar.update(1)
            if seen >= num_samples:
                break
    finally:
        pbar.close()
        raw.to(orig_device).train(was_training)

    metrics: dict[str, float] = {}
    erf_maps: dict[int, np.ndarray] = {}
    for stride in strides:
        erf = accum[stride] / max(seen, 1)
        max_val = float(erf.max())
        erf_norm = erf / max_val if max_val > 0 else erf
        erf_maps[stride] = erf_norm
        metrics[f"erf/stride_{stride}_area50"] = _energy_area_fraction(
            erf_norm, 0.50
        )
        metrics[f"erf/stride_{stride}_area90"] = _energy_area_fraction(
            erf_norm, 0.90
        )

    fig, axes = plt.subplots(
        1, len(strides), figsize=(4 * len(strides), 2.8), squeeze=False
    )
    for ax, stride in zip(axes[0], strides, strict=True):
        ax.imshow(erf_maps[stride], cmap="inferno", vmin=0.0, vmax=1.0)
        a50 = metrics[f"erf/stride_{stride}_area50"] * 100
        a90 = metrics[f"erf/stride_{stride}_area90"] * 100
        ax.set_title(f"stride {stride}\n50%: {a50:.1f}% | 90%: {a90:.1f}%")
        ax.axis("off")
    fig.tight_layout()
    return erf_maps, metrics, fig
