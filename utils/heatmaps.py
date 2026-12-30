import torch


def gaussian_heatmaps(
    points: torch.Tensor,
    mask: torch.Tensor,
    size: tuple[int, int],
    sigma: float,
) -> torch.Tensor:
    """Render normalized points as 2D Gaussian heatmaps.

    Args:
        points (torch.Tensor): Normalized coords of shape ``(B, C, K, 2)``.
        mask (torch.Tensor): Boolean validity mask of shape ``(B, C, K)``.
        size (tuple[int, int]): Output heatmap ``(H, W)`` size.
        sigma (float): Gaussian standard deviation in heatmap pixels.

    Returns:
        torch.Tensor: Heatmap tensor of shape ``(B, C, H, W)``.
    """
    h, w = size
    sx = float(max(w - 1, 1))
    sy = float(max(h - 1, 1))
    xs = torch.arange(w, device=points.device, dtype=torch.float32)
    ys = torch.arange(h, device=points.device, dtype=torch.float32)

    gx = torch.exp(-((xs - points[..., 0:1] * sx) ** 2) / (2 * sigma**2))
    gy = torch.exp(-((ys - points[..., 1:2] * sy) ** 2) / (2 * sigma**2))
    gx = gx * mask[..., None]

    heatmaps = gy[..., :, None] * gx[..., None, :]  # (B, C, K, H, W)
    return heatmaps.amax(dim=2)


def logits_to_probs(
    logits: torch.Tensor,
    background: bool,
    num_channels: int | None = None,
) -> torch.Tensor:
    """Convert raw logits to probabilities, optionally slicing foreground.

    Args:
        logits (torch.Tensor): Raw model output logits ``(B, C', H, W)``.
        background (bool): Use softmax if True (trailing bg), else sigmoid.
        num_channels (int | None): Optional number of leading channels to keep.

    Returns:
        torch.Tensor: Float probability tensor.
    """
    logits_f = logits.float()
    probs = logits_f.softmax(dim=1) if background else logits_f.sigmoid()
    if num_channels is not None:
        return probs[:, :num_channels]
    return probs


def extract_peaks(
    probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized argmax peak coordinates and confidences per channel.

    Uses ``w - 1`` / ``h - 1`` scaling so border indices map cleanly to
    ``0.0`` and ``1.0``.

    Args:
        probs (torch.Tensor): Foreground probability maps ``(B, C, H, W)``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            ``(coords_norm, conf)`` with shapes ``(B, C, 2)`` and ``(B, C)``.
    """
    h, w = probs.shape[-2:]
    conf, index = probs.flatten(2).max(dim=-1)
    px = (index % w).float() / max(w - 1, 1)
    py = (index // w).float() / max(h - 1, 1)
    return torch.stack([px, py], dim=-1), conf
