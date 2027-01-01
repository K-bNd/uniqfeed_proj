import cv2
import numpy as np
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


def polyline_heatmaps(
    points: torch.Tensor,
    mask: torch.Tensor,
    size: tuple[int, int],
    sigma: float,
) -> torch.Tensor:
    """Render normalized polylines as continuous Gaussian-blurred heatmaps.

    Rasterizes connected segments with ``cv2.polylines`` (which clips
    out-of-bounds endpoints accurately to the canvas), applies Gaussian blur
    with standard deviation ``sigma``, and normalizes each non-empty channel
    so the line ridge peaks at ``1.0``.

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
    bsz, n_ch = points.shape[:2]
    pts_np = points.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy()
    out = np.zeros((bsz, n_ch, h, w), dtype=np.float32)

    k = max(3, round(sigma * 6.0) | 1)
    for b in range(bsz):
        for c in range(n_ch):
            valid = mask_np[b, c]
            if not valid.any():
                continue
            coords = pts_np[b, c, valid]
            px = np.round(coords[:, 0] * sx).astype(np.int32)
            py = np.round(coords[:, 1] * sy).astype(np.int32)
            xy = np.stack([px, py], axis=-1)
            canvas = out[b, c]
            if len(xy) >= 2:
                cv2.polylines(
                    canvas,
                    [xy.reshape(-1, 1, 2)],
                    isClosed=False,
                    color=1.0,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
            else:
                x0, y0 = int(xy[0, 0]), int(xy[0, 1])
                if 0 <= x0 < w and 0 <= y0 < h:
                    canvas[y0, x0] = 1.0
            if not canvas.any():
                continue
            if sigma > 0.0:
                blurred = cv2.GaussianBlur(
                    canvas, (k, k), sigmaX=sigma, sigmaY=sigma
                )
                peak = float(blurred.max())
                if peak > 0.0:
                    blurred /= peak
                out[b, c] = blurred

    return torch.from_numpy(out).to(device=points.device, dtype=torch.float32)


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
