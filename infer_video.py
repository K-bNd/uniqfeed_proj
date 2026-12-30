from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from configs import CalibrationTrainConfig
from datamodules.soccerpitch import (
    IGNORED_CLASSES,
    SOCCERNET_MEAN,
    SOCCERNET_STD,
)
from main import get_config, pick_model


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove torch.compile '_orig_mod.' prefixes from checkpoint keys."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in state_dict.items()
    }


def _iter_video_frames(
    video_path: Path,
) -> tuple[Iterator[tuple[np.ndarray, str, dict | None]], float]:
    """Stream BGR frames from a video file (e.g. full-game .mp4/.mkv)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    def _gen() -> Iterator[tuple[np.ndarray, str, dict | None]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, f"frame_{idx:06d}", None
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def _resolve_match_frames(
    match_dir: Path, match_query: str | None
) -> tuple[str, list[Path]]:
    """Select one match from per_match_info.json sorted chronologically."""
    info_path = match_dir / "per_match_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}")
    per_match: dict[str, dict[str, dict]] = json.loads(info_path.read_text())

    if match_query:
        matches = [
            k for k in per_match if match_query.lower() in k.lower()
        ]
        if not matches:
            raise ValueError(f"No match matching '{match_query}'")
        key = max(matches, key=lambda k: len(per_match[k]))
    else:
        key = max(per_match, key=lambda k: len(per_match[k]))

    entries = sorted(
        per_match[key].items(),
        key=lambda kv: (
            kv[1].get("half", 0),
            kv[1].get("ms_time", 0),
            kv[1].get("replay_time", 0),
        ),
    )
    paths = [match_dir / fname for fname, _ in entries]
    return key, paths


def _iter_match_frames(
    match_dir: Path, match_query: str | None, fps: float = 5.0
) -> tuple[str, Iterator[tuple[np.ndarray, str, dict | None]], float]:
    """Yield BGR frames for a single match from per_match_info.json."""
    match_key, paths = _resolve_match_frames(match_dir, match_query)

    def _gen() -> Iterator[tuple[np.ndarray, str, dict | None]]:
        for p in paths:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            ann_path = p.with_suffix(".json")
            ann = (
                json.loads(ann_path.read_text()) if ann_path.exists() else None
            )
            yield frame, p.stem, ann

    return match_key, _gen(), fps


def _preprocess(
    frame_bgr: np.ndarray,
    width: int,
    height: int,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(rgb).to(device=device, non_blocking=True)
    t = t.permute(2, 0, 1).float().div_(255.0)
    return ((t - mean_t) / std_t).unsqueeze(0)


def _draw_points(
    frame: np.ndarray,
    probs: torch.Tensor,
    conf_threshold: float,
    ann: dict | None = None,
) -> int:
    """Draw predicted peaks (red X) and optional GT points (green circles)."""
    h, w = frame.shape[:2]
    hm_h, hm_w = probs.shape[-2:]

    if ann is not None:
        for name, pts in ann.items():
            if name in IGNORED_CLASSES or not pts:
                continue
            for p in pts:
                gx = round(p["x"] * w)
                gy = round(p["y"] * h)
                cv2.circle(frame, (gx, gy), 3, (0, 255, 0), -1, cv2.LINE_AA)

    conf_all, idx_all = probs.flatten(1).max(dim=-1)
    n_pred = 0
    for c in range(probs.shape[0]):
        conf = float(conf_all[c].item())
        if conf <= conf_threshold:
            continue
        idx = int(idx_all[c].item())
        px = round(((idx % hm_w) / hm_w) * w)
        py = round(((idx // hm_w) / hm_h) * h)
        cv2.drawMarker(
            frame,
            (px, py),
            (0, 0, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        n_pred += 1
    return n_pred


def _compute_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    fps = 1000.0 / np.maximum(arr, 1e-6)
    return {
        "avg_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p99_ms": float(np.percentile(arr, 99)),
        "avg_fps": float(fps.mean()),
        "min_fps": float(fps.min()),
        "max_fps": float(fps.max()),
        "low1_fps": float(np.percentile(fps, 1)),
    }


def _draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    n_pred: int,
    stats: dict[str, float],
    label: str,
) -> None:
    lines = [
        f"{label} | frame {frame_idx} | preds {n_pred}",
    ]
    if stats:
        lines.extend(
            [
                (
                    f"FPS avg {stats['avg_fps']:.1f} | "
                    f"1% low {stats['low1_fps']:.1f} | "
                    f"min {stats['min_fps']:.1f} | max {stats['max_fps']:.1f}"
                ),
                (
                    f"ms  avg {stats['avg_ms']:.1f} | "
                    f"p99 {stats['p99_ms']:.1f} | "
                    f"min {stats['min_ms']:.1f} | max {stats['max_ms']:.1f}"
                ),
            ]
        )

    pad = 8
    line_h = 20
    box_h = pad * 2 + line_h * len(lines)
    box_w = min(frame.shape[1] - 20, 560)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    y = 10 + pad + 14
    for line in lines:
        cv2.putText(
            frame,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += line_h


def _load_model(args, config: CalibrationTrainConfig, device: torch.device):
    out_ch = config.num_keypoints + int(config.background)
    model = pick_model(
        args.model,
        config.in_channels,
        out_ch,
        config.image_width,
        config.image_height,
        pretrained=False,
        backbone=config.backbone if args.model == "timm" else None,
        head_channels=config.head_channels,
        output_stride=config.output_stride,
        pad_multiple=config.pad_multiple,
    )
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = _strip_compile_prefix(ckpt.get("state_dict", ckpt))
        model_sd = {
            k.removeprefix("model."): v
            for k, v in sd.items()
            if k.startswith("model.")
        }
        model.load_state_dict(model_sd or sd, strict=True)
    model.to(device).eval()
    return model


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = ArgumentParser(
        description="Streaming video inference & benchmark harness."
    )
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument(
        "--match_dir",
        type=str,
        default="SoccerNet/SN-Calibration-2023/test",
    )
    parser.add_argument("--match", type=str, default=None)
    parser.add_argument("--list_matches", action="store_true")
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--output", type=str, default="inference_out.mp4")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--no_hud", action="store_true")
    args = parser.parse_args()

    if args.list_matches:
        info = json.loads(
            (Path(args.match_dir) / "per_match_info.json").read_text()
        )
        for n, k in sorted(
            ((len(v), k) for k, v in info.items()), reverse=True
        ):
            print(f"{n:4d} frames | {k}")
        return

    config = get_config(args.model, args.dataset, config_path=args.config)
    assert isinstance(config, CalibrationTrainConfig)
    if args.backbone:
        config.backbone = args.backbone
    conf_thr = (
        args.conf_threshold
        if args.conf_threshold is not None
        else config.conf_threshold
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "auto":
        if device.type == "cuda":
            amp_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            amp_dtype = None
    elif args.precision == "bf16":
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    model = _load_model(args, config, device)
    mean_t = torch.tensor(SOCCERNET_MEAN, device=device).view(3, 1, 1)
    std_t = torch.tensor(SOCCERNET_STD, device=device).view(3, 1, 1)

    if args.video:
        source_name = Path(args.video).name
        frames, out_fps = _iter_video_frames(Path(args.video))
    else:
        source_name, frames, out_fps = _iter_match_frames(
            Path(args.match_dir), args.match, fps=args.fps
        )
    print(f"Source: {source_name}")

    prec_label = (
        str(amp_dtype).replace("torch.", "") if amp_dtype else "fp32"
    )
    name = config.backbone if args.model == "timm" else args.model
    hud_label = f"{name} ({device.type}/{prec_label})"

    writer: cv2.VideoWriter | None = None
    latencies_ms: list[float] = []
    frame_idx = 0

    try:
        with torch.inference_mode():
            for frame_bgr, _fid, ann in frames:
                if args.max_frames and frame_idx >= args.max_frames:
                    break
                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        args.output, fourcc, out_fps, (w, h)
                    )

                _sync_if_cuda(device)
                t0 = time.perf_counter()
                inp = _preprocess(
                    frame_bgr,
                    config.image_width,
                    config.image_height,
                    device,
                    mean_t,
                    std_t,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_dtype is not None,
                ):
                    logits = model(inp)
                logits_f = logits.float()
                if config.background:
                    probs = logits_f.softmax(dim=1)[
                        0, : config.num_keypoints
                    ]
                else:
                    probs = logits_f.sigmoid()[0]
                _sync_if_cuda(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if frame_idx >= args.warmup:
                    latencies_ms.append(dt_ms)

                n_pred = _draw_points(frame_bgr, probs, conf_thr, ann=ann)
                if not args.no_hud:
                    _draw_hud(
                        frame_bgr,
                        frame_idx,
                        n_pred,
                        _compute_stats(latencies_ms),
                        hud_label,
                    )
                writer.write(frame_bgr)
                frame_idx += 1
    finally:
        if writer is not None:
            writer.release()

    stats = _compute_stats(latencies_ms)
    print(f"Processed {frame_idx} frames -> {args.output}")
    if stats:
        print(
            f"Benchmark ({len(latencies_ms)} timed frames, "
            f"warmup={args.warmup}):"
        )
        print(
            f"  FPS     avg={stats['avg_fps']:.2f} | "
            f"1% low={stats['low1_fps']:.2f} | "
            f"min={stats['min_fps']:.2f} | max={stats['max_fps']:.2f}"
        )
        print(
            f"  Latency avg={stats['avg_ms']:.2f}ms | "
            f"p99={stats['p99_ms']:.2f}ms | "
            f"min={stats['min_ms']:.2f}ms | max={stats['max_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
