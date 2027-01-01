from __future__ import annotations

import shutil
import subprocess
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from configs import CalibrationTrainConfig
from models import TimmHeatmap
from utils.runtime import (
    build_model,
    load_checkpoint_into_model,
    load_config,
    resolve_amp_dtype,
)


def _stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    fps = 1000.0 / np.maximum(arr, 1e-6)
    return {
        "avg_ms": float(arr.mean()),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "avg_fps": float(fps.mean()),
        "low1_fps": float(np.percentile(fps, 1)),
    }


def _print_row(name: str, s: dict[str, float]) -> None:
    print(
        f"{name:24s} | avg={s['avg_ms']:6.2f}ms | p99={s['p99_ms']:6.2f}ms | "
        f"min={s['min_ms']:6.2f}ms | max={s['max_ms']:6.2f}ms | "
        f"fps={s['avg_fps']:6.1f} | 1% low={s['low1_fps']:6.1f}"
    )


def _load_model(args, config: CalibrationTrainConfig, device: torch.device):
    if args.hf_model and args.ckpt:
        raise ValueError("Pass either --ckpt or --hf_model, not both.")
    if args.hf_model:
        model = TimmHeatmap.from_pretrained(args.hf_model)
        return model.to(device).eval()
    model = build_model(args.model, config, pretrained=False)
    if args.ckpt:
        load_checkpoint_into_model(model, args.ckpt)
    return model.to(device).eval()


def benchmark_pytorch(
    model: torch.nn.Module,
    sample: torch.Tensor,
    warmup: int,
    iters: int,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Benchmark eager PyTorch inference latency and return output + stats.

    Args:
        model (torch.nn.Module): Model in eval mode.
        sample (torch.Tensor): Input tensor on target device.
        warmup (int): Number of untimed warmup iterations.
        iters (int): Number of timed iterations.
        amp_dtype (torch.dtype | None): Optional autocast dtype.

    Returns:
        tuple[np.ndarray, dict[str, float]]:
            ``(reference_output_numpy, latency_stats_dict)``.
    """
    device = sample.device
    latencies: list[float] = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                out = model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                latencies.append(dt_ms)
    return out.float().cpu().numpy(), _stats(latencies)


def export_onnx(
    model: torch.nn.Module,
    sample: torch.Tensor,
    onnx_path: Path,
    opset: int = 18,
) -> None:
    """Export a PyTorch model to a static-shape ONNX graph.

    Args:
        model (torch.nn.Module): Model in eval mode.
        sample (torch.Tensor): Example input tensor defining static shape.
        onnx_path (Path): Destination ``.onnx`` path.
        opset (int): ONNX opset version to export with.
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
    )
    size_mb = onnx_path.stat().st_size / 1e6
    print(f"Exported ONNX -> {onnx_path} ({size_mb:.1f} MB)")


def benchmark_onnxruntime(
    onnx_path: Path,
    sample_np: np.ndarray,
    ref_out: np.ndarray,
    warmup: int,
    iters: int,
    provider: str,
) -> dict[str, float] | None:
    """Benchmark an ONNX model with a specific ONNX Runtime provider.

    Args:
        onnx_path (Path): Path to the exported ``.onnx`` model.
        sample_np (np.ndarray): Input float32 numpy array.
        ref_out (np.ndarray): Reference PyTorch output for parity check.
        warmup (int): Number of untimed warmup iterations.
        iters (int): Number of timed iterations.
        provider (str): ONNX Runtime execution provider name.

    Returns:
        dict[str, float] | None: Latency stats dict, or None if unavailable.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print(
            f"[skip] {provider}: onnxruntime not installed "
            "(uv pip install onnxruntime-gpu)"
        )
        return None

    available = ort.get_available_providers()
    if provider not in available:
        print(f"[skip] {provider} not available in {available}")
        return None

    try:
        sess = ort.InferenceSession(str(onnx_path), providers=[provider])
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[skip] {provider} failed to initialize: {exc}")
        return None
    if provider not in sess.get_providers():
        print(f"[skip] {provider} fell back to {sess.get_providers()}")
        return None
    inp_name = sess.get_inputs()[0].name
    latencies: list[float] = []
    out = None
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        out = sess.run(None, {inp_name: sample_np})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            latencies.append(dt_ms)
    if out is not None:
        max_diff = float(np.abs(out - ref_out).max())
        print(f"  [{provider}] max abs diff vs PyTorch: {max_diff:.2e}")
    return _stats(latencies)


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = True,
) -> bool:
    """Compile an ONNX file into a TensorRT engine using ``trtexec``.

    Args:
        onnx_path (Path): Path to the input ``.onnx`` model.
        engine_path (Path): Destination ``.engine`` path.
        fp16 (bool): Whether to enable FP16 precision during build.

    Returns:
        bool: True if the engine was built, False if ``trtexec`` is missing.
    """
    trtexec = shutil.which("trtexec")
    if trtexec is None:
        print(
            "[skip] trtexec not found on PATH. Install TensorRT or use the "
            "NVIDIA PyTorch/TensorRT container to compile .engine files."
        )
        return False
    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--skipInference",
    ]
    if fp16:
        cmd.append("--fp16")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built TensorRT engine -> {engine_path}")
    return True


def main() -> None:
    """Export a model to ONNX/TensorRT and run inference benchmarks."""
    parser = ArgumentParser(
        description="Export to ONNX/TensorRT and benchmark inference."
    )
    parser.add_argument("--dataset", type=str, default="sn-calibration-2023")
    parser.add_argument("--model", type=str, default="timm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument(
        "--hf_model",
        type=str,
        default=None,
        help="Hugging Face model repo ID to load via from_pretrained.",
    )
    parser.add_argument("--onnx", type=str, default="exports/model.onnx")
    parser.add_argument("--engine", type=str, default="exports/model.engine")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--export_onnx", action="store_true")
    parser.add_argument("--build_trt", action="store_true")
    parser.add_argument("--fp32_trt", action="store_true")
    args = parser.parse_args()

    config = load_config(args.dataset, config_path=args.config)
    assert isinstance(config, CalibrationTrainConfig)
    if args.backbone:
        config.backbone = args.backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args, config, device)
    sample = torch.randn(
        1,
        config.in_channels,
        config.image_height,
        config.image_width,
        device=device,
    )

    label = (
        args.hf_model
        if args.hf_model
        else (config.backbone if args.model == "timm" else args.model)
    )
    print(
        f"Benchmarking {label} "
        f"on {device.type} | input={tuple(sample.shape)} | "
        f"warmup={args.warmup} | iters={args.iters}"
    )

    ref_out, pt_fp32 = benchmark_pytorch(
        model, sample, args.warmup, args.iters, amp_dtype=None
    )
    _print_row("PyTorch fp32", pt_fp32)

    if device.type == "cuda":
        amp = resolve_amp_dtype("auto", device)
        _, pt_amp = benchmark_pytorch(
            model, sample, args.warmup, args.iters, amp_dtype=amp
        )
        _print_row(f"PyTorch {str(amp).replace('torch.', '')}", pt_amp)

    onnx_path = Path(args.onnx)
    if args.export_onnx:
        export_onnx(model, sample, onnx_path, opset=args.opset)

    if onnx_path.exists():
        sample_np = sample.cpu().numpy().astype(np.float32)
        for prov in (
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ):
            res = benchmark_onnxruntime(
                onnx_path, sample_np, ref_out, args.warmup, args.iters, prov
            )
            if res is not None:
                _print_row(f"ORT {prov.replace('ExecutionProvider', '')}", res)

    if args.build_trt:
        if not onnx_path.exists():
            export_onnx(model, sample, onnx_path, opset=args.opset)
        build_trt_engine(onnx_path, Path(args.engine), fp16=not args.fp32_trt)


if __name__ == "__main__":
    main()
