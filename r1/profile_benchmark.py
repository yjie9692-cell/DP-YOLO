"""Unified parameter, GFLOPs, model-size, and GPU throughput profiler (fixes Table 7/8 inconsistency and C11).

Run ALL models in the EXACT same Ultralytics / PyTorch / GPU environment so parameter counts, GFLOPs,
and FPS are strictly consistent and reproducible.

Usage example on the server:
  python profile_benchmark.py \
    --models "YOLOv8m=yolov8m.pt" \
             "YOLO11m=yolo11m.pt" \
             "YOLOv12m=yolov12m.yaml" \
             "Three-level reference=runs/F_base_ciou_s0/weights/best.pt" \
             "DP-YOLO=runs/F_p2_custom_s0/weights/best.pt" \
    --imgsz 640 --batch 1 --warmup 50 --iters 200 --out results/profile_benchmark.csv

Add --half for FP16 benchmarking (default is FP32; run both if desired and report precision explicitly).
"""
import argparse
import csv
import os
import time
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params


def benchmark_model(name, source, imgsz=640, batch=1, warmup=50, iters=200, half=False, device="cuda:0"):
    use_cuda = torch.cuda.is_available() and device.startswith("cuda")
    dev = torch.device(device if use_cuda else "cpu")

    y = YOLO(source)
    # File size on disk (if checkpoint .pt exists)
    size_mb = os.path.getsize(source) / (1024 ** 2) if os.path.isfile(source) and source.endswith(".pt") else float("nan")

    # Fuse Conv+BN for fair inference profiling (standard Ultralytics inference mode)
    nn_model = y.model.to(dev).eval()
    try:
        nn_model.fuse()
    except Exception:
        pass

    params_m = get_num_params(nn_model) / 1e6
    gflops = get_flops(nn_model, imgsz=imgsz)

    # Number of detection scales (P levels)
    detect_layer = nn_model.model[-1] if hasattr(nn_model, "model") else None
    n_levels = int(getattr(detect_layer, "nl", -1))

    if half and use_cuda:
        nn_model = nn_model.half()

    dtype = torch.float16 if (half and use_cuda) else torch.float32
    dummy = torch.randn(batch, 3, imgsz, imgsz, device=dev, dtype=dtype)

    # 1) Pure model forward pass timing (no pre/post-processing)
    with torch.no_grad():
        for _ in range(warmup):
            _ = nn_model(dummy)
        if use_cuda:
            torch.cuda.synchronize(dev)

        latencies_ms = []
        for _ in range(iters):
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = nn_model(dummy)
            if use_cuda:
                torch.cuda.synchronize(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    raw_ms = float(np.mean(latencies_ms))
    raw_sd = float(np.std(latencies_ms, ddof=1)) if len(latencies_ms) > 1 else 0.0
    raw_fps = (1000.0 * batch) / raw_ms

    # 2) End-to-end Ultralytics predict() timing (includes preprocess + forward + NMS)
    dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    dummy_batch = [dummy_img] * batch
    for _ in range(min(warmup, 20)):
        _ = y.predict(dummy_batch, imgsz=imgsz, half=(half and use_cuda), device=device, verbose=False)
    if use_cuda:
        torch.cuda.synchronize(dev)

    e2e_ms_list = []
    for _ in range(min(iters, 100)):
        if use_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        _ = y.predict(dummy_batch, imgsz=imgsz, half=(half and use_cuda), device=device, verbose=False)
        if use_cuda:
            torch.cuda.synchronize(dev)
        e2e_ms_list.append((time.perf_counter() - t0) * 1000.0)

    e2e_ms = float(np.mean(e2e_ms_list))
    e2e_fps = (1000.0 * batch) / e2e_ms

    return {
        "Model": name,
        "Source": source,
        "Levels": n_levels,
        "Params_M": round(params_m, 3),
        "GFLOPs": round(float(gflops), 2),
        "Size_MB": ("" if np.isnan(size_mb) else round(size_mb, 2)),
        "Precision": ("FP16" if (half and use_cuda) else "FP32"),
        "Batch": batch,
        "Raw_ms_mean": round(raw_ms, 3),
        "Raw_ms_sd": round(raw_sd, 3),
        "Raw_FPS": round(raw_fps, 1),
        "E2E_ms_mean": round(e2e_ms, 3),
        "E2E_FPS": round(e2e_fps, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs of 'DisplayName=path_to_pt_or_yaml'")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--half", action="store_true", help="Benchmark in FP16 on CUDA")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="profile_benchmark.csv")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Environment: Ultralytics {ultralytics.__version__} | PyTorch {torch.__version__} | "
          f"CUDA {torch.version.cuda} | Device: {gpu_name}")
    print(f"Protocol: imgsz={args.imgsz}, batch={args.batch}, precision={'FP16' if args.half else 'FP32'}, "
          f"warmup={args.warmup}, iters={args.iters}, torch.cuda.synchronize=True\n")

    rows = []
    for item in args.models:
        if "=" not in item:
            raise ValueError(f"Expected 'Name=source', got: {item}")
        name, src = item.split("=", 1)
        row = benchmark_model(
            name.strip(), src.strip(),
            imgsz=args.imgsz, batch=args.batch, warmup=args.warmup, iters=args.iters,
            half=args.half, device=args.device
        )
        rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Print markdown summary for direct copy into manuscript
    print("| Model | Levels | Params (M) | GFLOPs | Size (MB) | Forward (ms) | Forward FPS | E2E (ms) | E2E FPS |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['Model']} | {r['Levels']} | {r['Params_M']:.3f} | {r['GFLOPs']:.1f} | {r['Size_MB']} | "
              f"{r['Raw_ms_mean']:.2f}±{r['Raw_ms_sd']:.2f} | {r['Raw_FPS']:.1f} | {r['E2E_ms_mean']:.2f} | {r['E2E_FPS']:.1f} |")
    print(f"\nSaved CSV: {args.out}")


if __name__ == "__main__":
    main()
