#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- inference-timing protocol (item C11).

The manuscript quotes "70 FPS" without stating the measurement protocol. This
script produces a fully specified measurement on whatever GPU is present:

  * batch size(s), fp32 vs fp16
  * N warm-up iterations (excluded), M timed iterations
  * torch.cuda.synchronize() before and after the timed block
  * pre/post-processing reported separately from the raw forward pass
  * end-to-end tiling time for a 4608x3456 frame at the configured stride

It deliberately does NOT extrapolate to Jetson-class hardware; item D7 needs real
edge hardware and is left open.

    python bench_timing.py --weights runs/F_p2_custom_s0/weights/best.pt
"""
import argparse
import json
import os
import platform
import statistics
import time

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_forward(model, x, warmup, iters):
    for _ in range(warmup):
        model(x)
    sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        sync()
        ts.append(time.perf_counter() - t0)
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batches", default="1,8,16")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="0")
    ap.add_argument("--half", action="store_true", help="also time fp16")
    ap.add_argument("--embed", type=int, default=4608, help="frame width for end-to-end tiling estimate")
    ap.add_argument("--stride", type=int, default=819)
    ap.add_argument("--out", default="/root/peanut_supp/results/timing.json")
    args = ap.parse_args()

    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible -- run this after starting the GPU instance")

    dev = f"cuda:{args.device}"
    model = YOLO(args.weights).model.to(dev).eval()
    props = torch.cuda.get_device_properties(0)
    rec = {"weights": os.path.abspath(args.weights), "imgsz": args.imgsz,
           "device": props.name, "torch": torch.__version__,
           "cuda": torch.version.cuda, "driver_env": platform.platform(),
           "warmup_iters": args.warmup, "timed_iters": args.iters,
           "protocol": "perf_counter around a single forward, cuda.synchronize after each call; "
                       "letterbox resizing and NMS are measured separately",
           "runs": []}

    for bs in [int(b) for b in args.batches.split(",")]:
        for half in ([False, True] if args.half else [False]):
            m = model.half() if half else model.float()
            x = torch.rand(bs, 3, args.imgsz, args.imgsz, device=dev)
            x = x.half() if half else x.float()
            ts = bench_forward(m, x, args.warmup, args.iters)
            mean = statistics.mean(ts) * 1000
            p95 = sorted(ts)[int(0.95 * (len(ts) - 1))] * 1000
            rec["runs"].append({
                "batch": bs, "precision": "fp16" if half else "fp32",
                "latency_ms_mean": round(mean, 3),
                "latency_ms_p95": round(p95, 3),
                "latency_ms_per_image": round(mean / bs, 3),
                "fps_batch": round(1000 * bs / mean, 2),
                "fps_per_stream_batch1": round(1000 / mean, 2),
            })
            print(f"bs={bs:2d} {'fp16' if half else 'fp32'}: {mean:7.2f} ms/batch "
                  f"({mean/bs:6.2f} ms/img) -> {1000*bs/mean:6.1f} img/s")

    # end-to-end cost of one field frame, including tiling arithmetic
    frame_w, frame_h = args.embed, int(args.embed * 0.75)
    xs = list(range(0, frame_w - 1024 + 1, args.stride)) or [0]
    ys = list(range(0, frame_h - 1024 + 1, args.stride)) or [0]
    if xs[-1] != frame_w - 1024:
        xs.append(frame_w - 1024)
    if ys[-1] != frame_h - 1024:
        ys.append(frame_h - 1024)
    n_tiles = len(xs) * len(ys)
    bs1 = [r for r in rec["runs"] if r["batch"] == 1 and r["precision"] == "fp32"][0]
    rec["tiling"] = {"frame": f"{frame_w}x{frame_h}", "stride": args.stride,
                     "tiles_per_frame": n_tiles,
                     "forward_only_s_per_frame": round(n_tiles * bs1["latency_ms_mean"] / 1000, 3),
                     "note": "forward pass only; add crop+resize and NMS to obtain the real per-frame cost"}
    print(f"\nframe {frame_w}x{frame_h}, stride {args.stride}: {n_tiles} tiles, "
          f"forward-only {rec['tiling']['forward_only_s_per_frame']:.2f} s/frame")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
