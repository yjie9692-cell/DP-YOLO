"""Real-tile RTX 4090 inference timing benchmark (conf=0.25 & conf=0.001, FP32 & FP16).

Eliminates synthetic-input NMS understatement by timing 200 real M_test canopy tiles
(preloaded in RAM to exclude disk I/O) on all four trained 4-class checkpoints.
Also records average detections per tile and real-photograph tiling + merge overhead.
"""
import argparse
import csv
import glob
import os
import time
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_real_tiles(tile_dir, n_tiles=200, imgsz=640):
    files = sorted(
        f for f in glob.glob(os.path.join(tile_dir, "*"))
        if f.lower().endswith(IMG_EXT)
    )
    if not files:
        raise FileNotFoundError(f"No tile images found in {tile_dir}")
    # Deterministic evenly spaced stride across the full M_test set
    step = max(len(files) // n_tiles, 1)
    chosen = files[::step][:n_tiles]
    imgs = []
    for f in chosen:
        im = cv2.imread(f)
        if im is None:
            continue
        if im.shape[0] != imgsz or im.shape[1] != imgsz:
            im = cv2.resize(im, (imgsz, imgsz))
        imgs.append(im)
    if len(imgs) < 20:
        raise RuntimeError(f"Too few readable tiles ({len(imgs)}) in {tile_dir}")
    return imgs


def starts(L, tile, stride):
    s = list(range(0, max(L - tile, 0) + 1, stride))
    if s[-1] != max(L - tile, 0):
        s.append(max(L - tile, 0))
    return s


def benchmark_model_real(
    name,
    weight_path,
    real_imgs,
    imgsz=640,
    warmup_fwd=50,
    iters_fwd=200,
    warmup_pred=20,
    half=False,
    confs=(0.25, 0.001),
    iou=0.7,
    max_det=300,
    device="cuda:0",
):
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Missing checkpoint for {name}: {weight_path}")
    use_cuda = torch.cuda.is_available() and device.startswith("cuda")
    dev = torch.device(device if use_cuda else "cpu")

    size_mb = os.path.getsize(weight_path) / (1024 ** 2)
    y = YOLO(weight_path)
    nn_model = y.model.to(dev).eval()
    try:
        nn_model.fuse()
    except Exception as e:
        print(f"[warn] fuse() skipped for {name}: {e}")

    params_m = get_num_params(nn_model) / 1e6
    gflops = float(get_flops(nn_model, imgsz=imgsz))
    detect_layer = nn_model.model[-1] if hasattr(nn_model, "model") else None
    n_levels = int(getattr(detect_layer, "nl", -1))

    # 1) Pure forward pass on real tile tensor (batch=1)
    fwd_model = nn_model.half() if (half and use_cuda) else nn_model.float()
    dtype = torch.float16 if (half and use_cuda) else torch.float32
    rgb0 = cv2.cvtColor(real_imgs[0], cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    x0 = torch.from_numpy(np.ascontiguousarray(rgb0)).unsqueeze(0).to(dev, dtype=dtype) / 255.0

    with torch.no_grad():
        for _ in range(warmup_fwd):
            _ = fwd_model(x0)
        if use_cuda:
            torch.cuda.synchronize(dev)
        fwd_ms = []
        for _ in range(iters_fwd):
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = fwd_model(x0)
            if use_cuda:
                torch.cuda.synchronize(dev)
            fwd_ms.append((time.perf_counter() - t0) * 1000.0)

    fwd_mean = float(np.mean(fwd_ms))
    fwd_sd = float(np.std(fwd_ms, ddof=1))
    fwd_fps = 1000.0 / fwd_mean

    # Reload fresh YOLO object for clean predict() timing (avoids half/float state clash)
    y_pred = YOLO(weight_path)
    rows = []
    for conf in confs:
        for i in range(min(warmup_pred, len(real_imgs))):
            _ = y_pred.predict(
                real_imgs[i],
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                half=(half and use_cuda),
                device=device,
                verbose=False,
            )
        if use_cuda:
            torch.cuda.synchronize(dev)

        pred_ms = []
        det_counts = []
        for im in real_imgs:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            res = y_pred.predict(
                im,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                half=(half and use_cuda),
                device=device,
                verbose=False,
            )
            if use_cuda:
                torch.cuda.synchronize(dev)
            pred_ms.append((time.perf_counter() - t0) * 1000.0)
            det_counts.append(len(res[0].boxes))

        p_mean = float(np.mean(pred_ms))
        p_sd = float(np.std(pred_ms, ddof=1))
        p_fps = 1000.0 / p_mean
        avg_dets = float(np.mean(det_counts))

        rows.append({
            "Model": name,
            "Weight": weight_path,
            "Levels": n_levels,
            "Params_M": round(params_m, 3),
            "GFLOPs": round(gflops, 2),
            "Size_MB": round(size_mb, 2),
            "Precision": "FP16" if (half and use_cuda) else "FP32",
            "Conf": conf,
            "NMS_IoU": iou,
            "N_real_tiles": len(real_imgs),
            "Fwd_ms_mean": round(fwd_mean, 3),
            "Fwd_ms_sd": round(fwd_sd, 3),
            "Fwd_FPS": round(fwd_fps, 1),
            "Tile_ms_mean": round(p_mean, 3),
            "Tile_ms_sd": round(p_sd, 3),
            "Tile_FPS": round(p_fps, 1),
            "Avg_dets_per_tile": round(avg_dets, 2),
            "Photo_FPS_24tiles": round(p_fps / 24.0, 2),
            "Photo_FPS_20tiles": round(p_fps / 20.0, 2),
        })
    return rows


def benchmark_whole_photo_e2e(weight_path, src_img_dir, stride=819, conf=0.25, iou=0.6, merge_iou=0.5, n_photos=10, device="cuda:0"):
    """Measure full end-to-end canopy photograph latency (tiling + tile predict + cross-tile NMS)."""
    files = sorted(
        f for f in glob.glob(os.path.join(src_img_dir, "*"))
        if f.lower().endswith(IMG_EXT)
    )[:n_photos]
    if not files:
        return None
    photos = [cv2.imread(f) for f in files]
    photos = [p for p in photos if p is not None]
    if not photos:
        return None

    use_cuda = torch.cuda.is_available() and device.startswith("cuda")
    dev = torch.device(device if use_cuda else "cpu")
    y = YOLO(weight_path)

    # Warm-up 1 photo
    def run_one(img):
        H, W = img.shape[:2]
        crops, offs = [], []
        for yy in starts(H, 1024, stride):
            for xx in starts(W, 1024, stride):
                crops.append(img[yy:yy + 1024, xx:xx + 1024])
                offs.append((xx, yy))
        allp = []
        for crop, (ox, oy) in zip(crops, offs):
            r = y.predict(crop, imgsz=640, conf=conf, iou=iou, max_det=300, device=device, verbose=False)[0]
            if len(r.boxes) == 0:
                continue
            xy = r.boxes.xyxy.cpu().numpy().copy()
            xy[:, [0, 2]] += ox
            xy[:, [1, 3]] += oy
            allp.append(np.concatenate([xy, r.boxes.conf.cpu().numpy()[:, None], r.boxes.cls.cpu().numpy()[:, None]], 1))
        if allp:
            p = np.concatenate(allp, 0)
            _ = batched_nms(torch.tensor(p[:, :4]), torch.tensor(p[:, 4]), torch.tensor(p[:, 5]).long(), merge_iou)
        return len(crops)

    _ = run_one(photos[0])
    if use_cuda:
        torch.cuda.synchronize(dev)
    times_ms = []
    n_tiles = 0
    for im in photos:
        if use_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        n_tiles = run_one(im)
        if use_cuda:
            torch.cuda.synchronize(dev)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    sd_ms = float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0
    return {
        "stride": stride,
        "conf": conf,
        "n_photos": len(photos),
        "tiles_per_photo": n_tiles,
        "e2e_photo_ms_mean": round(mean_ms, 1),
        "e2e_photo_ms_sd": round(sd_ms, 1),
        "e2e_photo_FPS": round(1000.0 / mean_ms, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs of 'DisplayName=path_to_pt'")
    ap.add_argument("--tile-dir", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test")
    ap.add_argument("--src-img-dir", default="/root/peanut_supp/r1/src_test/images")
    ap.add_argument("--n-tiles", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="/root/peanut_supp/r1/plant_prot_verify")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Environment: Ultralytics {ultralytics.__version__} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPU: {gpu_name}")
    real_imgs = load_real_tiles(args.tile_dir, n_tiles=args.n_tiles, imgsz=args.imgsz)
    print(f"Loaded {len(real_imgs)} real M_test tiles into RAM from {args.tile_dir}\n")

    all_rows = []
    for half in (False, True):
        prec = "FP16" if half else "FP32"
        print(f"=== Benchmarking {prec} on {len(real_imgs)} real M_test tiles (conf=0.25 & 0.001) ===")
        for item in args.models:
            name, wt = item.split("=", 1)
            rows = benchmark_model_real(
                name.strip(),
                wt.strip(),
                real_imgs,
                imgsz=args.imgsz,
                half=half,
                confs=(0.25, 0.001),
                iou=args.iou,
                device=args.device,
            )
            all_rows.extend(rows)
            for r in rows:
                print(
                    f"  {r['Model']:22s} | {r['Precision']} | conf={r['Conf']:<5} | "
                    f"Fwd={r['Fwd_ms_mean']:.3f}±{r['Fwd_ms_sd']:.3f}ms ({r['Fwd_FPS']:.1f} FPS) | "
                    f"Tile={r['Tile_ms_mean']:.3f}±{r['Tile_ms_sd']:.3f}ms ({r['Tile_FPS']:.1f} FPS) | "
                    f"dets={r['Avg_dets_per_tile']:.1f}"
                )

    csv_path = os.path.join(args.out_dir, "real_tile_bench.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Also measure actual end-to-end whole-photograph timing (tiling + predict + merge) for DP-YOLO (CIoU)
    photo_rows = []
    if os.path.isdir(args.src_img_dir):
        print(f"\n=== Measuring true end-to-end whole-photograph latency on 10 real photos ({args.src_img_dir}) ===")
        for item in args.models:
            name, wt = item.split("=", 1)
            if "DP-YOLO (CIoU)" in name or "YOLO11m" in name or "YOLOv12m" in name or "DP-YOLO + P2" in name:
                for st in (819, 922):
                    for cf in (0.25, 0.001):
                        pr = benchmark_whole_photo_e2e(wt.strip(), args.src_img_dir, stride=st, conf=cf, n_photos=10, device=args.device)
                        if pr:
                            pr["Model"] = name.strip()
                            photo_rows.append(pr)
                            print(f"  {pr['Model']:22s} | stride={st} | conf={cf:<5} | {pr['e2e_photo_ms_mean']:.1f}±{pr['e2e_photo_ms_sd']:.1f} ms/photo ({pr['e2e_photo_FPS']:.2f} photos/s)")

    if photo_rows:
        pcsv = os.path.join(args.out_dir, "real_photo_e2e_bench.csv")
        with open(pcsv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["Model", "stride", "conf", "n_photos", "tiles_per_photo", "e2e_photo_ms_mean", "e2e_photo_ms_sd", "e2e_photo_FPS"])
            w.writeheader()
            w.writerows(photo_rows)

    md_path = os.path.join(args.out_dir, "real_tile_bench.md")
    lines = [
        f"# Real M_test Tile Timing Benchmark ({gpu_name}, {len(real_imgs)} real tiles)",
        "",
        "| Model | Prec | Conf | Params (M) | GFLOPs | Fwd (ms / FPS) | Real-tile (ms / FPS) | Avg dets/tile | Photo FPS (24/20 tiles) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['Model']} | {r['Precision']} | {r['Conf']} | {r['Params_M']:.3f} | {r['GFLOPs']:.2f} | "
            f"{r['Fwd_ms_mean']:.3f}±{r['Fwd_ms_sd']:.3f} / {r['Fwd_FPS']:.1f} | "
            f"{r['Tile_ms_mean']:.3f}±{r['Tile_ms_sd']:.3f} / {r['Tile_FPS']:.1f} | "
            f"{r['Avg_dets_per_tile']:.1f} | {r['Photo_FPS_24tiles']:.2f} / {r['Photo_FPS_20tiles']:.2f} |"
        )
    if photo_rows:
        lines += [
            "",
            "## True End-to-End Whole-Photograph Latency (Tiling + Predict + Cross-Tile NMS, FP32, 10 photos)",
            "",
            "| Model | Stride | Conf | Tiles | E2E Photo (ms) | Photos/s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for pr in photo_rows:
            lines.append(
                f"| {pr['Model']} | {pr['stride']} | {pr['conf']} | {pr['tiles_per_photo']} | "
                f"{pr['e2e_photo_ms_mean']:.1f}±{pr['e2e_photo_ms_sd']:.1f} | {pr['e2e_photo_FPS']:.2f} |"
            )
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved: {csv_path}\nSaved: {md_path}")


if __name__ == "__main__":
    main()
