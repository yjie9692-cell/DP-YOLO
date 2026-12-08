#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- qualitative comparison with ground truth (item C9).

Figure 12 of the manuscript compares detectors without showing the reference
boxes, which makes the claimed localisation differences impossible to verify.
This script draws, for every selected sample:

    green solid   ground-truth box
    red solid     true positive  (IoU >= 0.5, class match)
    orange solid  false positive (no matching GT)
    blue dashed   false negative (GT with no matching prediction)

and writes one PNG per sample plus a montage, so the caption can state exactly
what is drawn.

    python viz_fpfn.py --weights A.pt B.pt --names DPYOLO YOLOv8m --n 6
    python viz_fpfn.py --weights A.pt --mode worst   # samples with most errors
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLS = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]
C_GT, C_TP, C_FP, C_FN = (0, 200, 0), (220, 30, 30), (255, 150, 0), (30, 90, 230)


def load_gt(label_path, w, h):
    g = []
    if not os.path.exists(label_path):
        return np.zeros((0, 5))
    for line in open(label_path):
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0])
        cx, cy, bw, bh = map(float, p[1:5])
        g.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(g).reshape(-1, 5)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def draw(path, gt, pb, pc, ps, out_path, title=""):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(12, W // 55))
    except OSError:
        font = ImageFont.load_default()
    lw = max(2, W // 320)

    ious = iou_matrix(pb, gt[:, 1:])
    hit_gt = set()
    for k in range(len(pb)):
        best, bj = 0.0, -1
        for j in np.where(gt[:, 0].astype(int) == pc[k])[0] if len(gt) else []:
            if ious[k, j] > best:
                best, bj = ious[k, j], j
        tp = best >= 0.5
        if tp:
            hit_gt.add(bj)
        col = C_TP if tp else C_FP
        d.rectangle([pb[k, 0], pb[k, 1], pb[k, 2], pb[k, 3]], outline=col, width=lw)
        d.text((pb[k, 0] + 2, max(0, pb[k, 1] - W // 45)),
               f"{CLS[pc[k]][:9]} {ps[k]:.2f}", fill=col, font=font)
    for j in range(len(gt)):
        d.rectangle([gt[j, 1], gt[j, 2], gt[j, 3], gt[j, 4]], outline=C_GT, width=lw + 1)
        if j not in hit_gt:
            x1, y1, x2, y2 = gt[j, 1], gt[j, 2], gt[j, 3], gt[j, 4]
            for t in range(0, int(max(x2 - x1, y2 - y1)), lw * 4):
                d.line([x1 + t, y1, min(x1 + t + lw * 2, x2), y1], fill=C_FN, width=lw)
                d.line([x1 + t, y2, min(x1 + t + lw * 2, x2), y2], fill=C_FN, width=lw)
                d.line([x1, y1 + t, x1, min(y1 + t + lw * 2, y2)], fill=C_FN, width=lw)
                d.line([x2, y1 + t, x2, min(y1 + t + lw * 2, y2)], fill=C_FN, width=lw)
            d.text((x1 + 2, y2 + 2), f"missed {CLS[gt[j, 0].astype(int)][:9]}", fill=C_FN, font=font)
    if title:
        d.rectangle([0, 0, W, W // 22], fill=(255, 255, 255))
        d.text((4, 2), title, fill=(0, 0, 0), font=font)
    im.save(out_path)
    return {"tp": len(hit_gt), "n_gt": len(gt), "n_pred": len(pb),
            "fp": int(len(pb) - len(hit_gt)), "fn": int(len(gt) - len(hit_gt))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--images", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test")
    ap.add_argument("--labels", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--mode", default="worst", choices=["worst", "best", "first"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="/root/peanut_supp/figures")
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    names = args.names or [os.path.basename(os.path.dirname(os.path.dirname(w))) for w in args.weights]

    summary = {}
    for w, nm in zip(args.weights, names):
        model = YOLO(w)
        scored = []
        for ip in imgs[:120]:  # pool for selecting samples
            stem = os.path.splitext(os.path.basename(ip))[0]
            gt = load_gt(os.path.join(args.labels, stem + ".txt"), 640, 640)
            r = model.predict(source=ip, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
            pb = r.boxes.xyxy.cpu().numpy() if (r.boxes is not None and len(r.boxes)) else np.zeros((0, 4))
            pc = r.boxes.cls.cpu().numpy().astype(int) if len(pb) else np.zeros(0, dtype=int)
            ps = r.boxes.conf.cpu().numpy() if len(pb) else np.zeros(0)
            ious = iou_matrix(pb, gt[:, 1:])
            hit = 0
            for k in range(len(pb)):
                best = max([ious[k, j] for j in np.where(gt[:, 0].astype(int) == pc[k])[0]], default=0.0)
                hit += best >= 0.5
            err = (len(gt) - hit) + (len(pb) - hit)
            scored.append((err, ip, gt, pb, pc, ps))
        scored.sort(key=lambda t: -t[0] if args.mode == "worst" else (t[0] if args.mode == "best" else 0))
        picked = scored[:args.n]
        rows = []
        for i, (err, ip, gt, pb, pc, ps) in enumerate(picked):
            stem = os.path.splitext(os.path.basename(ip))[0]
            op = os.path.join(args.out, f"{nm}_{i:02d}_{stem}_fpfn.png")
            st = draw(ip, gt, pb, pc, ps, op, title=f"{nm} | {stem} | err={err}")
            st["image"] = stem
            rows.append(st)
            print("saved", op, st)
        summary[nm] = rows

    with open(os.path.join(args.out, "fpfn_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nLegend: green=GT, red=TP, orange=FP, blue dashed=missed GT")
    print("caption must state: confidence threshold %.2f, IoU threshold 0.5, NMS IoU 0.7 default" % args.conf)


if __name__ == "__main__":
    main()
