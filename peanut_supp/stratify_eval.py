#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- stratified error analysis (items D4 / D5 / D8).

One inference pass over a test split, three reports:

1. per-class AP split by lesion size      (small <32^2 / medium 32^2-96^2 / large >96^2 px at 640)
2. per-class AP split by image condition  (GT density, brightness, soil-vs-vegetation share)
3. Healthy-prediction leakage on M tiles  (D8: Healthy is annotated only in S, so every
   Healthy detection on a canopy tile is an unlabelled object)

The condition strata are image-derived proxies, not manual weed/shadow/overlap
labels: weed/soil, shadow and leaf-overlap conditions would have to be annotated
on the test tiles, and this script states that limitation wherever it reports them.

    python stratify_eval.py --weights runs/F_p2_custom_s0/weights/best.pt
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

CLS = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]
SMALL, MEDIUM = 32 ** 2, 96 ** 2
M_TEST_IMG = "/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test"
M_TEST_LAB = "/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test"


def load_gt(label_path):
    g = []
    if not os.path.exists(label_path):
        return np.zeros((0, 5))
    for line in open(label_path):
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0])
        cx, cy, w, h = map(float, p[1:5])
        g.append([c, (cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640])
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


def image_condition(img_path):
    from PIL import Image
    im = Image.open(img_path).convert("RGB").resize((160, 160))
    a = np.asarray(im, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v = float((a.max(2) / 255.0).mean())
    exg = 2 * g - r - b
    veg = float((exg > 20).mean())
    soil = float(((r > g + 10) & (g > b)).mean())
    return v, veg, soil


def ap_from(tp, conf, n_gt):
    if n_gt == 0 or len(tp) == 0:
        return None
    order = np.argsort(-np.asarray(conf))
    tp = np.asarray(tp, dtype=np.float32)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def size_tag(area):
    return "small" if area < SMALL else ("medium" if area < MEDIUM else "large")


def collect(weights, images, labels, imgsz, conf, iou, max_det, device, limit):
    from ultralytics import YOLO
    model = YOLO(weights)
    imgs = sorted(glob.glob(os.path.join(images, "*")))
    imgs = [p for p in imgs if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    if limit:
        imgs = imgs[:limit]
    if not imgs:
        raise SystemExit(f"no images under {images}")

    dets, gts, conds, healthy = [], [], [], []
    for i, ip in enumerate(imgs):
        name = os.path.splitext(os.path.basename(ip))[0]
        gt = load_gt(os.path.join(labels, name + ".txt"))
        r = model.predict(source=ip, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                          device=device, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy() if (r.boxes is not None and len(r.boxes)) else np.zeros((0, 4))
        pc = r.boxes.cls.cpu().numpy().astype(int) if len(pb) else np.zeros((0,), dtype=int)
        ps = r.boxes.conf.cpu().numpy() if len(pb) else np.zeros((0,))

        h = pc == 3
        healthy.append({"image": name, "n_healthy_pred": int(h.sum()),
                        "mean_conf": float(ps[h].mean()) if h.any() else 0.0, "n_gt": int(len(gt))})
        conds.append(image_condition(ip))

        ious = iou_matrix(pb, gt[:, 1:])
        taken = set()
        for k in range(len(pb)):
            best, bestj = 0.0, -1
            if len(gt):
                for j in np.where(gt[:, 0].astype(int) == pc[k])[0]:
                    if j in taken:
                        continue
                    if ious[k, j] > best:
                        best, bestj = ious[k, j], j
            hit = best >= 0.5
            if hit:
                taken.add(bestj)
            area = float((pb[k, 2] - pb[k, 0]) * (pb[k, 3] - pb[k, 1]))
            dets.append({"cls": int(pc[k]), "conf": float(ps[k]), "hit": bool(hit),
                         "area": area, "img": i})
        for j in range(len(gt)):
            gts.append({"cls": int(gt[j, 0]), "img": i,
                        "area": float((gt[j, 2] - gt[j, 0]) * (gt[j, 3] - gt[j, 1]))})
        if (i + 1) % 200 == 0:
            print(f"  inference {i+1}/{len(imgs)}", flush=True)
    return dets, gts, conds, healthy, len(imgs)


def buckets_from(dets, gts, key_fn, key_name):
    """key_fn(record, img_cond) -> stratum label."""
    b = defaultdict(lambda: {"tp": [], "conf": [], "n_gt": 0})
    for g in gts:
        b[(g["cls"], key_fn(g, None))]["n_gt"] += 1
    for d in dets:
        k = (d["cls"], key_fn(d, None))
        b[k]["tp"].append(1 if d["hit"] else 0)
        b[k]["conf"].append(d["conf"])
    out = {}
    for (c, tag), v in b.items():
        out.setdefault(CLS[c], {})[tag] = {
            "n_gt": v["n_gt"], "n_pred": len(v["conf"]),
            "AP50": ap_from(np.array(v["tp"]), np.array(v["conf"]), v["n_gt"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", default=M_TEST_IMG)
    ap.add_argument("--labels", default=M_TEST_LAB)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="/root/peanut_supp/results")
    args = ap.parse_args()
    sys.path.insert(0, "/root/peanut_supp")

    dets, gts, conds, healthy, n_img = collect(args.weights, args.images, args.labels,
                                               args.imgsz, args.conf, args.iou, args.max_det,
                                               args.device, args.limit)

    rep = {"weights": os.path.abspath(args.weights), "n_images": n_img,
           "thresholds": {"small_px2": SMALL, "medium_px2": MEDIUM}}

    # ---- 1. lesion size ----------------------------------------------------
    rep["size_strata"] = buckets_from(dets, gts, lambda r, _c: size_tag(r["area"]), "size")
    print("\n== AP50 by lesion size ==")
    for c, d in rep["size_strata"].items():
        line = f"{c:16s}"
        for tag in ("small", "medium", "large"):
            v = d.get(tag)
            line += f" | {tag}: " + (f"{v['AP50']:.4f} (n_gt={v['n_gt']})" if v and v["AP50"] is not None
                                     else f"n/a (n_gt={v['n_gt'] if v else 0})")
        print(line)

    # ---- 2. image condition (quartiles) ------------------------------------
    br = np.array([c[0] for c in conds])
    veg = np.array([c[1] for c in conds])
    soil = np.array([c[2] for c in conds])
    den = np.array([sum(1 for g in gts if g["img"] == i) for i in range(n_img)])
    q = {"brightness_p25": float(np.percentile(br, 25)), "brightness_p75": float(np.percentile(br, 75)),
         "veg_p25": float(np.percentile(veg, 25)), "veg_p75": float(np.percentile(veg, 75)),
         "soil_p25": float(np.percentile(soil, 25)), "soil_p75": float(np.percentile(soil, 75))}
    rep["quartiles"] = q

    def cond_key(r, _):
        c = conds[r["img"]]
        d = den[r["img"]]
        btag = "dark" if c[0] < q["brightness_p25"] else ("bright" if c[0] > q["brightness_p75"] else "normal")
        vtag = "low-veg" if c[1] < q["veg_p25"] else ("high-veg" if c[1] > q["veg_p75"] else "mid-veg")
        stag = "sparse" if d <= 3 else ("dense" if d >= 9 else "medium-density")
        return f"{stag}|{btag}|{vtag}"

    rep["condition_strata"] = buckets_from(dets, gts, cond_key, "cond")
    rep["condition_note"] = ("image-level proxies derived from the tiles themselves (GT count, HSV value, "
                             "excess-green index); weed/shadow/overlap categories would require manual "
                             "labelling of the test tiles")
    print("\n== AP50 by image-condition proxy (density | brightness | vegetation) ==")
    for c, d in rep["condition_strata"].items():
        for tag, v in sorted(d.items()):
            if v["AP50"] is not None:
                print(f"{c:16s} {tag:34s} AP50={v['AP50']:.4f} n_gt={v['n_gt']}")

    # ---- 3. Healthy leakage (D8) -------------------------------------------
    nz = [x for x in healthy if x["n_healthy_pred"] > 0]
    rep["healthy_leakage"] = {
        "definition": "class-3 detections on M-domain test tiles, where Healthy has no ground truth by construction",
        "images": n_img,
        "images_with_any_healthy_pred": len(nz),
        "images_with_any_healthy_pred_pct": round(100.0 * len(nz) / max(n_img, 1), 2),
        "total_healthy_preds": int(sum(x["n_healthy_pred"] for x in healthy)),
        "mean_conf_when_present": round(float(np.mean([x["mean_conf"] for x in nz])), 4) if nz else 0.0,
    }
    print("\n== Healthy leakage on M_test ==")
    for k, v in rep["healthy_leakage"].items():
        print(f"  {k}: {v}")

    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "stratified_mtest.json")
    with open(p, "w") as f:
        json.dump({**rep, "per_image_healthy": healthy}, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
