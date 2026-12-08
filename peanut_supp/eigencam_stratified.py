#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- stratified EigenCAM with success and failure cases
(items C10 / D6).

The manuscript figure shows a handful of hand-picked EigenCAM maps. This script

  * states the sampling rule in code (stratified by an image-derived condition
    proxy, then split into cases with and without missed lesions),
  * includes failure cases rather than only successes,
  * writes the per-image scores so the caption can report them.

EigenCAM here = first principal component of a chosen layer's activations,
projected back onto the pixel grid, ReLU + min-max normalised. It is a
qualitative aid only and is not used as evidence of test-set performance.

    python eigencam_stratified.py --weights runs/F_p2_custom_s0/weights/best.pt --n 4
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLS = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]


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
        g.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(g).reshape(-1, 5)


def condition(img_path):
    im = Image.open(img_path).convert("RGB").resize((160, 160))
    a = np.asarray(im, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float((a.max(2) / 255.0).mean()), float(((2 * g - r - b) > 20).mean())


def colormap(cam):
    """simple jet colormap without matplotlib"""
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


class EigenCAM:
    def __init__(self, model, layer_idx):
        self.model = model
        self.acts = None
        self.h = model.model[layer_idx].register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self.acts = out[0] if isinstance(out, (list, tuple)) else out

    def __call__(self, x):
        self.acts = None
        with torch.no_grad():
            self.model_forward(x)
        a = self.acts[0]                     # (C, h, w)
        c, h, w = a.shape
        x2 = a.reshape(c, h * w)
        x2 = x2 - x2.mean(1, keepdim=True)
        try:
            _, _, v = torch.pca_lowrank(x2, q=1)
            proj = x2.T @ v[:, 0]
        except Exception:
            proj = x2.mean(0)
        cam = proj.reshape(h, w).clamp(min=0)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()

    def model_forward(self, x):
        self.model(x)

    def close(self):
        self.h.remove()


def overlay(img_path, cam, out_path, alpha=0.45):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    c = torch.from_numpy(cam)[None, None]
    c = F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = colormap(c)
    base = np.asarray(im, dtype=np.float32)
    out = (base * (1 - alpha) + heat.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    Image.fromarray(out).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test")
    ap.add_argument("--labels", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test")
    ap.add_argument("--layer", type=int, default=9, help="module index whose activations are decomposed")
    ap.add_argument("--n", type=int, default=4, help="images per condition")
    ap.add_argument("--pool", type=int, default=200, help="how many test tiles to screen")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="/root/peanut_supp/figures/eigencam")
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)
    net = model.model.to(args.device).eval()

    imgs = sorted(glob.glob(os.path.join(args.images, "*.jpg")))[:args.pool]
    rows = []
    for ip in imgs:
        stem = os.path.splitext(os.path.basename(ip))[0]
        gt = load_gt(os.path.join(args.labels, stem + ".txt"))
        r = model.predict(source=ip, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        n_pred = 0 if r.boxes is None else len(r.boxes)
        br, veg = condition(ip)
        rows.append({"image": stem, "path": ip, "n_gt": len(gt), "n_pred": n_pred,
                     "brightness": br, "veg": veg,
                     "missed": max(0, len(gt) - min(n_pred, len(gt)))})

    br = np.array([r["brightness"] for r in rows])
    veg = np.array([r["veg"] for r in rows])
    q = (np.percentile(br, 33), np.percentile(br, 67), np.percentile(veg, 33), np.percentile(veg, 67))

    def ctag(r):
        b = "dark" if r["brightness"] <= q[0] else ("bright" if r["brightness"] >= q[1] else "normal")
        v = "soil-heavy" if r["veg"] <= q[2] else ("weed-heavy" if r["veg"] >= q[3] else "mixed")
        return f"{v}|{b}"

    groups = {}
    for r in rows:
        groups.setdefault(ctag(r), []).append(r)

    cam = EigenCAM(net, args.layer)
    manifest = []
    for tag, items in sorted(groups.items()):
        ok = sorted([x for x in items if x["missed"] == 0 and x["n_gt"] > 0],
                    key=lambda x: -x["n_gt"])[:args.n]
        bad = sorted([x for x in items if x["missed"] > 0], key=lambda x: -x["missed"])[:args.n]
        for kind, sel in (("success", ok), ("failure", bad)):
            for i, x in enumerate(sel):
                x_in = None
                im = Image.open(x["path"]).convert("RGB").resize((args.imgsz, args.imgsz))
                x_in = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].float().to(args.device) / 255.0
                m = cam(x_in)
                op = os.path.join(args.out, f"{tag.replace('|', '_')}_{kind}_{i:02d}_{x['image']}.png")
                overlay(x["path"], m, op)
                manifest.append({**x, "condition": tag, "case": kind, "output": op})
                print("saved", op)
    cam.close()

    with open(os.path.join(args.out, "eigencam_manifest.json"), "w") as f:
        json.dump({"weights": os.path.abspath(args.weights), "layer": args.layer,
                   "sampling_rule": f"test tiles stratified by vegetation share x brightness terciles; "
                                    f"up to {args.n} cases with no missed GT and {args.n} with missed GT per stratum",
                   "quartiles": [float(v) for v in q], "items": manifest}, f, indent=2)
    print("\nsampling rule is recorded in eigencam_manifest.json; state it in the figure caption")


if __name__ == "__main__":
    main()
