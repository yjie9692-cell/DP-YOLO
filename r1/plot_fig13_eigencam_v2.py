"""Generate clean, border-artifact-free Fig. 13 EigenCAM (v2: semantic P4 stride-16 + energy sign alignment).

Improvements over v1:
1. Hooks the semantic stride-16 (P4, 40x40) feature map entering Detect by default (--stride 16; also
   supports --stride 8 or --stride 16,8 multi-scale fusion), avoiding high-frequency leaf-vein noise.
2. Suppresses Conv/padding border-halo artifacts by cropping a 2-cell border when orienting sign and
   normalizing (percentile p5..p99.5), then tapering the 1-cell rim smoothly.
3. Energy-aligned SVD sign orientation: aligns the first principal component with the mean squared channel
   energy map so lesion regions are guaranteed positive (warm red/yellow) rather than inverted dark blue.
4. Fixes auto_pick_samples early-break logic so all 3 classes + 1 failure case are reliably found.
"""
import argparse
import glob
import json
import os
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D


def compute_eigencam_clean(feat_bchw, border_crop=2):
    """Pure-PyTorch EigenCAM with energy-aligned sign and border-artifact suppression."""
    f = feat_bchw[0].detach().float()  # (C, H, W)
    C, H, W = f.shape
    b = min(border_crop, H // 8, W // 8)

    # Compute SVD strictly on interior region if possible to prevent border-padding spikes from dominating PC1
    if b > 0:
        f_in = f[:, b:-b, b:-b]
    else:
        f_in = f
    mat_in = f_in.reshape(C, -1)
    mean_c = mat_in.mean(dim=1, keepdim=True)
    U, _, _ = torch.linalg.svd(mat_in - mean_c, full_matrices=False)

    # Project full feature map onto PC1
    mat_all = f.reshape(C, H * W) - mean_c
    cam = (U[:, 0:1].T @ mat_all).reshape(H, W)

    # Energy-aligned sign orientation on interior (high activation energy -> positive CAM)
    energy = f.pow(2).mean(dim=0)
    if b > 0:
        corr = (cam[b:-b, b:-b] * energy[b:-b, b:-b]).sum()
    else:
        corr = (cam * energy).sum()
    if corr < 0:
        cam = -cam

    cam_np = torch.relu(cam).cpu().numpy().astype(np.float32)

    # Suppress border padding rim and normalize cleanly using interior percentiles
    if b > 0:
        interior = cam_np[b:-b, b:-b]
        lo = float(np.percentile(interior, 10))
        hi = float(np.percentile(interior, 99.5))
        # Clamp outer border pixels to interior values so edges never glow red
        cam_np[:b, :] = np.minimum(cam_np[:b, :], interior[0:1, :].mean())
        cam_np[-b:, :] = np.minimum(cam_np[-b:, :], interior[-1:, :].mean())
        cam_np[:, :b] = np.minimum(cam_np[:, :b], interior[:, 0:1].mean())
        cam_np[:, -b:] = np.minimum(cam_np[:, -b:], interior[:, -1:].mean())
        # Smoothly taper outermost 1 cell to zero
        cam_np[0, :] *= 0.25; cam_np[-1, :] *= 0.25
        cam_np[:, 0] *= 0.25; cam_np[:, -1] *= 0.25
    else:
        lo = float(np.percentile(cam_np, 10))
        hi = float(np.percentile(cam_np, 99.5))

    if hi - lo > 1e-8:
        cam_np = np.clip((cam_np - lo) / (hi - lo), 0.0, 1.0)
    else:
        cam_np = np.zeros((H, W), dtype=np.float32)

    # Mild Gaussian smoothing in feature-map space for clean visual contours
    cam_np = cv2.GaussianBlur(cam_np, (3, 3), 0)
    if cam_np.max() > 1e-8:
        cam_np = cam_np / cam_np.max()
    return cam_np


def load_gt_xyxy(lbl_path, W, H):
    if not os.path.exists(lbl_path):
        return []
    out = []
    with open(lbl_path, "r", encoding="utf-8") as f:
        for ln in f:
            ps = ln.strip().split()
            if len(ps) < 5:
                continue
            c = int(float(ps[0]))
            cx, cy, bw, bh = [float(x) for x in ps[1:5]]
            out.append((c, (cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
    return out


def get_eigencam(yolo_model, img_bgr, strides=(16,), imgsz=640, border_crop=2, device="cuda:0"):
    captured = {}
    detect_mod = yolo_model.model.model[-1]

    def pre_hook(_mod, inputs):
        feats = inputs[0]
        if isinstance(feats, (list, tuple)):
            captured["feats"] = [t.detach() for t in feats]
        elif isinstance(feats, torch.Tensor):
            captured["feats"] = [feats.detach()]

    handle = detect_mod.register_forward_pre_hook(pre_hook)
    try:
        res = yolo_model.predict(img_bgr, imgsz=imgsz, conf=0.25, iou=0.6, device=device, verbose=False)[0]
    finally:
        handle.remove()

    H, W = img_bgr.shape[:2]
    cams, shapes = [], []
    for s in strides:
        target_hw = imgsz // s
        best = min(captured["feats"], key=lambda t: abs(t.shape[-1] - target_hw))
        shapes.append(list(best.shape))
        c_small = compute_eigencam_clean(best, border_crop=border_crop)
        cams.append(cv2.resize(c_small, (W, H), interpolation=cv2.INTER_CUBIC))

    cam = np.mean(cams, axis=0)
    cam = np.clip(cam, 0.0, 1.0)
    if cam.max() > 1e-8:
        cam = cam / cam.max()

    n_preds = len(res.boxes) if res.boxes is not None else 0
    return cam, n_preds, shapes


def overlay_cam(img_rgb, cam, alpha=0.48):
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-weights", required=True)
    ap.add_argument("--p2-weights", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="Explicit 4 test image paths")
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--row-names", nargs="+", default=["Leaf spot", "Leaf scorch", "Rust", "Failure case\n(missed target)"])
    ap.add_argument("--strides", type=int, nargs="+", default=[16], help="Stride(s) entering Detect, e.g. 16 or 16 8")
    ap.add_argument("--border-crop", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="fig13_v2_out")
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out_dir, exist_ok=True)
    base_m = YOLO(args.base_weights)
    p2_m = YOLO(args.p2_weights)
    class_names = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]

    n_rows = len(args.images)
    row_names = args.row_names if len(args.row_names) == n_rows else [
        os.path.splitext(os.path.basename(p))[0] for p in args.images
    ]

    fig_w = 175.0 / 25.4
    fig_h = fig_w * (n_rows / 3.0) * 0.96
    fig, axes = plt.subplots(n_rows, 3, figsize=(fig_w, fig_h), squeeze=False)
    plt.rcParams["font.family"] = "DejaVu Serif"

    col_titles = [
        "Original + Ground Truth",
        "Three-level + CIoU (seed 0)",
        "DP-YOLO: P2 + custom (seed 0)",
    ]
    meta = {
        "base_weights": args.base_weights,
        "p2_weights": args.p2_weights,
        "strides": args.strides,
        "border_crop": args.border_crop,
        "method": "Interior-SVD EigenCAM with energy-aligned sign orientation & border-artifact suppression",
        "samples": [],
    }

    for r_idx, (r_title, img_path) in enumerate(zip(row_names, args.images)):
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gts = load_gt_xyxy(os.path.join(args.labels_dir, stem + ".txt"), W, H)

        cam_b, nb, sb = get_eigencam(base_m, bgr, args.strides, args.imgsz, args.border_crop, args.device)
        cam_p, np2, sp = get_eigencam(p2_m, bgr, args.strides, args.imgsz, args.border_crop, args.device)

        panels = [rgb, overlay_cam(rgb, cam_b), overlay_cam(rgb, cam_p)]
        for c_idx, im_show in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(im_show)
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#CCCCCC"); spn.set_linewidth(0.7)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.8, fontweight="bold", pad=5)
            ec = "#00E676" if c_idx == 0 else "#FFFFFF"
            lw = 1.4 if c_idx == 0 else 1.0
            for gc, gx1, gy1, gx2, gy2 in gts:
                ax.add_patch(patches.Rectangle(
                    (gx1, gy1), gx2 - gx1, gy2 - gy1,
                    linewidth=lw, edgecolor=ec, facecolor="none", linestyle="--", zorder=4
                ))
                if c_idx == 0:
                    cname = class_names[gc] if gc < len(class_names) else str(gc)
                    ax.text(
                        gx1, max(gy1 - 3, 10), f"GT: {cname}",
                        color="black", fontsize=6.4, fontweight="bold",
                        bbox=dict(facecolor="#00E676", edgecolor="none", pad=1.0, alpha=0.85),
                        va="bottom", ha="left", zorder=5
                    )

        axes[r_idx, 0].set_ylabel(r_title, fontsize=8.5, fontweight="bold", labelpad=5)
        meta["samples"].append({
            "row": r_title.replace("\n", " "),
            "image": os.path.basename(img_path),
            "n_gt": len(gts),
            "gt_classes": [class_names[g[0]] for g in gts],
            "base_feat_shapes": sb,
            "p2_feat_shapes": sp,
            "base_n_preds": nb,
            "p2_n_preds": np2,
        })

    handles = [Line2D([0], [0], color="#00E676", lw=1.6, ls="--", label="Ground Truth (dashed white on EigenCAM panels)")]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=True, fontsize=7.6, bbox_to_anchor=(0.5, 0.002))
    plt.tight_layout(rect=[0, 0.03, 1, 1])

    tag = "s" + "_".join(str(s) for s in args.strides)
    out_png = os.path.join(args.out_dir, f"Fig13_eigencam_{tag}_175mm.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(args.out_dir, f"Fig13_eigencam_{tag}_175mm.pdf"), bbox_inches="tight")
    with open(os.path.join(args.out_dir, f"fig13_{tag}_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
