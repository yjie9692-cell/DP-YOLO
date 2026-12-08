"""Generate publication-ready Fig. 13 EigenCAM qualitative comparison (including an automatic failure case).

Addresses R1-8 and C10:
- Uses verified server checkpoints (F_base_ciou_s0 vs F_p2_custom_s0), closing the Fig. 13 provenance gap.
- Pure PyTorch + OpenCV EigenCAM via SVD on the stride-8 (80x80) feature map entering Detect
  (no pytorch-grad-cam dependency; identical stride-8 scale for both 3-level and 4-level architectures).
- Automatically includes 3 representative disease tiles (Leaf spot, Leaf scorch, Rust) PLUS 1 genuine
  failure case (a tile with at least one missed GT box where max IoU < 0.3), with green dashed GT boxes
  overlaid on the Original column so reviewers can immediately verify spatial alignment and missed targets.

Usage on server:
  python plot_fig13_eigencam.py \
    --base-weights /root/peanut_supp/runs/F_base_ciou_s0/weights/best.pt \
    --p2-weights   /root/peanut_supp/runs/F_p2_custom_s0/weights/best.pt \
    --images-dir   /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test \
    --labels-dir   /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test \
    --out-dir      /root/peanut_supp/r1/fig13_out
"""
import argparse
import glob
import json
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D


def compute_eigencam_map(feat_bchw):
    """Pure-PyTorch EigenCAM: first principal component of (C, H*W) activations via SVD.

    Args:
        feat_bchw: torch.Tensor of shape (1, C, H, W)
    Returns:
        cam: np.ndarray of shape (H, W) normalized to [0, 1]
    """
    f = feat_bchw[0].detach().float()  # (C, H, W)
    C, H, W = f.shape
    mat = f.reshape(C, H * W)
    mat_centered = mat - mat.mean(dim=1, keepdim=True)
    # Standard EigenCAM (Muhammad & Yeasin, IJCNN 2020): project activations onto first singular vector u1
    U, _, _ = torch.linalg.svd(mat_centered, full_matrices=False)
    cam = (U[:, 0:1].T @ mat).reshape(H, W)
    # Orient sign so positive peak corresponds to strongest activation energy
    if cam.abs().max() > 0:
        if (-cam).max() > cam.max():
            cam = -cam
    cam = torch.relu(cam).cpu().numpy()
    mn, mx = float(cam.min()), float(cam.max())
    if mx - mn > 1e-8:
        cam = (cam - mn) / (mx - mn)
    else:
        cam = np.zeros((H, W), dtype=np.float32)
    return cam.astype(np.float32)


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


def box_iou_one(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def get_stride8_eigencam(yolo_model, img_bgr, imgsz=640, device="cuda:0"):
    """Run one forward pass capturing the stride-8 (imgsz//8) feature map entering Detect."""
    target_hw = imgsz // 8
    captured = {}

    detect_mod = yolo_model.model.model[-1]

    def pre_hook(_mod, inputs):
        feats = inputs[0]
        if isinstance(feats, (list, tuple)):
            # Pick the tensor whose spatial resolution is closest to imgsz // 8 (e.g. 80x80)
            best = min(feats, key=lambda t: abs(t.shape[-1] - target_hw))
            captured["feat"] = best.detach()
        elif isinstance(feats, torch.Tensor):
            captured["feat"] = feats.detach()

    handle = detect_mod.register_forward_pre_hook(pre_hook)
    try:
        res = yolo_model.predict(img_bgr, imgsz=imgsz, conf=0.25, iou=0.6, device=device, verbose=False)[0]
    finally:
        handle.remove()

    feat = captured["feat"]
    cam_small = compute_eigencam_map(feat)
    H, W = img_bgr.shape[:2]
    cam = cv2.resize(cam_small, (W, H), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0.0, 1.0)
    preds = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, cf, cl in zip(xyxy, confs, clss):
            preds.append((int(cl), float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(cf)))
    return cam, preds, tuple(feat.shape)


def overlay_cam(img_rgb, cam, alpha=0.45):
    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def auto_pick_samples(base_m, p2_m, images_dir, labels_dir, imgsz=640, device="cuda:0"):
    """Pick 1 detected example per class (0,1,2) plus 1 real failure case (missed GT lesion)."""
    img_files = sorted(
        f for f in glob.glob(os.path.join(images_dir, "*"))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    picked = {}       # cls -> (path, gt_list)
    failure = None    # (path, gt_list, miss_desc)

    for img_path in img_files:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(labels_dir, stem + ".txt")
        if not os.path.exists(lbl_path) or os.path.getsize(lbl_path) == 0:
            continue
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        gts = load_gt_xyxy(lbl_path, W, H)
        if not gts:
            continue

        # Fast check if we still need any class or failure case
        cls_in_img = {g[0] for g in gts}
        need_cls = [c for c in (0, 1, 2) if c not in picked and c in cls_in_img]
        if not need_cls and failure is not None:
            break

        r_base = base_m.predict(bgr, imgsz=imgsz, conf=0.25, iou=0.6, device=device, verbose=False)[0]
        r_p2 = p2_m.predict(bgr, imgsz=imgsz, conf=0.25, iou=0.6, device=device, verbose=False)[0]

        def to_boxes(res):
            if res.boxes is None or len(res.boxes) == 0:
                return []
            return [(int(c), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                    for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy())]

        pb = to_boxes(r_base)
        pp = to_boxes(r_p2)

        def count_missed(preds):
            missed = 0
            for gc, gx1, gy1, gx2, gy2 in gts:
                best_iou = max((box_iou_one((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                                for pc, px1, py1, px2, py2 in preds if pc == gc), default=0.0)
                if best_iou < 0.30:
                    missed += 1
            return missed

        mb, mp = count_missed(pb), count_missed(pp)

        # Pick clean representative detected examples (1-4 boxes, both models detect all)
        for c in need_cls:
            if mb == 0 and mp == 0 and 1 <= len(gts) <= 4:
                # Prefer examples where target class is present clearly
                picked[c] = (img_path, gts)

        # Pick a compelling failure case: both models miss at least 1 real GT box (and total boxes <= 5 so readable)
        if failure is None and mb >= 1 and mp >= 1 and 1 <= len(gts) <= 5:
            # Prefer non-tiny-sliver box (at least 16x16 px) so reviewers can visually see the missed lesion
            visible_miss = False
            for gc, gx1, gy1, gx2, gy2 in gts:
                if (gx2 - gx1) >= 16 and (gy2 - gy1) >= 16:
                    best_b = max((box_iou_one((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                                  for pc, px1, py1, px2, py2 in pb if pc == gc), default=0.0)
                    best_p = max((box_iou_one((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                                  for pc, px1, py1, px2, py2 in pp if pc == gc), default=0.0)
                    if best_b < 0.30 and best_p < 0.30:
                        visible_miss = True
                        break
            if visible_miss:
                failure = (img_path, gts, f"missed: base={mb}/{len(gts)}, DP-YOLO={mp}/{len(gts)}")

    return picked, failure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-weights", required=True)
    ap.add_argument("--p2-weights", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--images", nargs="*", default=None,
                    help="Optional explicit 3 or 4 image paths; if omitted, auto-selects 3 classes + 1 failure case.")
    ap.add_argument("--row-names", nargs="*", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="fig13_out")
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out_dir, exist_ok=True)

    base_m = YOLO(args.base_weights)
    p2_m = YOLO(args.p2_weights)

    class_names = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]
    rows = []  # list of (row_title, img_path)

    if args.images:
        rnames = args.row_names if args.row_names and len(args.row_names) == len(args.images) else [
            os.path.splitext(os.path.basename(p))[0] for p in args.images
        ]
        rows = list(zip(rnames, args.images))
    else:
        picked, failure = auto_pick_samples(base_m, p2_m, args.images_dir, args.labels_dir, args.imgsz, args.device)
        for cid, cname in [(0, "Leaf spot"), (1, "Leaf scorch"), (2, "Rust")]:
            if cid in picked:
                rows.append((cname, picked[cid][0]))
        if failure is not None:
            rows.append(("Failure case\n(missed target)", failure[0]))

    assert rows, "No valid images selected for Fig. 13."

    # 175 mm double-column width @ 300 dpi
    n_rows = len(rows)
    fig_w = 175.0 / 25.4
    fig_h = fig_w * (n_rows / 3.0) * 0.96
    fig, axes = plt.subplots(n_rows, 3, figsize=(fig_w, fig_h), squeeze=False)

    plt.rcParams["font.family"] = "DejaVu Serif"
    meta = {
        "base_weights": args.base_weights,
        "p2_weights": args.p2_weights,
        "hook": "Detect pre-hook, stride-8 (80x80) feature map",
        "method": "Pure-PyTorch SVD EigenCAM (first principal component, ReLU, min-max normalized)",
        "samples": [],
    }

    col_titles = [
        "Original + Ground Truth",
        "Three-level + CIoU (seed 0)",
        "DP-YOLO: P2 + custom (seed 0)",
    ]

    for r_idx, (r_title, img_path) in enumerate(rows):
        bgr = cv2.imread(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gts = load_gt_xyxy(os.path.join(args.labels_dir, stem + ".txt"), W, H)

        cam_base, preds_base, shp_base = get_stride8_eigencam(base_m, bgr, args.imgsz, args.device)
        cam_p2, preds_p2, shp_p2 = get_stride8_eigencam(p2_m, bgr, args.imgsz, args.device)

        ov_base = overlay_cam(rgb, cam_base, alpha=0.45)
        ov_p2 = overlay_cam(rgb, cam_p2, alpha=0.45)

        panels = [rgb, ov_base, ov_p2]
        for c_idx, img_show in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_show)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.7)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.8, fontweight="bold", pad=5)
            # Draw green dashed GT boxes on Original panel (and subtle white dashed GT on CAM panels for localization check)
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
            "base_feat_shape": list(shp_base),
            "p2_feat_shape": list(shp_p2),
            "base_n_preds": len(preds_base),
            "p2_n_preds": len(preds_p2),
        })

    handles = [
        Line2D([0], [0], color="#00E676", lw=1.6, ls="--", label="Ground Truth (Original)"),
        Line2D([0], [0], color="#FFFFFF", lw=1.2, ls="--", marker="s", markerfacecolor="#222222",
               markersize=0, label="Ground Truth overlay (EigenCAM panels)"),
    ]
    fig.legend(handles=handles[:1], loc="lower center", ncol=1, frameon=True, fontsize=7.8,
               bbox_to_anchor=(0.5, 0.002))
    plt.tight_layout(rect=[0, 0.03, 1, 1])

    out_png = os.path.join(args.out_dir, "Fig13_eigencam_175mm.png")
    out_pdf = os.path.join(args.out_dir, "Fig13_eigencam_175mm.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    meta_path = os.path.join(args.out_dir, "fig13_provenance.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Saved:", out_png)
    print("Saved:", meta_path)


if __name__ == "__main__":
    main()
