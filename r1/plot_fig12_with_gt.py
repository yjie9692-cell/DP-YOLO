"""Generate publication-ready Fig. 12 qualitative comparison with Ground Truth boxes overlaid (addresses C9).

Usage example on the server:
  python plot_fig12_with_gt.py \
    --images /data/M_test/images/img_spot.jpg /data/M_test/images/img_scorch.jpg /data/M_test/images/img_rust.jpg \
    --labels-dir /data/M_test/labels \
    --row-names "Leaf spot" "Leaf scorch" "Rust" \
    --models "Three-level+CIoU=runs/F_base_ciou_s0/weights/best.pt" \
             "P2+CIoU=runs/F_p2_ciou_s0/weights/best.pt" \
             "Three-level+Custom=runs/F_base_custom_s0/weights/best.pt" \
             "DP-YOLO=runs/F_p2_custom_s0/weights/best.pt" \
    --conf 0.25 --iou 0.6 --out Fig12_with_GT.png

Notes:
- Green dashed boxes = Ground Truth (from YOLO .txt labels).
- Solid colored boxes = Model predictions (Class + Confidence).
- Pass --gt-col to also include a dedicated Ground-Truth-only column on the far left.
- Verify --class-names matches the class order in data_Mixed.yaml!
"""
import argparse
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from ultralytics import YOLO

PRED_COLORS = {
    0: "#00BFFF",  # Leaf spot (cyan-blue)
    1: "#FF8C00",  # Leaf scorch (orange)
    2: "#FF3B30",  # Rust (red)
    3: "#A855F7",  # Healthy (purple)
}
GT_COLOR = "#00E676"  # bright green dashed for Ground Truth


def load_yolo_gt(label_path, W, H):
    """Return list of (cls_id, x1, y1, x2, y2) in image pixels."""
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:5]]
            x1 = (cx - bw / 2.0) * W
            y1 = (cy - bh / 2.0) * H
            x2 = (cx + bw / 2.0) * W
            y2 = (cy + bh / 2.0) * H
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def draw_panel(ax, img_rgb, gt_boxes, pred_boxes, class_names, draw_gt=True, draw_pred=True):
    ax.imshow(img_rgb)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CCCCCC")
        sp.set_linewidth(0.8)

    if draw_gt:
        for cls_id, x1, y1, x2, y2 in gt_boxes:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.8, edgecolor=GT_COLOR, facecolor="none", linestyle="--", zorder=4
            )
            ax.add_patch(rect)
            if not draw_pred:
                cname = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                ax.text(
                    x1, max(y1 - 4, 8), f"GT: {cname}",
                    color="black", fontsize=7.5, fontweight="bold",
                    bbox=dict(facecolor=GT_COLOR, edgecolor="none", pad=1.2, alpha=0.85),
                    va="bottom", ha="left", zorder=5
                )

    if draw_pred:
        for cls_id, x1, y1, x2, y2, conf in pred_boxes:
            color = PRED_COLORS.get(cls_id, "#FFFF00")
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor=color, facecolor="none", linestyle="-", zorder=5
            )
            ax.add_patch(rect)
            cname = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            ax.text(
                x1, max(y1 - 3, 8), f"{cname} {conf:.2f}",
                color="white", fontsize=7.2, fontweight="bold",
                bbox=dict(facecolor=color, edgecolor="none", pad=1.2, alpha=0.88),
                va="bottom", ha="left", zorder=6
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="Paths to selected test/val images (one per row)")
    ap.add_argument("--labels-dir", required=True, help="Directory containing matching YOLO .txt labels")
    ap.add_argument("--row-names", nargs="+", default=None, help="Row labels (default: image stems)")
    ap.add_argument("--models", nargs="+", required=True, help="Pairs of 'DisplayName=path/to/best.pt'")
    ap.add_argument("--class-names", nargs="+", default=["Leaf spot", "Leaf scorch", "Rust", "Healthy"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--gt-col", action="store_true", help="Add a dedicated Ground Truth column on the left")
    ap.add_argument("--out", default="Fig12_with_GT.png")
    args = ap.parse_args()

    model_specs = []
    for item in args.models:
        if "=" not in item:
            raise ValueError(f"Expected 'Name=weights.pt', got: {item}")
        name, path = item.split("=", 1)
        model_specs.append((name.strip(), YOLO(path.strip())))

    n_rows = len(args.images)
    row_names = args.row_names if args.row_names and len(args.row_names) == n_rows else [
        os.path.splitext(os.path.basename(p))[0] for p in args.images
    ]
    n_cols = len(model_specs) + (1 if args.gt_col else 0)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.1 * n_rows), squeeze=False)

    for r_idx, img_path in enumerate(args.images):
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt_boxes = load_yolo_gt(os.path.join(args.labels_dir, stem + ".txt"), W, H)

        col_offset = 0
        if args.gt_col:
            ax = axes[r_idx, 0]
            draw_panel(ax, rgb, gt_boxes, [], args.class_names, draw_gt=True, draw_pred=False)
            if r_idx == 0:
                ax.set_title("Ground Truth", fontsize=10, fontweight="bold", pad=6)
            col_offset = 1

        for m_idx, (m_name, model) in enumerate(model_specs):
            res = model.predict(img_path, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)[0]
            preds = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, cf, cl in zip(xyxy, confs, clss):
                    preds.append((int(cl), float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(cf)))

            ax = axes[r_idx, m_idx + col_offset]
            draw_panel(ax, rgb, gt_boxes, preds, args.class_names, draw_gt=True, draw_pred=True)
            if r_idx == 0:
                ax.set_title(m_name, fontsize=10, fontweight="bold", pad=6)

        axes[r_idx, 0].set_ylabel(row_names[r_idx], fontsize=10, fontweight="bold", labelpad=6)

    legend_handles = [
        Line2D([0], [0], color=GT_COLOR, lw=2.0, ls="--", label="Ground Truth"),
        Line2D([0], [0], color=PRED_COLORS[0], lw=2.0, ls="-", label=args.class_names[0]),
        Line2D([0], [0], color=PRED_COLORS[1], lw=2.0, ls="-", label=args.class_names[1]),
        Line2D([0], [0], color=PRED_COLORS[2], lw=2.0, ls="-", label=args.class_names[2]),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
               frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
