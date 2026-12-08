"""Size-stratified AP on tile/single-image test sets (S_test, M_test tiles, Mixed).

Usage (run once per test set and per checkpoint):
  python eval_size_strat.py --weights runs/detect/F_p2_s0/weights/best.pt \
      --images /data/S_test/images --labels /data/S_test/labels \
      --classes 0 1 2 --tag P2_s0_S_test --out results/size_strat.csv

--classes: class ids to average over (disease classes only, e.g. 0 1 2; add 3 for Healthy).
Labels are YOLO txt (cls cx cy w h, normalised). Boxes are rescaled to 640x640 network scale
so that the small/medium/large thresholds (32^2 / 96^2 px) match Table 2 of the manuscript.
"""
import argparse, csv, glob, os
import numpy as np
from ultralytics import YOLO
from metrics_coco import evaluate

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def read_labels(path, S=640):
    if not os.path.exists(path):
        return np.zeros((0, 5))
    a = np.loadtxt(path, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 5))
    c, cx, cy, w, h = a[:, 0], a[:, 1] * S, a[:, 2] * S, a[:, 3] * S, a[:, 4] * S
    return np.stack([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="size_strat.csv")
    a = ap.parse_args()

    model = YOLO(a.weights)
    files = sorted(f for f in glob.glob(os.path.join(a.images, "*")) if f.lower().endswith(IMG_EXT))
    preds, gts = {}, {}
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        for f, r in zip(chunk, model.predict(chunk, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                             max_det=300, verbose=False)):
            h, w = r.orig_shape
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy() * np.array([640 / w, 640 / h, 640 / w, 640 / h])
            preds[f] = np.concatenate([xyxy, b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], 1) \
                if len(xyxy) else np.zeros((0, 6))
            lp = os.path.join(a.labels, os.path.splitext(os.path.basename(f))[0] + ".txt")
            gts[f] = read_labels(lp)
    res = evaluate(preds, gts, a.classes)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["tag", "bin", "n_gt(sum over classes)", "AP50", "AP50-95", "per_class_AP50"])
        for k, v in res.items():
            w.writerow([a.tag, k, sum(v["n_gt"].values()), f'{v["AP50"]:.2f}', f'{v["AP50-95"]:.2f}',
                        {c: (None if x is None else round(x, 2)) for c, x in v["per_class_AP50"].items()}])
            print(a.tag, k, "n_gt", v["n_gt"], "AP50 %.2f AP50-95 %.2f" % (v["AP50"], v["AP50-95"]))


if __name__ == "__main__":
    main()
