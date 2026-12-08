"""Whole-image (merged-tile) evaluation of M-domain canopy images.

Tile the ORIGINAL test photographs with the same grid used for training (1024 window, stride S,
terminal window aligned to the border), predict each tile at 640 px, map boxes back to source
coordinates, apply class-wise NMS across tiles, and evaluate against the ORIGINAL source boxes.
This removes the duplicate counting of overlapping tiles and the truncated-box problem of tile-level testing.

Usage:
  python eval_fullimage.py --weights best.pt --src-images /data/M_src_test/images \
      --src-labels /data/M_src_test/labels --stride 819 --classes 0 1 2 --tag P2_s0_stride819 --out results/fullimage.csv

--src-labels: YOLO txt normalised to the SOURCE image (cls cx cy w h). If you only have LabelImg XML,
run xml2yolo() below (class map must match training).
Use --stride 1024 / 922 / 819 / 717 to compare overlaps *at inference* (the model is not retrained).
Size bins are computed after scaling by 640/tile (=0.625) to stay comparable with Table 2.
"""
import argparse, csv, glob, os
import numpy as np, cv2, torch
from torchvision.ops import batched_nms
from ultralytics import YOLO
from metrics_coco import evaluate

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def starts(L, tile, stride):
    s = list(range(0, max(L - tile, 0) + 1, stride))
    if s[-1] != max(L - tile, 0):
        s.append(max(L - tile, 0))
    return s


def xml2yolo(xml_path, class_map, out_txt):
    import xml.etree.ElementTree as ET
    r = ET.parse(xml_path).getroot()
    W, H = int(r.find("size/width").text), int(r.find("size/height").text)
    lines = []
    for o in r.findall("object"):
        n = o.find("name").text
        if n not in class_map:
            continue  # e.g. Web_Blotch excluded as in the manuscript
        b = o.find("bndbox")
        x1, y1, x2, y2 = [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        lines.append(f"{class_map[n]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    open(out_txt, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--src-images", required=True)
    ap.add_argument("--src-labels", required=True)
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=819)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--merge-iou", type=float, default=0.5)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="fullimage.csv")
    a = ap.parse_args()

    model = YOLO(a.weights)
    sc = a.imgsz / a.tile
    files = sorted(f for f in glob.glob(os.path.join(a.src_images, "*")) if f.lower().endswith(IMG_EXT))
    preds, gts = {}, {}
    for f in files:
        img = cv2.imread(f)
        H, W = img.shape[:2]
        crops, offs = [], []
        for y in starts(H, a.tile, a.stride):
            for x in starts(W, a.tile, a.stride):
                crops.append(img[y:y + a.tile, x:x + a.tile]); offs.append((x, y))
        allp = []
        for i in range(0, len(crops), 8):
            for r, (ox, oy) in zip(model.predict(crops[i:i + 8], imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                                 max_det=300, verbose=False), offs[i:i + 8]):
                if len(r.boxes) == 0:
                    continue
                xy = r.boxes.xyxy.cpu().numpy().copy()
                xy[:, [0, 2]] += ox; xy[:, [1, 3]] += oy
                allp.append(np.concatenate([xy, r.boxes.conf.cpu().numpy()[:, None],
                                            r.boxes.cls.cpu().numpy()[:, None]], 1))
        if allp:
            p = np.concatenate(allp, 0)
            keep = batched_nms(torch.tensor(p[:, :4]), torch.tensor(p[:, 4]), torch.tensor(p[:, 5]).long(), a.merge_iou)
            p = p[keep.numpy()]
            p[:, :4] *= sc  # -> network scale
        else:
            p = np.zeros((0, 6))
        preds[f] = p
        lp = os.path.join(a.src_labels, os.path.splitext(os.path.basename(f))[0] + ".txt")
        g = np.loadtxt(lp, ndmin=2) if os.path.exists(lp) else np.zeros((0, 5))
        if g.size:
            cx, cy, w, h = g[:, 1] * W, g[:, 2] * H, g[:, 3] * W, g[:, 4] * H
            g = np.stack([g[:, 0], (cx - w / 2) * sc, (cy - h / 2) * sc, (cx + w / 2) * sc, (cy + h / 2) * sc], 1)
        else:
            g = np.zeros((0, 5))
        gts[f] = g
    res = evaluate(preds, gts, a.classes)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["tag", "stride", "bin", "n_gt", "AP50", "AP50-95", "per_class_AP50"])
        for k, v in res.items():
            w.writerow([a.tag, a.stride, k, sum(v["n_gt"].values()), f'{v["AP50"]:.2f}', f'{v["AP50-95"]:.2f}',
                        {c: (None if x is None else round(x, 2)) for c, x in v["per_class_AP50"].items()}])
            print(a.tag, k, "AP50 %.2f AP50-95 %.2f" % (v["AP50"], v["AP50-95"]))


if __name__ == "__main__":
    main()
