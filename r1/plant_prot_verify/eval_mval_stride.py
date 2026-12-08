"""Validation-set (M_val, 66 original canopy source photos) whole-image stride comparison (819 vs. 922 px).

Auto-discovers the 66 M_val source image stems from M_domain/labels/val, locates the original
un-tiled canopy photographs and LabelImg XML annotations on the server, builds src_val/{images,labels}
with verified class counts (strictly disjoint from src_test), and runs exact whole-image merged
evaluation (conf=0.001, tile NMS=0.6, cross-tile NMS=0.5) across all seed-0 models at strides 819 & 922.
"""
import argparse
import csv
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# Case-insensitive normalized XML tag -> YOLO class id (matches training & src_test)
# XML uses: Leaf_Spot / Scorch_Spot / Rust_Disease / Web_Blotch.
# Training data_Mixed.yaml names: 0=Leaf spot, 1=Leaf scorch, 2=Rust, 3=Healthy.
# norm_tag() strips spaces/underscores/hyphens and lowercases, so:
#   Leaf_Spot -> leafspot (0); Scorch_Spot -> scorchspot (1); Rust_Disease -> rustdisease (2).
CLASS_MAP_NORM = {
    "leafspot": 0,
    "scorchspot": 1,
    "leafscorch": 1,
    "rustdisease": 2,
    "rust": 2,
}


def norm_tag(name):
    return re.sub(r"[\s_\-]+", "", name.strip().lower())


def recover_split_stems(tile_lbl_dir):
    files = sorted(glob.glob(os.path.join(tile_lbl_dir, "*.txt")))
    stems = set()
    for f in files:
        bn = os.path.basename(f)
        m = re.match(r"^(.+)_\d+_\d+\.txt$", bn)
        stems.add(m.group(1) if m else os.path.splitext(bn)[0])
    return sorted(stems)


def find_source_files_by_stems(stems, search_roots):
    stem_set = set(stems)
    img_map = {}
    xml_map = {}
    txt_map = {}
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune tiled datasets and training runs immediately for fast search
            dirnames[:] = [
                d for d in dirnames
                if d.lower() not in ("peanut_yolo_ready", "runs", "weights", "__pycache__", ".git", "curves", "src_val", ".ipynb_checkpoints")
            ]
            for fn in filenames:
                st, ext = os.path.splitext(fn)
                ext_l = ext.lower()
                # LabelImg annotations use a double extension: "M_002_....jpg.xml".
                # Normalize the stem by stripping a trailing image extension so it
                # matches the source-photo stem "M_002_....".
                key = st
                if ext_l == ".xml" and key.lower().endswith(IMG_EXT):
                    key = os.path.splitext(key)[0]
                if key not in stem_set:
                    continue
                full = os.path.join(dirpath, fn)
                if ext_l in IMG_EXT and key not in img_map:
                    # Prefer un-tiled source photos (>1024 px)
                    im = cv2.imread(full)
                    if im is not None and max(im.shape[:2]) >= 2000:
                        img_map[key] = full
                elif ext_l == ".xml" and key not in xml_map:
                    xml_map[key] = full
                elif ext_l == ".txt" and key not in txt_map:
                    # Only accept source-level txt if outside tiled Peanut_YOLO_Ready
                    if "peanut_yolo_ready" not in full.lower():
                        txt_map[key] = full
        if len(img_map) == len(stem_set) and (len(xml_map) == len(stem_set) or len(txt_map) == len(stem_set)):
            break
    return img_map, xml_map, txt_map


def convert_xml_to_yolo(xml_path, out_txt, img_wh=None):
    root = ET.parse(xml_path).getroot()
    sz = root.find("size")
    W = int(float(sz.find("width").text)) if (sz is not None and sz.find("width") is not None) else 0
    H = int(float(sz.find("height").text)) if (sz is not None and sz.find("height") is not None) else 0
    if (W <= 0 or H <= 0) and img_wh is not None:
        W, H = img_wh
    lines = []
    counts = Counter()
    skipped = Counter()
    for obj in root.findall("object"):
        raw_name = obj.find("name").text
        key = norm_tag(raw_name)
        if key not in CLASS_MAP_NORM:
            skipped[raw_name] += 1
            continue
        cid = CLASS_MAP_NORM[key]
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
        y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        counts[cid] += 1
    with open(out_txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return counts, skipped


def prepare_src_val(m_val_lbl_dir, src_test_img_dir, out_val_dir, search_roots):
    val_stems = recover_split_stems(m_val_lbl_dir)
    print(f"Recovered {len(val_stems)} unique M_val source stems from {m_val_lbl_dir}")
    assert len(val_stems) == 66, f"Expected 66 M_val stems, got {len(val_stems)}"

    # Verify strict disjointness from src_test
    if os.path.isdir(src_test_img_dir):
        test_stems = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(src_test_img_dir, "*"))}
        overlap = set(val_stems) & test_stems
        assert len(overlap) == 0, f"Leakage! M_val overlaps src_test: {overlap}"
        print(f"Verified 0 overlap with {len(test_stems)} src_test photographs.")

    img_dir = os.path.join(out_val_dir, "images")
    lbl_dir = os.path.join(out_val_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    img_map, xml_map, txt_map = find_source_files_by_stems(val_stems, search_roots)
    print(f"Found source photos: {len(img_map)}/66 | XMLs: {len(xml_map)}/66 | source txts: {len(txt_map)}/66")
    if len(img_map) < 66:
        missing = sorted(set(val_stems) - set(img_map.keys()))[:5]
        raise FileNotFoundError(
            f"Could not locate all 66 original M_val photos under {search_roots}. "
            f"Missing examples: {missing}. Pass --raw-root <path_to_original_M_photos>."
        )
    if len(xml_map) < 66 and len(txt_map) < 66:
        missing = sorted(set(val_stems) - set(xml_map.keys()) - set(txt_map.keys()))[:5]
        raise FileNotFoundError(
            f"Could not locate all 66 M_val XML/txt source annotations. Missing examples: {missing}. "
            f"Pass --raw-root <path_to_original_M_annotations>."
        )

    total_cnt = Counter()
    total_skip = Counter()
    for st in val_stems:
        src_im = img_map[st]
        dst_im = os.path.join(img_dir, os.path.basename(src_im))
        if not os.path.exists(dst_im):
            os.symlink(src_im, dst_im)
        dst_lbl = os.path.join(lbl_dir, st + ".txt")
        if st in xml_map:
            im = cv2.imread(src_im)
            H, W = im.shape[:2]
            c, sk = convert_xml_to_yolo(xml_map[st], dst_lbl, img_wh=(W, H))
            total_cnt.update(c)
            total_skip.update(sk)
        else:
            src_txt = txt_map[st]
            with open(src_txt, encoding="utf-8") as f_in:
                txt = f_in.read()
            with open(dst_lbl, "w", encoding="utf-8") as f_out:
                f_out.write(txt)
            for ln in txt.splitlines():
                if ln.strip():
                    total_cnt[int(float(ln.split()[0]))] += 1

    print(f"Prepared src_val: 66 images, class counts = {dict(sorted(total_cnt.items()))}, total = {sum(total_cnt.values())}, skipped = {dict(total_skip)}")
    assert total_cnt[0] > 0 and total_cnt[1] > 0 and total_cnt[2] > 0, (
        f"Unexpected zero class count in M_val: {dict(total_cnt)} (skipped={dict(total_skip)})"
    )
    return img_dir, lbl_dir, dict(sorted(total_cnt.items()))


def starts(L, tile, stride):
    s = list(range(0, max(L - tile, 0) + 1, stride))
    if s[-1] != max(L - tile, 0):
        s.append(max(L - tile, 0))
    return s


def eval_whole_images(weight_path, src_images, src_labels, stride, evaluate_fn, classes=(0, 1, 2), tile=1024, imgsz=640, conf=0.001, iou=0.6, merge_iou=0.5, device="0"):
    model = YOLO(weight_path)
    sc = imgsz / tile
    files = sorted(f for f in glob.glob(os.path.join(src_images, "*")) if f.lower().endswith(IMG_EXT))
    preds, gts = {}, {}
    for f in files:
        img = cv2.imread(f)
        H, W = img.shape[:2]
        crops, offs = [], []
        for y in starts(H, tile, stride):
            for x in starts(W, tile, stride):
                crops.append(img[y:y + tile, x:x + tile])
                offs.append((x, y))
        allp = []
        for i in range(0, len(crops), 8):
            res_batch = model.predict(crops[i:i + 8], imgsz=imgsz, conf=conf, iou=iou, max_det=300, device=device, verbose=False)
            for r, (ox, oy) in zip(res_batch, offs[i:i + 8]):
                if len(r.boxes) == 0:
                    continue
                xy = r.boxes.xyxy.cpu().numpy().copy()
                xy[:, [0, 2]] += ox
                xy[:, [1, 3]] += oy
                allp.append(np.concatenate([xy, r.boxes.conf.cpu().numpy()[:, None], r.boxes.cls.cpu().numpy()[:, None]], 1))
        if allp:
            p = np.concatenate(allp, 0)
            keep = batched_nms(torch.tensor(p[:, :4]), torch.tensor(p[:, 4]), torch.tensor(p[:, 5]).long(), merge_iou)
            p = p[keep.numpy()]
            p[:, :4] *= sc
        else:
            p = np.zeros((0, 6))
        preds[f] = p
        lp = os.path.join(src_labels, os.path.splitext(os.path.basename(f))[0] + ".txt")
        g = np.loadtxt(lp, ndmin=2) if (os.path.exists(lp) and os.path.getsize(lp) > 0) else np.zeros((0, 5))
        if g.size:
            cx, cy, w, h = g[:, 1] * W, g[:, 2] * H, g[:, 3] * W, g[:, 4] * H
            g = np.stack([g[:, 0], (cx - w / 2) * sc, (cy - h / 2) * sc, (cx + w / 2) * sc, (cy + h / 2) * sc], 1)
        else:
            g = np.zeros((0, 5))
        gts[f] = g
    return evaluate_fn(preds, gts, list(classes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs of 'DisplayName=path_to_pt'")
    ap.add_argument("--strides", type=int, nargs="+", default=[819, 922])
    ap.add_argument("--m-val-labels", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/val")
    ap.add_argument("--src-test-images", default="/root/peanut_supp/r1/src_test/images")
    ap.add_argument("--src-val-dir", default="/root/peanut_supp/r1/src_val")
    ap.add_argument("--raw-root", action="append", default=[])
    ap.add_argument("--metrics-dir", default="/root/peanut_supp/r1")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-dir", default="/root/peanut_supp/r1/plant_prot_verify")
    args = ap.parse_args()

    sys.path.insert(0, args.metrics_dir)
    from metrics_coco import evaluate

    os.makedirs(args.out_dir, exist_ok=True)
    # If src_test images are symlinks, prepend their real parent directory for instant discovery
    inferred_roots = []
    if os.path.isdir(args.src_test_images):
        test_imgs = sorted(glob.glob(os.path.join(args.src_test_images, "*")))
        if test_imgs:
            real_parent = os.path.dirname(os.path.realpath(test_imgs[0]))
            inferred_roots.extend([real_parent, os.path.dirname(real_parent)])
    search_roots = list(args.raw_root) + inferred_roots + ["/root/autodl-tmp", "/root/peanut_supp", "/root/yolov12", "/root/data"]
    img_dir, lbl_dir, cls_counts = prepare_src_val(args.m_val_labels, args.src_test_images, args.src_val_dir, search_roots)

    rows = []
    for item in args.models:
        name, wt = item.split("=", 1)
        name, wt = name.strip(), wt.strip()
        if not os.path.isfile(wt):
            print(f"[skip] missing {wt}")
            continue
        for st in args.strides:
            res = eval_whole_images(wt, img_dir, lbl_dir, stride=st, evaluate_fn=evaluate, device=args.device)
            all_res = res["all"]
            pc = {c: (None if x is None else round(x, 2)) for c, x in all_res["per_class_AP50"].items()}
            row = {
                "Model": name,
                "Stride": st,
                "N_gt": sum(all_res["n_gt"].values()),
                "AP50": round(all_res["AP50"], 2),
                "AP50_95": round(all_res["AP50-95"], 2),
                "Leaf_spot_AP50": pc.get(0),
                "Leaf_scorch_AP50": pc.get(1),
                "Rust_AP50": pc.get(2),
            }
            rows.append(row)
            print(
                f"  M_val | {name:24s} | stride={st} | AP50={row['AP50']:.2f} | "
                f"AP50-95={row['AP50_95']:.2f} | LS={row['Leaf_spot_AP50']} LSc={row['Leaf_scorch_AP50']} Rust={row['Rust_AP50']}"
            )

    csv_path = os.path.join(args.out_dir, "mval_fullimage_stride.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_path = os.path.join(args.out_dir, "mval_fullimage_stride.md")
    lines = [
        f"# M_val Whole-Image Merged Evaluation (66 source photos, class counts={cls_counts}, total={sum(cls_counts.values())} boxes)",
        "",
        "| Model | Stride (px) | AP@50 (%) | AP@50–95 (%) | Leaf spot AP@50 | Leaf scorch AP@50 | Rust AP@50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Model']} | {r['Stride']} | {r['AP50']:.2f} | {r['AP50_95']:.2f} | "
            f"{r['Leaf_spot_AP50']} | {r['Leaf_scorch_AP50']} | {r['Rust_AP50']} |"
        )
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved: {csv_path}\nSaved: {md_path}")


if __name__ == "__main__":
    main()
