#!/usr/bin/env python
"""
DP-YOLO supplementary experiment suite -- item D1 / C3
Annotation-level statistics for Table 1 (manuscript Table 1, row "Pending").

Reads the original LabelImg XML annotations (pre-tiling for M-domain,
pre-augmentation for S-domain) and reports, per domain and per class:

  * source images containing >=1 lesion of that class
  * lesion instance count
  * box width/height median [IQR] in the 640x640 network input space
  * box area ratio median [IQR]  (area / 640^2)
  * small-lesion count and fraction  (area < 32^2 px  == 1 grid cell at stride 4
    is 4x4, so 32^2 is the COCO "small" upper bound and also 8x8 px at stride 4)

Nothing is inferred: every number comes from the XML files on disk.

Usage
    python stats_annotations.py --out /root/peanut_supp/results
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import Counter, defaultdict

import xml.etree.ElementTree as ET

# canonical class order used by every data_*.yaml in this project
CANON = {
    "leaf_spot": "Leaf spot",
    "late_leaf_spot": "Leaf spot",
    "scorch_spot": "Leaf scorch",
    "early_leaf_spot": "Leaf scorch",
    "rust": "Rust",
    "rust_disease": "Rust",
    "heath": "Healthy",
    "healthy": "Healthy",
}
CLASSES = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]

M_XML = "/root/autodl-tmp/PeanutSpot-Bench/M/annotations"
S_XML = "/root/autodl-tmp/PeanutSpot-Bench/S/annotations"

TILE = 1024.0          # sliding window size used to build the M-domain tiles
INPUT = 640.0          # network input size
M_SCALE = INPUT / TILE  # 0.625 : a tile pixel at 1024 is 0.625 px at 640
SMALL_PX2 = 32.0 ** 2   # 1024 px^2


def canon(name):
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    return CANON.get(key, None)


def iqr(vals):
    """median and inter-quartile range (numpy-free, deterministic)."""
    if not vals:
        return None, None
    v = sorted(vals)
    med = statistics.median(v)

    def pct(p):
        if len(v) == 1:
            return v[0]
        k = (len(v) - 1) * p
        f, c = int(k), min(int(k) + 1, len(v) - 1)
        return v[f] + (v[c] - v[f]) * (k - f)

    return med, pct(0.75) - pct(0.25)


def parse_xml(path):
    tree = ET.parse(path)
    root = tree.getroot()
    size = root.find("size")
    w0 = float(size.find("width").text) if size is not None else None
    h0 = float(size.find("height").text) if size is not None else None
    objs = []
    for obj in root.findall("object"):
        nm = obj.find("name")
        bb = obj.find("bndbox")
        if nm is None or bb is None:
            continue
        try:
            x1, y1 = float(bb.find("xmin").text), float(bb.find("ymin").text)
            x2, y2 = float(bb.find("xmax").text), float(bb.find("ymax").text)
        except (TypeError, ValueError):
            continue
        objs.append({"raw_name": nm.text.strip(), "w": abs(x2 - x1), "h": abs(y2 - y1),
                     "x1": min(x1, x2), "y1": min(y1, y2), "x2": max(x1, x2), "y2": max(y1, y2)})
    return w0, h0, objs


def collect(xml_paths, scale, domain):
    per_class = {c: {"images": 0, "boxes": 0, "w": [], "h": [], "area_ratio": [], "small": 0}
                 for c in CLASSES}
    unknown = Counter()
    n_img = 0
    n_img_empty = 0
    boxes_per_image = []
    img_ids_with = defaultdict(set)
    for p in xml_paths:
        try:
            _, _, objs = parse_xml(p)
        except ET.ParseError:
            continue
        n_img += 1
        img_id = os.path.basename(p)
        boxes_per_image.append(len(objs))
        if not objs:
            n_img_empty += 1
        for o in objs:
            c = canon(o["raw_name"])
            if c is None or c not in per_class:
                unknown[o["raw_name"]] += 1
                continue
            w, h = o["w"] * scale, o["h"] * scale
            per_class[c]["boxes"] += 1
            per_class[c]["w"].append(w)
            per_class[c]["h"].append(h)
            ar = (w * h) / (INPUT * INPUT)
            per_class[c]["area_ratio"].append(ar)
            if w * h < SMALL_PX2:
                per_class[c]["small"] += 1
            img_ids_with[c].add(img_id)
    for c in CLASSES:
        per_class[c]["images"] = len(img_ids_with[c])
    return {
        "domain": domain,
        "scale_applied": scale,
        "xml_files": n_img,
        "images_without_any_box": n_img_empty,
        "boxes_per_image_median": statistics.median(boxes_per_image) if boxes_per_image else 0,
        "boxes_per_image_max": max(boxes_per_image) if boxes_per_image else 0,
        "classes": per_class,
        "unmapped_object_names": dict(unknown),
    }


def summarise(block):
    rows = []
    for c in CLASSES:
        d = block["classes"][c]
        if d["boxes"] == 0:
            rows.append({"class": c, "images": d["images"], "boxes": 0})
            continue
        wm, wi = iqr(d["w"])
        hm, hi = iqr(d["h"])
        am, ai = iqr(d["area_ratio"])
        rows.append({
            "class": c,
            "images": d["images"],
            "boxes": d["boxes"],
            "w_median": round(wm, 1), "w_iqr": round(wi, 1),
            "h_median": round(hm, 1), "h_iqr": round(hi, 1),
            "area_ratio_median": round(am, 5), "area_ratio_iqr": round(ai, 5),
            "small_n": d["small"],
            "small_pct": round(100.0 * d["small"] / d["boxes"], 2),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/peanut_supp/results")
    ap.add_argument("--m-xml", default=M_XML)
    ap.add_argument("--s-xml", default=S_XML)
    ap.add_argument("--s-max-index", type=int, default=290,
                    help="largest S_xxx index that belongs to the 290 unaugmented source images")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m_paths = sorted(glob.glob(os.path.join(args.m_xml, "*.xml")))
    s_all = sorted(glob.glob(os.path.join(args.s_xml, "*.xml")))

    def src_index(p):
        m = re.search(r"S_(\d+)_", os.path.basename(p))
        return int(m.group(1)) if m else 10 ** 9

    s_paths = [p for p in s_all if src_index(p) <= args.s_max_index]

    m_block = collect(m_paths, M_SCALE, "M-domain")
    s_block = collect(s_paths, 1.0, "S-domain")

    report = {
        "definition": {
            "M_domain": "700 source images 4608x3456, annotated on the original frame; "
                        "box sizes rescaled by 1024->640 (x0.625) to the network input space",
            "S_domain": f"{len(s_paths)} unaugmented single-leaf source images (S_001..S_{args.s_max_index}), "
                        "640x640, no rescaling; the 999 augmented copies are excluded to avoid double counting",
            "small_lesion": "width*height < 32*32 = 1024 px^2 in the 640x640 input",
        },
        "M": m_block,
        "S": s_block,
        "M_table_rows": summarise(m_block),
        "S_table_rows": summarise(s_block),
    }

    with open(os.path.join(args.out, "annotation_stats.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # markdown table for the manuscript
    lines = ["| Domain | Class | Source images (n) | Lesion boxes (n) | w x h median [IQR] px @640 | "
             "Area ratio median [IQR] | Small <32^2 px, n (%) |",
             "|---|---|---|---|---|---|---|"]
    for blk, tag in ((report["M_table_rows"], "M-domain"), (report["S_table_rows"], "S-domain")):
        for r in blk:
            if r["boxes"] == 0:
                lines.append(f"| {tag} | {r['class']} | {r['images']} | 0 | n/a | n/a | n/a |")
            else:
                lines.append(
                    f"| {tag} | {r['class']} | {r['images']} | {r['boxes']} | "
                    f"{r['w_median']} x {r['h_median']} [{r['w_iqr']}, {r['h_iqr']}] | "
                    f"{r['area_ratio_median']:.4f} [{r['area_ratio_iqr']:.4f}] | "
                    f"{r['small_n']} ({r['small_pct']}%) |")
    tot = []
    for blk in (m_block, s_block):
        b = sum(blk["classes"][c]["boxes"] for c in CLASSES)
        sm = sum(blk["classes"][c]["small"] for c in CLASSES)
        tot.append((blk["domain"], b, sm))
    lines.append("")
    for dom, b, sm in tot:
        lines.append(f"* {dom}: {b} lesion boxes in total, {sm} ({100.0*sm/max(b,1):.2f}%) below 32x32 px.")
    txt = "\n".join(lines)
    with open(os.path.join(args.out, "table1_annotation_stats.md"), "w") as f:
        f.write(txt + "\n")
    print(txt)

    for dom in ("M", "S"):
        blk = report[dom]
        print(f"\n[{blk['domain']}] xml={blk['xml_files']} empty_images={blk['images_without_any_box']} "
              f"boxes/img median={blk['boxes_per_image_median']} max={blk['boxes_per_image_max']}")
        if blk["unmapped_object_names"]:
            print(f"  unmapped object names: {blk['unmapped_object_names']}")


if __name__ == "__main__":
    main()
