#!/usr/bin/env python
"""
DP-YOLO supplementary experiment suite -- item D3 / reviewer comment 4
Sliding-window (tiling) sensitivity of the M-domain, computed exactly from the
original 4608x3456 annotations. CPU only.

Tiler reconstructed from the shipped dataset and verified label-file by
label-file:

    xs = list(range(0, W - T + 1, stride)) + [W - T]
    ys = list(range(0, H - T + 1, stride)) + [H - T]

    a lesion is written to a tile if its box **intersects** the window at all
    (it is then clipped to the window), not only when its centre falls inside.
    All tiles are kept, including background-only tiles.

Verified: 4608x3456, 700 images, stride 819 -> 6x4 = 24 tiles/image, 16 800
tiles and 14 675 label instances, matching M_domain exactly.

Reported per stride: tiles/image, total tiles, label instances, duplication
factor, share of lesions that stay intact in at least one tile, share that is
clipped in every tile (never seen whole), and the edge-tile overlap artefact.

Usage
    python tiling_sensitivity.py                 # analytic table (steps 1-2)
    python tiling_sensitivity.py --verify        # + assert against shipped labels
    python tiling_sensitivity.py --generate 1024 # + write a dataset variant
"""
import argparse
import glob
import json
import os
from collections import Counter

import xml.etree.ElementTree as ET

M_IMG = "/root/autodl-tmp/PeanutSpot-Bench/M/images"
M_XML = "/root/autodl-tmp/PeanutSpot-Bench/M/annotations"
READY = "/root/autodl-tmp/Peanut_YOLO_Ready/M_domain"
TILE = 1024
CLASS_MAP = {"leaf_spot": 0, "scorch_spot": 1, "rust_disease": 2, "heath": 3,
             "healthy": 3, "rust": 2, "late_leaf_spot": 0, "early_leaf_spot": 1}
SHIPPED_STRIDE = 819
SHIPPED_TILES = 16800
SHIPPED_INSTANCES = 14675


def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    W = int(float(size.find("width").text))
    H = int(float(size.find("height").text))
    objs = []
    for o in root.findall("object"):
        nm = o.find("name")
        bb = o.find("bndbox")
        if nm is None or bb is None:
            continue
        key = nm.text.strip().lower().replace(" ", "_").replace("-", "_")
        if key not in CLASS_MAP:
            continue
        x1, y1 = float(bb.find("xmin").text), float(bb.find("ymin").text)
        x2, y2 = float(bb.find("xmax").text), float(bb.find("ymax").text)
        objs.append([CLASS_MAP[key], min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return W, H, objs


def grid(W, H, stride):
    xs = list(range(0, W - TILE + 1, stride))
    ys = list(range(0, H - TILE + 1, stride))
    if xs[-1] != W - TILE:
        xs.append(W - TILE)
    if ys[-1] != H - TILE:
        ys.append(H - TILE)
    return xs, ys


def analyse(xml_paths, stride):
    """Per-image geometry: the M-domain mixes landscape (4608x3456) and portrait
    (3456x4608) frames, so the grid must be built per image, not once globally."""
    n_les = 0
    instances = 0
    intact_any = 0
    clipped_everywhere = 0
    appear_ge2 = 0
    total_tiles = 0
    grid_shapes = Counter()
    inner_x, inner_y, edge_x, edge_y = [], [], [], []
    for p in xml_paths:
        try:
            W, H, objs = parse(p)
        except ET.ParseError:
            continue
        xs, ys = grid(W, H, stride)
        total_tiles += len(xs) * len(ys)
        grid_shapes[f"{len(xs)}x{len(ys)}"] += 1
        if len(xs) > 1:
            inner_x.append(TILE - (xs[1] - xs[0]))
            edge_x.append(TILE - (xs[-1] - xs[-2]))
        if len(ys) > 1:
            inner_y.append(TILE - (ys[1] - ys[0]))
            edge_y.append(TILE - (ys[-1] - ys[-2]))

        touched = {i: [] for i in range(len(objs))}
        for ty in ys:
            for tx in xs:
                for i, (c, x1, y1, x2, y2) in enumerate(objs):
                    ix1, iy1 = max(x1, tx), max(y1, ty)
                    ix2, iy2 = min(x2, tx + TILE), min(y2, ty + TILE)
                    if ix2 - ix1 < 1 or iy2 - iy1 < 1:
                        continue
                    touched[i].append((tx, ty))
        for i, (c, x1, y1, x2, y2) in enumerate(objs):
            n_les += 1
            hits = touched[i]
            instances += len(hits)
            if len(hits) >= 2:
                appear_ge2 += 1
            if any(x1 >= tx and x2 <= tx + TILE and y1 >= ty and y2 <= ty + TILE for tx, ty in hits):
                intact_any += 1
            elif hits:
                clipped_everywhere += 1

    def mode(v):
        return Counter(v).most_common(1)[0][0] if v else 0

    return {
        "stride": stride,
        "nominal_overlap_px": TILE - stride,
        "nominal_overlap_pct": round(100.0 * (TILE - stride) / TILE, 1),
        "inner_overlap_px": [mode(inner_x), mode(inner_y)],
        "edge_overlap_px": [mode(edge_x), mode(edge_y)],
        "edge_overlap_pct": [round(100.0 * mode(edge_x) / TILE, 1), round(100.0 * mode(edge_y) / TILE, 1)],
        "grid_shapes": dict(grid_shapes),
        "tiles_per_image": round(total_tiles / max(len(xml_paths), 1), 2),
        "total_tiles": total_tiles,
        "lesions": n_les,
        "label_instances": instances,
        "duplication_factor": round(instances / max(n_les, 1), 3),
        "lesions_in_ge2_tiles_pct": round(100.0 * appear_ge2 / max(n_les, 1), 2),
        "lesions_intact_somewhere_pct": round(100.0 * intact_any / max(n_les, 1), 2),
        "lesions_clipped_everywhere_pct": round(100.0 * clipped_everywhere / max(n_les, 1), 2),
    }


def verify_shipped():
    """Count tiles and label instances actually present in M_domain."""
    out = {}
    for split in ("train", "val", "test"):
        labs = glob.glob(os.path.join(READY, "labels", split, "*.txt"))
        ninst = 0
        for f in labs:
            with open(f) as fh:
                ninst += sum(1 for ln in fh if ln.strip())
        out[split] = {"tiles": len(labs), "label_instances": ninst}
    out["total"] = {"tiles": sum(v["tiles"] for v in out.values()),
                    "label_instances": sum(v["label_instances"] for v in out.values())}
    return out


def generate(stride, out_root, splits=("train",), quality=88, drop_background=False):
    """Write a tiling variant (images + YOLO labels + data.yaml).

    Geometry and labelling follow the verified shipped convention (any overlap,
    box clipped to the window; background tiles kept unless drop_background).
    The image-level train/val/test split of the shipped dataset is preserved, so
    variants differ only in the window stride.
    """
    from PIL import Image
    tag = f"M_domain_ov{int(round(100 * (TILE - stride) / TILE))}"
    root = os.path.join(out_root, tag)
    src_imgs = sorted(glob.glob(os.path.join(M_IMG, "*.jpg")))

    split_of = {}
    for split in ("train", "val", "test"):
        for f in glob.glob(os.path.join(READY, "labels", split, "*.txt")):
            base = os.path.basename(f)[:-4]
            split_of[base.rsplit("_", 2)[0]] = split

    made = Counter()
    for ip in src_imgs:
        src = os.path.basename(ip)[:-4]
        split = split_of.get(src, "train")
        if split not in splits:
            continue
        xp = os.path.join(M_XML, src + ".jpg.xml")
        if not os.path.exists(xp):
            continue
        W, H, objs = parse(xp)
        xs, ys = grid(W, H, stride)
        idir = os.path.join(root, "images", split)
        ldir = os.path.join(root, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        img = Image.open(ip)
        for ty in ys:
            for tx in xs:
                lines = []
                for (c, x1, y1, x2, y2) in objs:
                    ix1, iy1 = max(x1, tx), max(y1, ty)
                    ix2, iy2 = min(x2, tx + TILE), min(y2, ty + TILE)
                    if ix2 - ix1 < 1 or iy2 - iy1 < 1:
                        continue
                    cx = ((ix1 + ix2) / 2 - tx) / TILE
                    cy = ((iy1 + iy2) / 2 - ty) / TILE
                    bw, bh = (ix2 - ix1) / TILE, (iy2 - iy1) / TILE
                    lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                if drop_background and not lines:
                    continue
                name = f"{src}_{tx}_{ty}"
                img.crop((tx, ty, tx + TILE, ty + TILE)).save(
                    os.path.join(idir, name + ".jpg"), quality=quality)
                with open(os.path.join(ldir, name + ".txt"), "w") as fh:
                    fh.write("\n".join(lines) + ("\n" if lines else ""))
                made[split] += 1
    with open(os.path.join(root, "data.yaml"), "w") as fh:
        fh.write(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n\n"
                 "names:\n  0: Leaf spot\n  1: Leaf scorch\n  2: Rust\n  3: Healthy\n")
    return root, dict(made)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/peanut_supp/results")
    ap.add_argument("--strides", default="1024,922,819,717")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--generate", type=int, default=None)
    ap.add_argument("--gen-root", default="/root/autodl-tmp")
    ap.add_argument("--gen-splits", default="train")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    xml_paths = sorted(glob.glob(os.path.join(M_XML, "*.xml")))
    rows = [analyse(xml_paths, s) for s in [int(x) for x in args.strides.split(",")]]

    table = ["| Nominal overlap | stride | tiles/image | total tiles | label instances | "
             "duplication factor | lesions in >=2 tiles | intact in some tile | clipped in every tile |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        table.append(
            f"| {r['nominal_overlap_pct']}% | {r['stride']} | {r['tiles_per_image']} | "
            f"{r['total_tiles']} | {r['label_instances']} | "
            f"{r['duplication_factor']}x | {r['lesions_in_ge2_tiles_pct']}% | "
            f"{r['lesions_intact_somewhere_pct']}% | {r['lesions_clipped_everywhere_pct']}% |")
    txt = "\n".join(table)
    print(txt)

    edge = ["", "Nominal stride is not uniform: the right/bottom tile is edge-aligned."]
    for r in rows:
        edge.append(f"* stride {r['stride']} ({r['nominal_overlap_pct']}% nominal): inner overlap "
                    f"{r['inner_overlap_px'][0]}/{r['inner_overlap_px'][1]} px (x/y); edge tile overlap "
                    f"{r['edge_overlap_px'][0]}/{r['edge_overlap_px'][1]} px "
                    f"({r['edge_overlap_pct'][0]}%/{r['edge_overlap_pct'][1]}%)")
    print("\n".join(edge))

    payload = {"n_source_images": len(xml_paths), "tile_px": TILE,
               "label_rule": "box written to a tile if it intersects the window; clipped to the window; "
                             "background tiles retained",
               "rows": rows}
    if args.verify:
        v = verify_shipped()
        payload["shipped_dataset"] = v
        print("\nShipped M_domain:")
        for k, d in v.items():
            print(f"  {k}: tiles={d['tiles']} label_instances={d['label_instances']}")
        rec = [r for r in rows if r["stride"] == SHIPPED_STRIDE][0]
        ok = rec["total_tiles"] == v["total"]["tiles"] and rec["label_instances"] == v["total"]["label_instances"]
        payload["reconstruction_matches_shipped"] = bool(ok)
        print(f"  reconstruction @{SHIPPED_STRIDE}: tiles={rec['total_tiles']} "
              f"instances={rec['label_instances']} -> exact match: {ok}")

    with open(os.path.join(args.out, "tiling_sensitivity.json"), "w") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(args.out, "tiling_sensitivity.md"), "w") as f:
        f.write(txt + "\n\n" + "\n".join(edge) + "\n")

    if args.generate is not None:
        splits = tuple(x for x in args.gen_splits.split(",") if x)
        root, made = generate(args.generate, args.gen_root, splits=splits)
        print(f"\ngenerated {root}: {made}")


if __name__ == "__main__":
    main()
