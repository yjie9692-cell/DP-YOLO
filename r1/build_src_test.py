"""Build a source-level test set for eval_fullimage.py.

eval_fullimage tiles the ORIGINAL test photographs and evaluates against source-level
boxes, so it needs (a) the 74 source photographs and (b) YOLO txt boxes normalised to
the source image, not to a tile.

The tile split already tells us which source photographs belong to the test set:
every tile label is named <source_stem>_<x>_<y>.txt. We recover <source_stem>, symlink
the photograph, and convert its LabelImg XML with the same class map used in training.
"""
import glob
import os
import re

SRC = "/root/autodl-tmp/PeanutSpot-Bench/M"
TILE_LBL = "/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test"
OUT = "/root/peanut_supp/r1/src_test"
CMAP = {"Leaf_Spot": 0, "Scorch_Spot": 1, "Rust": 2, "Rust_Disease": 2, "Healthy": 3}

from eval_fullimage import xml2yolo  # noqa: E402

os.makedirs(OUT + "/images", exist_ok=True)
os.makedirs(OUT + "/labels", exist_ok=True)

stems = set()
for f in glob.glob(TILE_LBL + "/*.txt"):
    m = re.match(r"^(.+)_\d+_\d+\.txt$", os.path.basename(f))
    if m:
        stems.add(m.group(1))

ok = miss_img = miss_xml = 0
for s in sorted(stems):
    img = os.path.join(SRC, "images", s + ".jpg")
    xml = os.path.join(SRC, "annotations", s + ".jpg.xml")
    if not os.path.exists(img):
        miss_img += 1
        continue
    dst = os.path.join(OUT, "images", s + ".jpg")
    if not os.path.exists(dst):
        os.symlink(img, dst)
    if os.path.exists(xml):
        xml2yolo(xml, CMAP, os.path.join(OUT, "labels", s + ".txt"))
        ok += 1
    else:
        miss_xml += 1

print(f"source test stems: {len(stems)}  wired: {ok}  missing_image: {miss_img}  missing_xml: {miss_xml}")
