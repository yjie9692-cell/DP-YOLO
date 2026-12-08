#!/usr/bin/env python
"""Compact status of every run under /root/peanut_supp/runs."""
import csv
import glob
import os

ROOT = "/root/peanut_supp/runs"


def read(p):
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k.strip(): v.strip() for k, v in r.items()} for r in rows]


def fl(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


print("%-16s %5s %8s %8s %8s %8s %8s %9s" % (
    "run", "ep", "best50", "best5095", "last50", "box_loss", "cls_loss", "elapsed_h"))
tot = 0.0
for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
    p = os.path.join(d, "results.csv")
    if not os.path.isfile(p):
        print("%-16s  (no results.csv)" % os.path.basename(d))
        continue
    rows = read(p)
    if not rows:
        continue
    key = [k for k in rows[0] if "mAP50" in k and "95" not in k][0]
    key95 = [k for k in rows[0] if "mAP50-95" in k][0]
    v50 = [fl(r[key]) for r in rows]
    v95 = [fl(r[key95]) for r in rows]
    last = rows[-1]
    el = fl(last.get("time", "nan")) / 3600.0
    tot += el
    print("%-16s %5d %8.4f %8.4f %8.4f %8.4f %8.4f %9.2f" % (
        os.path.basename(d), int(float(last["epoch"])) + 1, max(v50), max(v95),
        v50[-1], fl(last.get("train/box_loss", "nan")),
        fl(last.get("train/cls_loss", "nan")), el))
print("total GPU-hours logged: %.1f" % tot)
