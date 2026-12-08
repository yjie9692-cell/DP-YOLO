#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- shared evaluation helpers (item C2).

Implements the evaluation protocol that the reviewers asked for:
  * the M-domain test set carries only the three disease classes, so a mean AP
    over "four classes" silently rewards a class that has zero ground-truth
    instances there;
  * therefore every run is reported with (a) per-class AP, (b) the mean over the
    three disease classes, (c) the mean over the classes that actually have
    ground truth in that protocol, and (d) Healthy reported separately on the
    S-domain test split.
"""
import glob
import json
import os

import numpy as np

NC = 4
CLS = ["Leaf spot", "Leaf scorch", "Rust", "Healthy"]

READY = "/root/autodl-tmp/Peanut_YOLO_Ready"
PROTOCOLS = {
    "M_test": dict(data="/root/yolov12/data_M.yaml", split="test",
                   labels=f"{READY}/M_domain/labels/test", note="canopy tiles, 3 disease classes only"),
    "S_test": dict(data="/root/yolov12/data_S.yaml", split="test",
                   labels=f"{READY}/S_domain/labels/test", note="single leaf, includes Healthy"),
    "Mixed_test": dict(data="/root/yolov12/data_Mixed.yaml", split="test",
                       labels=f"{READY}/mixed_domain/labels/test", note="tiles + single leaf"),
    "M_val": dict(data="/root/yolov12/data_M.yaml", split="val",
                  labels=f"{READY}/M_domain/labels/val", note="canopy tiles val"),
}


def gt_counts(labels_dir):
    """Ground-truth instances per class, read straight from the label files."""
    cnt = np.zeros(NC, dtype=int)
    for f in glob.glob(os.path.join(labels_dir, "*.txt")):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    c = int(line.split()[0])
                    if 0 <= c < NC:
                        cnt[c] += 1
    return cnt


def _ap_index(r, n):
    """Class ids that ultralytics returned metrics for.

    ultralytics' Metric only carries entries for classes that appear in the
    split (``ap_class_index``), so on M_test -- which has no Healthy -- the
    per-class arrays have length 3, not 4. Indexing them by 0..3 raises
    IndexError; they must be scattered back onto the full class axis first.
    """
    idx = getattr(getattr(r, "box", None), "ap_class_index", None)
    if idx is None:
        return np.arange(n, dtype=int)
    idx = np.asarray(idx, dtype=int).reshape(-1)
    if idx.size != n:
        return np.arange(n, dtype=int)
    return idx


def _expand(values, idx, nc=NC):
    """Scatter a present-classes-only vector onto the full nc-class axis."""
    values = np.asarray(values, dtype=float).reshape(-1)
    full = np.full(nc, np.nan, dtype=float)
    for j, c in enumerate(idx[: values.size]):
        if 0 <= int(c) < nc:
            full[int(c)] = values[j]
    return full


def _num(x):
    """JSON-safe float (NaN/inf -> None)."""
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else x


def evaluate(weights, protocols=("M_test", "S_test", "Mixed_test"), imgsz=640, batch=16,
             device="", conf=0.001, iou=0.7, max_det=300, plots=False, verbose=False):
    """Run ultralytics validation on each protocol and aggregate honestly."""
    from ultralytics import YOLO

    out = {"weights": str(weights), "protocols": {}}
    for name in protocols:
        p = PROTOCOLS[name]
        gt = gt_counts(p["labels"])
        model = YOLO(weights)
        r = model.val(data=p["data"], split=p["split"], imgsz=imgsz, batch=batch, device=device,
                      conf=conf, iou=iou, max_det=max_det, plots=plots, verbose=verbose)
        ap50_raw = np.asarray(r.box.ap50, dtype=float).reshape(-1)
        idx = _ap_index(r, ap50_raw.size)
        ap50 = _expand(ap50_raw, idx)
        ap = _expand(r.box.ap, idx)
        prec = _expand(r.box.p, idx)
        rec = _expand(r.box.r, idx)
        present = gt > 0
        n_disease = min(3, NC)
        dis = np.array([True] * n_disease + [False] * (NC - n_disease))
        dis_present = dis & present
        out["protocols"][name] = {
            "note": p["note"],
            "gt_instances": gt.tolist(),
            "gt_total": int(gt.sum()),
            "ap_class_index": [int(i) for i in idx],
            "per_class": {CLS[i]: {"AP50": _num(ap50[i]), "AP50-95": _num(ap[i]),
                                   "P": _num(prec[i]), "R": _num(rec[i]),
                                   "gt": int(gt[i])} for i in range(NC)},
            "mAP50_4cls_naive": _num(np.nanmean(ap50)),
            "mAP50-95_4cls_naive": _num(np.nanmean(ap)),
            "mAP50_disease3": _num(np.nanmean(ap50[dis])) if dis.any() else None,
            "mAP50-95_disease3": _num(np.nanmean(ap[dis])) if dis.any() else None,
            "mAP50_present": _num(np.nanmean(ap50[present])) if present.any() else None,
            "mAP50-95_present": _num(np.nanmean(ap[present])) if present.any() else None,
            "classes_present": [CLS[i] for i in np.where(present)[0]],
        }
    return out


def _f4(v):
    """Format a possibly-None metric as n/a instead of crashing."""
    return "n/a" if v is None else f"{v:.4f}"


def summary_line(ev, protocol="M_test"):
    d = ev["protocols"].get(protocol)
    if not d:
        return ""
    return (f"{protocol}: mAP50(3cls)={_f4(d['mAP50_disease3'])} "
            f"mAP50-95(3cls)={_f4(d['mAP50-95_disease3'])} "
            f"mAP50(naive4)={_f4(d['mAP50_4cls_naive'])}")


def table_md(evs, protocol="M_test"):
    """Markdown table: one row per weights file."""
    head = ("| model | " + " | ".join(f"{c} AP50" for c in CLS) +
            " | mAP50 3-cls | mAP50-95 3-cls | mAP50 naive 4-cls |")
    rows = [head, "|" + "---|" * (len(CLS) + 4)]
    for ev in evs:
        d = ev["protocols"].get(protocol)
        if not d:
            continue
        cells = [os.path.basename(os.path.dirname(os.path.dirname(ev["weights"]))) or str(ev["weights"])]
        cells += [_f4(d["per_class"][c]["AP50"]) for c in CLS]
        cells += [_f4(d["mAP50_disease3"]), _f4(d["mAP50-95_disease3"]), _f4(d["mAP50_4cls_naive"])]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def dump(ev, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(ev, f, indent=2, ensure_ascii=False)
