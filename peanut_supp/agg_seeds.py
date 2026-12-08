#!/usr/bin/env python
"""Aggregate per-seed run records into arm-level mean +/- std (reviewer C4).

Reads  results/runs/<run_id>.json  written by run_one.py, groups by arm
(run_id with the trailing _s<k> stripped), and reports for every metric:

    n, mean, sample std (ddof=1, only when n >= 2), min, max, per-seed values

Metrics are the ones the manuscript tables need:
    val50 / val95                training-internal Mixed val, best epoch
    M_test   mAP50 / mAP50-95   three disease classes (Healthy absent in this split)
    Mixed    4-class mAP50, 3-class mAP50
    S_test   3-class mAP50

Nothing here touches the GPU; safe to run while training is in progress.
"""
import csv
import glob
import json
import math
import os
import re
import sys

RUNS = os.environ.get("DP_RUNS", "/root/peanut_supp/results/runs")
# ultralytics writes the per-epoch CSV to <project>/runs/<run_id>/, one level above
# the results/runs directory that holds the JSON records.
TRAIN_DIR = os.environ.get("DP_TRAIN_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(RUNS)), "runs"))
OUT_MD = os.environ.get("DP_SEED_MD", "/root/peanut_supp/results/seed_summary.md")
OUT_CSV = os.environ.get("DP_SEED_CSV", "/root/peanut_supp/results/seed_summary.csv")

SEED_RE = re.compile(r"^(?P<arm>.+)_s(?P<seed>\d+)$")

# (column key, human label, extractor)
METRICS = [
    ("val50", "Mixed val mAP50", lambda d: d.get("best_map50") if d.get("best_map50") is not None else _csv_best(d, "metrics/mAP50(B)")),
    ("val95", "Mixed val mAP50-95", lambda d: d.get("best_map5095") if d.get("best_map5095") is not None else _csv_best(d, "metrics/mAP50-95(B)")),
    ("M50", "M_test 3cls mAP50", lambda d: _proto(d, "M_test", "mAP50_disease3")),
    ("M95", "M_test 3cls mAP50-95", lambda d: _proto(d, "M_test", "mAP50-95_disease3")),
    ("X50_4", "Mixed_test 4cls mAP50", lambda d: _proto(d, "Mixed_test", "mAP50_4cls_naive")),
    ("X50_3", "Mixed_test 3cls mAP50", lambda d: _proto(d, "Mixed_test", "mAP50_disease3")),
    ("S50", "S_test 3cls mAP50", lambda d: _proto(d, "S_test", "mAP50_disease3")),
]


def _proto(d, proto, key):
    ev = (d.get("eval") or {}).get("protocols") or {}
    p = ev.get(proto)
    if not p:
        return None
    return p.get(key)


def _csv_best(d, col):
    """Fallback: read the run's results.csv directly if the JSON lacks the field."""
    run_id = d.get("run_id")
    if not run_id:
        return None
    p = os.path.join(TRAIN_DIR, run_id, "results.csv")
    if not os.path.exists(p):
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    try:
        return max(float(r[col]) for r in rows if r.get(col) not in (None, ""))
    except (KeyError, ValueError):
        return None


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return 0, None, None
    m = sum(vals) / n
    if n < 2:
        return n, m, None
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return n, m, math.sqrt(var)


def load():
    arms = {}
    for p in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        try:
            d = json.load(open(p))
        except Exception as e:  # noqa: BLE001
            print("!! unreadable", p, e, file=sys.stderr)
            continue
        if d.get("status") != "ok":
            continue
        m = SEED_RE.match(d.get("run_id") or os.path.basename(p)[:-5])
        if not m:
            continue
        arm, seed = m.group("arm"), int(m.group("seed"))
        d["run_id"] = d.get("run_id") or os.path.basename(p)[:-5]
        arms.setdefault(arm, []).append((seed, d))
    for v in arms.values():
        v.sort(key=lambda x: x[0])
    return arms


def fmt(m, s):
    if m is None:
        return "n/a"
    return f"{m:.4f}" if s is None else f"{m:.4f} ± {s:.4f}"


def main():
    arms = load()
    if not arms:
        print("no completed runs yet")
        return

    lines = ["# Per-seed aggregate (reviewer C4)", "",
             "Sample std (ddof=1) is only defined for n >= 2; arms with a single seed show the value alone.", ""]

    header = "| arm | n | seeds | " + " | ".join(lbl for _, lbl, _ in METRICS) + " |"
    sep = "|" + "---|" * (3 + len(METRICS))
    lines += [header, sep]

    rows_csv = []
    for arm in sorted(arms):
        runs = arms[arm]
        seeds = ",".join(str(s) for s, _ in runs)
        cells = [arm, str(len(runs)), seeds]
        row = dict(arm=arm, n=len(runs), seeds=seeds)
        for key, _lbl, fn in METRICS:
            vals = [fn(d) for _, d in runs]
            n, m, s = mean_std(vals)
            cells.append(fmt(m, s))
            row[key + "_mean"] = None if m is None else round(m, 5)
            row[key + "_std"] = None if s is None else round(s, 5)
            row[key + "_values"] = ";".join("n/a" if v is None else f"{v:.4f}" for v in vals)
        lines.append("| " + " | ".join(cells) + " |")
        rows_csv.append(row)

    # per-seed detail
    lines += ["", "## Per-seed detail", "",
              "| run | " + " | ".join(lbl for _, lbl, _ in METRICS) + " |",
              "|" + "---|" * (1 + len(METRICS))]
    for arm in sorted(arms):
        for seed, d in arms[arm]:
            cells = [d["run_id"]]
            for _key, _lbl, fn in METRICS:
                v = fn(d)
                cells.append("n/a" if v is None else f"{v:.4f}")
            lines.append("| " + " | ".join(cells) + " |")
            rows_csv.append(dict(run_id=d["run_id"], arm=arm, seed=seed))

    md = "\n".join(lines) + "\n"
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)

    cols = ["arm", "n", "seeds"] + [k + s for k, _l, _f in METRICS for s in ("_mean", "_std", "_values")] + ["run_id", "seed"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows_csv:
            w.writerow(r)

    print(md)
    print(f"written: {OUT_MD}\nwritten: {OUT_CSV}")


if __name__ == "__main__":
    main()
