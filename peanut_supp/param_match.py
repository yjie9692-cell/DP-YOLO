#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- parameter / compute matching (item C7).

The reviewers point out that under M-only training DP-YOLO (13.48 M) is compared
with YOLOv8m/11m/12m (20-26 M). This builds a *parameter-matched* version of the
same 3-level baseline and reports parameters and GFLOPs for every candidate, so
the M-only comparison can be redone at equal capacity.

    python param_match.py --target 13.48 --sweep
    python param_match.py --target 13.48 --write configs/yolov12m_baseline_13_5M.yaml
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, "/root/yolov12")
sys.path.insert(0, "/root/peanut_supp")

BASE = "/root/yolov12/ablation_configs/yolov12m_baseline.yaml"
P2CFG = "/root/yolov12/ablation_configs/yolov12m_p2.yaml"
REF = {
    "yolov8m.pt": "/root/yolov12/yolov8m.pt",
    "yolo11m.pt": "/root/yolov12/yolo11m.pt",
    "yolov12m.pt (official baseline)": "/root/yolov12/yolov12m.pt",
}


def load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def build_body(scale, out_path):
    """Rewrite only the `scales` block of the baseline config."""
    import yaml
    d = load_yaml(BASE)
    d["scales"] = {"m": list(scale)}
    with open(out_path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
    return out_path


def count(cfg_path, imgsz=640, with_flops=True):
    from ultralytics import YOLO
    m = YOLO(cfg_path).model
    params = sum(p.numel() for p in m.parameters())
    flops = None
    if not with_flops:
        return params, None
    try:
        import thop
        import torch
        x = torch.zeros(1, 3, imgsz, imgsz)
        import copy
        macs, _ = thop.profile(copy.deepcopy(m), inputs=(x,), verbose=False)
        flops = float(macs) * 2
    except Exception:
        pass
    return params, flops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=13.48, help="target parameters in millions")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--write", default="")
    ap.add_argument("--out", default="/root/peanut_supp/results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tmpdir = "/tmp/pm_cfg"
    os.makedirs(tmpdir, exist_ok=True)

    rows = []
    for name, path in REF.items():
        try:
            p, f = count(path)
            rows.append(dict(config=name, params_M=round(p / 1e6, 3),
                             gflops=round(f / 1e9, 1) if f else None, note="reference / pretrained"))
        except Exception as e:
            rows.append(dict(config=name, params_M=None, gflops=None, note=f"failed: {type(e).__name__}"))

    p2p, p2f = count(P2CFG)
    rows.append(dict(config="DP-YOLO (P2 head)", params_M=round(p2p / 1e6, 3),
                     gflops=round(p2f / 1e9, 1) if p2f else None, note="proposed"))

    basep, basef = count(BASE)
    rows.append(dict(config="baseline 3-level (shipped m scale)", params_M=round(basep / 1e6, 3),
                     gflops=round(basef / 1e9, 1) if basef else None,
                     note="same trunk, no P2 head"))

    best = None
    if args.sweep:
        scores = []
        for width, depth in itertools.product([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
                                             [0.34, 0.5, 0.67, 0.75, 1.0]):
            cfg = build_body([depth, width, 768], os.path.join(tmpdir, f"b_{depth}_{width}.yaml"))
            try:
                p, f = count(cfg, with_flops=False)
            except Exception:
                continue
            scores.append((abs(p / 1e6 - args.target), depth, width, p / 1e6, f))
        scores.sort()
        for d_err, depth, width, pm, f in scores[:4]:
            rows.append(dict(config=f"sweep d={depth} w={width}", params_M=round(pm, 3),
                             gflops=None,
                             note=f"|delta|={d_err:.3f} M vs target {args.target} M"))
        best = scores[0]

    txt = "\n".join(f"| {r['config']} | {r['params_M']} | {r['gflops']} | {r['note']} |" for r in rows)
    md = ("| config | params (M) | GFLOPs @640 | note |\n|---|---|---|---|\n" + txt)
    print(md)
    with open(os.path.join(args.out, "param_match.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(args.out, "param_match.json"), "w") as f:
        json.dump(rows, f, indent=2)

    if args.write:
        if not best:
            raise SystemExit("--write needs --sweep")
        _, depth, width, pm, _ = best
        out = build_body([depth, width, 768], os.path.abspath(args.write))
        print(f"\nwrote {out}: depth={depth} width={width} params={pm:.3f} M")


if __name__ == "__main__":
    main()
