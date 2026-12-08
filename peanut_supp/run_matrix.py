#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- experiment matrix orchestrator.

Every arm differs from its control in exactly one factor (regression term,
assigner, training domain, or tiling stride), which is what the reviewers asked
for (C4/C5/C6/C7, D2/D3/D4/D9).

    python run_matrix.py --list
    python run_matrix.py --groups factorial loss --seeds 0,1,2 --dry-run
    python run_matrix.py --groups factorial --seeds 0,1,2 --device 0

Design notes
  * one subprocess per arm (fresh interpreter, isolated env switches)
  * resumable: an arm is skipped when its result JSON exists with status ok
  * every arm is recorded with the git commit, seed, switch states and the full
    per-class evaluation on M_test / S_test / Mixed_test
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = "/root/peanut_supp"
RESULTS = os.path.join(HERE, "results")
SPECS = os.path.join(RESULTS, "specs")
RUNS = os.path.join(RESULTS, "runs")
PY = "/root/miniconda3/envs/yolov12/bin/python"

BASE3 = "ablation_configs/yolov12m_baseline.yaml"   # 13.20 M, 3-level head
P2 = "ablation_configs/yolov12m_p2.yaml"            # 13.48 M, P2..P5 head (= DP-YOLO trunk)
Y12M = "/root/yolov12/yolov12m.pt"                  # official pretrained weights

DATA = {
    "mixed": "/root/yolov12/data_Mixed.yaml",
    "M": "/root/yolov12/data_M.yaml",
    "S": "/root/yolov12/data_S.yaml",
    "ov0": "/root/autodl-tmp/M_domain_ov0/data.yaml",
    "ov30": "/root/autodl-tmp/M_domain_ov30/data.yaml",
}

# measured on this host: 13.2 M model, 14 440 images, imgsz 640, batch 16, RTX 4090
SEC_PER_EPOCH_REF = 117.0
TRAIN_IMAGES_REF = 14440.0

TRAIN_IMAGES = {"mixed": 14440, "M": 13440, "S": 1000, "ov0": 11200, "ov30": 16800}


def arm(run_id, group, model, data, loss, seeds=(0, 1, 2), assigner="ciou", why="", protocols=None):
    return dict(run_id=run_id, group=group, model=model, data=DATA[data], data_key=data,
                loss=loss, assigner=assigner, seeds=list(seeds), why=why,
                eval_protocols=protocols or ["M_test", "S_test", "Mixed_test"])


ARMS = [
    # ---------------- C6 / C4 : 2x2 factorial with 3 seeds -------------------
    arm("F_base_ciou", "factorial", BASE3, "mixed", "ciou",
        why="control: 3-level head, standard CIoU"),
    arm("F_base_custom", "factorial", BASE3, "mixed", "custom",
        why="regression term alone, without the P2 branch"),
    arm("F_p2_ciou", "factorial", P2, "mixed", "ciou",
        why="P2 branch alone, without the custom term"),
    arm("F_p2_custom", "factorial", P2, "mixed", "custom",
        why="DP-YOLO: P2 + custom term"),

    # ---------------- C5 / D2 : loss-shape comparison ------------------------
    arm("L_p2_iou", "loss", P2, "mixed", "iou", why="plain IoU regression"),
    arm("L_p2_giou", "loss", P2, "mixed", "giou", why="GIoU"),
    arm("L_p2_diou", "loss", P2, "mixed", "diou", why="DIoU"),
    arm("L_p2_wiou3", "loss", P2, "mixed", "wiou_v3", why="official WIoU v3 (with the moving-average focusing term)"),

    # ---------------- C7 / D4 : M-domain-only training ----------------------
    arm("M_base_ciou", "monly", BASE3, "M", "ciou", why="M-only, control"),
    arm("M_base_custom", "monly", BASE3, "M", "custom", why="M-only, custom term"),
    arm("M_p2_ciou", "monly", P2, "M", "ciou", why="M-only, P2 + CIoU (param-matched)"),
    arm("M_p2_custom", "monly", P2, "M", "custom", why="M-only, DP-YOLO (the 38 % row)"),

    # ---------------- D9 : assigner / loss coupling -------------------------
    arm("A_p2_custom_legacy", "assigner", P2, "mixed", "custom", seeds=(0,),
        assigner="legacy", why="custom term + assigner that consumes the same WIoU score (shipped behaviour)"),
    arm("A_p2_ciou_legacy", "assigner", P2, "mixed", "ciou", seeds=(0,),
        assigner="legacy", why="CIoU regression + WIoU-based assigner (isolates the coupling)"),

    # ---------------- D3 : tiling stride ------------------------------------
    arm("T_ov0", "tiling", P2, "ov0", "custom", seeds=(0,),
        why="0% nominal overlap training tiles, 20% test tiles (fixed test set)"),
    arm("T_ov30", "tiling", P2, "ov30", "custom", seeds=(0,),
        why="30% nominal overlap training tiles, 20% test tiles (fixed test set)"),

    # ---------------- supplementary: other training domains ------------------
    arm("S_p2_custom", "domain", P2, "S", "custom", seeds=(0, 1, 2),
        why="S-only training, evaluated on M_test (cross-domain, 3 seeds)"),
]

GROUPS = sorted({a["group"] for a in ARMS})

# Budgeted plans. A full 300-epoch run is ~7-8 GPU-hours on one RTX 4090, so the
# tiers are ordered by how much reviewer ground they cover per GPU-hour.
TIERS = {
    1: [("factorial", [0, 1, 2])],
    2: [("factorial", [0, 1, 2]), ("loss", [0])],
    3: [("factorial", [0, 1, 2]), ("loss", [0]), ("monly", [0, 1, 2]), ("assigner", [0])],
    4: [("factorial", [0, 1, 2]), ("loss", [0, 1, 2]), ("monly", [0, 1, 2]),
        ("assigner", [0]), ("tiling", [0]), ("domain", [0, 1, 2])],
}
PRIORITY = {"factorial": 1, "loss": 2, "monly": 3, "assigner": 4, "tiling": 5, "domain": 6}


def expand(selected, seeds_override, epochs, device, data_ready, seeds_by_group=None):
    specs = []
    for a in ARMS:
        if a["group"] not in selected:
            continue
        if a.get("data_key") in ("ov0", "ov30") and not data_ready.get(a["data_key"], False):
            print(f"  ! skip {a['run_id']}: {a['data_key']} dataset not generated yet "
                  f"(run: python tiling_sensitivity.py --generate 1024)")
            continue
        seeds = a["seeds"]
        if seeds_by_group and a["group"] in seeds_by_group and a["seeds"] == [0, 1, 2]:
            seeds = seeds_by_group[a["group"]]
        elif seeds_override and a["seeds"] == [0, 1, 2]:
            seeds = seeds_override
        for s in seeds:
            rid = f"{a['run_id']}_s{s}"
            specs.append(dict(run_id=rid, arm=a["run_id"], group=a["group"], model=a["model"],
                              data=a["data"], data_key=a["data_key"], loss=a["loss"],
                              assigner=a["assigner"], seed=s, epochs=epochs, device=device,
                              why=a["why"], eval_protocols=a["eval_protocols"]))
    return specs


def estimate(spec):
    n = TRAIN_IMAGES.get(spec["data_key"], 14440)
    factor = 1.0 if spec["model"] == BASE3 else 1.08
    spe = SEC_PER_EPOCH_REF * factor * (n / TRAIN_IMAGES_REF)
    # ultralytics stops as soon as patience is exhausted; empirically runs stop
    # between 40% and 100% of the budget. Use 0.75 as the planning value.
    return spe * spec["epochs"] * 0.75


def result_path(run_id):
    return os.path.join(RUNS, run_id + ".json")


def status_of(run_id):
    p = result_path(run_id)
    if not os.path.exists(p):
        return "pending"
    try:
        return json.load(open(p)).get("status", "unknown")
    except Exception:
        return "corrupt"


def data_ready():
    return {"ov0": os.path.isdir("/root/autodl-tmp/M_domain_ov0/images/train"),
            "ov30": os.path.isdir("/root/autodl-tmp/M_domain_ov30/images/train")}


def write_summary(specs):
    import csv

    def r4(v, nd=4):
        """round() that tolerates None -- missing classes are emitted as None."""
        return None if v is None else round(v, nd)

    rows = []
    for s in specs:
        p = result_path(s["run_id"])
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        if r.get("status") != "ok":
            continue
        ev = r.get("eval", {}).get("protocols", {})
        row = dict(run_id=s["run_id"], arm=s["arm"], group=s["group"], loss=s["loss"],
                   assigner=s["assigner"], seed=s["seed"], data_key=s["data_key"],
                   params_M=r4((r.get("model_params") or 0) / 1e6, 3),
                   epochs=r.get("epochs_completed"),
                   minutes=r4((r.get("wall_seconds") or 0) / 60, 1),
                   box_loss_min=r.get("train_box_loss_min"),
                   box_loss_neg_epochs=r.get("train_box_loss_negative_epochs"))
        for proto in ("M_test", "S_test", "Mixed_test"):
            d = ev.get(proto)
            if not d:
                continue
            tag = proto.replace("_test", "")
            row[f"{tag}_mAP50_3cls"] = r4(d["mAP50_disease3"])
            row[f"{tag}_mAP50-95_3cls"] = r4(d["mAP50-95_disease3"])
            row[f"{tag}_mAP50_naive4"] = r4(d["mAP50_4cls_naive"])
            for c, short in (("Leaf spot", "LS"), ("Leaf scorch", "LSc"),
                             ("Rust", "Rust"), ("Healthy", "Healthy")):
                row[f"{tag}_AP50_{short}"] = r4(d["per_class"][c]["AP50"]) if c in d["per_class"] else None
        rows.append(row)
    if not rows:
        print("\nno finished runs yet")
        return
    keys = sorted({k for r in rows for k in r})
    order = ["run_id", "arm", "group", "loss", "assigner", "seed", "data_key", "params_M",
             "epochs", "minutes", "box_loss_min", "box_loss_neg_epochs"]
    keys = order + [k for k in keys if k not in order]
    path = os.path.join(RESULTS, "summary_runs.csv")
    os.makedirs(RESULTS, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsummary -> {path}  ({len(rows)} runs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=["factorial", "loss", "monly", "assigner"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", default="", help="override seeds, e.g. 0,1,2")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="0")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun arms that already finished")
    ap.add_argument("--only", default="", help="substring filter on run_id")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--tier", type=int, default=0, choices=[0, 1, 2, 3, 4],
                    help="use a budgeted plan instead of --groups (see TIERS in the source)")
    args = ap.parse_args()

    if args.list:
        print(f"{'arm':24s} {'group':10s} {'model':38s} {'data':6s} {'loss':9s} {'assigner':8s} seeds")
        for a in ARMS:
            print(f"{a['run_id']:24s} {a['group']:10s} {os.path.basename(a['model']):38s} "
                  f"{a['data_key']:6s} {a['loss']:9s} {a['assigner']:8s} {a['seeds']}")
        print("\n", " | ".join(GROUPS))
        return

    if args.summary:
        # BUGFIX: --summary used to fall through to the training path, which
        # silently expanded and launched the whole matrix. It must only report.
        write_summary(expand(GROUPS, None, args.epochs, args.device, data_ready()))
        return

    seeds_by_group = None
    if args.tier:
        plan = TIERS[args.tier]
        groups = [g for g, _ in plan]
        seeds_by_group = {g: s for g, s in plan}
        print(f"tier {args.tier}: " + ", ".join(f"{g}{s}" for g, s in plan))
    else:
        groups = GROUPS if args.all else args.groups
    seeds_override = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    specs = expand(groups, seeds_override, args.epochs, args.device, data_ready(), seeds_by_group)
    if args.only:
        pats = [x for x in args.only.split(",") if x]
        specs = [s for s in specs if any(p in s["run_id"] for p in pats)]

    os.makedirs(SPECS, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)

    total = estimate_sum = 0.0
    plan = []
    for s in specs:
        st = status_of(s["run_id"])
        est = estimate(s)
        todo = (st != "ok") or args.force
        plan.append((s, st, est, todo))
        if todo:
            total += 1
            estimate_sum += est

    print(f"{len(specs)} run(s) selected, {int(total)} to execute")
    print(f"estimated GPU time: {estimate_sum/3600:.1f} h  "
          f"(planning value: 75% of the epoch budget, {SEC_PER_EPOCH_REF:.0f} s/epoch at "
          f"{int(TRAIN_IMAGES_REF)} images, 640 px, batch 16)")
    for s, st, est, todo in plan:
        flag = "RUN " if todo else "skip"
        print(f"  [{flag}] {s['run_id']:34s} est {est/3600:5.2f} h  status={st}")

    if args.dry_run:
        for s, st, est, todo in plan:
            if todo:
                spec_path = os.path.join(SPECS, s["run_id"] + ".json")
                print(f"\n# {s['run_id']}: {s['why']}\n"
                      f"DP_IOU_MODE={s['loss']} DP_ASSIGNER_IOU={s['assigner']} "
                      f"{PY} run_one.py {spec_path}")
        write_summary([s for s, *_ in plan])
        return

    for s, st, est, todo in plan:
        if not todo:
            continue
        spec_path = os.path.join(SPECS, s["run_id"] + ".json")
        with open(spec_path, "w") as f:
            json.dump(s, f, indent=2)
        print(f"\n=== {s['run_id']}  ({s['why']})  loss={s['loss']} assigner={s['assigner']} "
              f"seed={s['seed']} ===")
        t0 = time.time()
        subprocess.run([PY, os.path.join(HERE, "run_one.py"), spec_path], check=False)
        print(f"--- {s['run_id']} finished in {(time.time()-t0)/60:.1f} min")
        write_summary([x[0] for x in plan])

    write_summary([s for s, *_ in plan])


if __name__ == "__main__":
    main()
