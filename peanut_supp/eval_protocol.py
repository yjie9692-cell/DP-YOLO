#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- re-evaluate existing checkpoints under the
corrected class protocol (item C2).

For each checkpoint it reports, per class, AP50 / AP50-95 / P / R on
  M_test      canopy tiles             (three disease classes have ground truth, Healthy does not)
  S_test      single-leaf images       (all four classes)
  Mixed_test  tiles + single leaf      (all four classes)
and then the two aggregation conventions side by side:
  * mAP50 3-cls   : mean over the three disease classes (what the paper should report for Mixed->M)
  * mAP50 naive4  : mean over four classes as returned by the framework

    python eval_protocol.py --weights a.pt b.pt --device cpu --tag cpu
    python eval_protocol.py --weights /root/yolov12/Peanut_Ablation_Study/Exp3_P2/weights/best.pt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/root/peanut_supp")
import dpeval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--protocols", nargs="*", default=["M_test", "S_test", "Mixed_test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="/root/peanut_supp/results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    all_ev = []
    for w in args.weights:
        if not os.path.exists(w):
            print("missing:", w)
            continue
        print(f"\n### {w}")
        ev = dpeval.evaluate(w, protocols=tuple(args.protocols), imgsz=args.imgsz,
                             batch=args.batch, device=args.device, plots=args.plot)
        all_ev.append(ev)
        name = os.path.basename(os.path.dirname(os.path.dirname(w)))
        fn = os.path.join(args.out, f"eval_{name}{('_' + args.tag) if args.tag else ''}.json")
        dpeval.dump(ev, fn)
        print("saved", fn)
        for p, d in ev["protocols"].items():
            print(f"  {p:11s} gt={d['gt_instances']} idx={d['ap_class_index']} "
                  f"| AP50 per class " + ", ".join(f"{k}={dpeval._f4(v['AP50'])}"
                                                  for k, v in d["per_class"].items()) +
                  f" | 3cls={dpeval._f4(d['mAP50_disease3'])} "
                  f"3cls95={dpeval._f4(d['mAP50-95_disease3'])} "
                  f"naive4={dpeval._f4(d['mAP50_4cls_naive'])}")

    for proto in args.protocols:
        print(f"\n=== {proto} ===")
        print(dpeval.table_md(all_ev, protocol=proto))
    with open(os.path.join(args.out, f"eval_combined{('_' + args.tag) if args.tag else ''}.json"), "w") as f:
        json.dump(all_ev, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
