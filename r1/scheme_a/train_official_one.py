"""Train one official baseline (YOLO11m or official YOLOv12m) under the EXACT DP-YOLO 300-epoch protocol,
then automatically run 3-protocol dpeval (M_test/S_test/Mixed_test) + whole-image eval (@819 & @922).

Protocol matches F_base_ciou_s0/args.yaml bit-for-bit:
  epochs=300, patience=50, batch=16, imgsz=640, pretrained=False, optimizer='auto' (-> SGD lr=0.01, mom=0.9),
  seed=0, deterministic=True, cos_lr=False, close_mosaic=10, amp=True, workers=8,
  lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, box=7.5, cls=0.5, dfl=1.5,
  DP_IOU_MODE=ciou, DP_ASSIGNER_IOU=ciou.
"""
import argparse
import os
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/root/yolov12/data_Mixed.yaml")
    ap.add_argument("--project", default="/root/peanut_supp/runs")
    ap.add_argument("--device", default="0")
    ap.add_argument("--eval-out-dir", default="/root/peanut_supp/r1/scheme_a")
    args = ap.parse_args()

    # Enforce identical loss & assigner switches BEFORE importing ultralytics
    os.environ["DP_IOU_MODE"] = "ciou"
    os.environ["DP_ASSIGNER_IOU"] = "ciou"

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(args.cfg)
    model.train(
        data=args.data,
        epochs=300,
        patience=50,
        batch=16,
        imgsz=640,
        device=args.device,
        workers=8,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=False,
        optimizer="auto",
        seed=args.seed,
        deterministic=True,
        cos_lr=False,
        close_mosaic=10,
        amp=True,
        plots=False,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    elapsed_h = (time.time() - t0) / 3600.0
    best_pt = os.path.join(args.project, args.name, "weights", "best.pt")
    print(f"[{args.name}] Training finished in {elapsed_h:.2f} h. best.pt = {best_pt}")
    assert os.path.exists(best_pt), f"Missing best.pt: {best_pt}"

    os.makedirs(args.eval_out_dir, exist_ok=True)
    py = sys.executable

    # 1) 3-protocol Ultralytics dpeval (exact Table 4/5 protocol)
    eval_proto = "/root/peanut_supp/eval_protocol.py"
    if os.path.exists(eval_proto):
        cmd1 = [
            py, eval_proto,
            "--weights", best_pt,
            "--protocols", "M_test", "S_test", "Mixed_test",
            "--device", args.device,
            "--out", os.path.join(args.eval_out_dir, f"{args.name}_eval.json"),
        ]
        print("Running:", " ".join(cmd1))
        rc = subprocess.call(cmd1)
        if rc != 0:
            # Fallback without --out flag if eval_protocol.py prints to stdout / default path
            cmd1_fb = [py, eval_proto, "--weights", best_pt, "--protocols", "M_test", "S_test", "Mixed_test", "--device", args.device]
            with open(os.path.join(args.eval_out_dir, f"{args.name}_dpeval.log"), "w", encoding="utf-8") as lf:
                subprocess.call(cmd1_fb, stdout=lf, stderr=subprocess.STDOUT)

    # 2) Whole-image merged evaluation at stride 819 & 922 (604-box GT, exact Table 8 protocol)
    eval_full = "/root/peanut_supp/r1/eval_fullimage.py"
    if os.path.exists(eval_full):
        for stride in (819, 922):
            cmd2 = [
                py, eval_full,
                "--weights", best_pt,
                "--src-images", "/root/peanut_supp/r1/src_test/images",
                "--src-labels", "/root/peanut_supp/r1/src_test/labels",
                "--stride", str(stride),
                "--classes", "0", "1", "2",
                "--tag", args.name,
                "--out", os.path.join(args.eval_out_dir, f"fullimage_{args.name}.csv"),
            ]
            print("Running:", " ".join(cmd2))
            subprocess.call(cmd2)

    print(f"[{args.name}] ALL TRAINING & EVALUATIONS COMPLETE.")


if __name__ == "__main__":
    main()
