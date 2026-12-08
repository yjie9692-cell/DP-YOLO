#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- execute ONE experiment spec (train + evaluate).

Called by run_matrix.py in a fresh interpreter so that the DP_IOU_MODE /
DP_ASSIGNER_IOU switches cannot leak between runs.

    python run_one.py /root/peanut_supp/results/specs/<run_id>.json
"""
import json
import os
import sys
import time

sys.path.insert(0, "/root/peanut_supp")

SPEC = json.load(open(sys.argv[1]))

# --- switches must be in the environment before ultralytics is imported ------
os.environ["DP_IOU_MODE"] = SPEC["loss"]
os.environ["DP_ASSIGNER_IOU"] = SPEC.get("assigner", "ciou")
os.environ.setdefault("YOLO_VERBOSE", "true")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import dpeval  # noqa: E402

RUN_ID = SPEC["run_id"]
OUT_JSON = os.path.join("/root/peanut_supp/results/runs", RUN_ID + ".json")


def git_rev():
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", "/root/yolov12", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    rec = {"run_id": RUN_ID, "spec": SPEC, "status": "running",
           "git_commit": git_rev(), "ultralytics": ultralytics.__version__,
           "torch": torch.__version__,
           "env": {"DP_IOU_MODE": os.environ["DP_IOU_MODE"],
                   "DP_ASSIGNER_IOU": os.environ["DP_ASSIGNER_IOU"]},
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    # Protocol MUST match the already-published ablation runs
    # (Peanut_Ablation_Study/Exp1_Baseline, Exp3_P2), otherwise the new 2x2
    # factorial cannot be anchored to the 82.3 % headline number:
    #   optimizer='auto', cos_lr=False, lr0=0.01, no pretrained init.
    # NOTE: pretrained is deliberately False. For a .yaml model ultralytics
    # passes weights to the trainer only when YOLO.ckpt is truthy (model.py
    # line ~802), which is never the case for a yaml config - so the old runs
    # were trained from scratch even though args.yaml says pretrained: true.
    # Setting it explicitly keeps the record honest.
    train_args = dict(
        data=SPEC["data"],
        epochs=SPEC.get("epochs", 300),
        batch=SPEC.get("batch", 16),
        imgsz=SPEC.get("imgsz", 640),
        optimizer=SPEC.get("optimizer", "auto"),
        lr0=SPEC.get("lr0", 0.01),
        lrf=SPEC.get("lrf", 0.01),
        momentum=SPEC.get("momentum", 0.937),
        weight_decay=SPEC.get("weight_decay", 0.0005),
        warmup_epochs=SPEC.get("warmup_epochs", 3.0),
        cos_lr=SPEC.get("cos_lr", False),
        close_mosaic=SPEC.get("close_mosaic", 10),
        amp=SPEC.get("amp", True),
        workers=SPEC.get("workers", 8),
        patience=SPEC.get("patience", 50),
        seed=SPEC["seed"],
        deterministic=True,
        pretrained=SPEC.get("pretrained", False),
        project=SPEC.get("project", "/root/peanut_supp/runs"),
        name=RUN_ID,
        exist_ok=True,
        verbose=True,
        plots=False,
        val=True,
        save_period=-1,
        device=SPEC.get("device", "0"),
    )

    rec["protocol"] = {k: train_args[k] for k in
                       ("optimizer", "lr0", "lrf", "momentum", "weight_decay",
                        "cos_lr", "epochs", "batch", "imgsz", "patience", "pretrained")}

    try:
        model = YOLO(SPEC["model"])
        n_par = sum(p.numel() for p in model.model.parameters())
        rec["model_params"] = n_par
        rec["model_stride"] = model.model.stride.tolist()
        try:
            import copy
            import thop
            macs, _ = thop.profile(copy.deepcopy(model.model).eval(),
                                   inputs=(torch.zeros(1, 3, train_args["imgsz"], train_args["imgsz"]),),
                                   verbose=False)
            rec["model_gflops"] = round(2 * float(macs) / 1e9, 1)
        except Exception:
            rec["model_gflops"] = None
        model.train(**train_args)
        best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
        rec["best_weights"] = best
        rec["epochs_completed"] = int(model.trainer.epoch + 1)
        rec["train_seconds"] = round(time.time() - t0, 1)

        # loss-pathology check: the shipped custom term can return a negative
        # quality score, which makes (1 - score) > 1 and lets box loss go negative.
        csv = os.path.join(str(model.trainer.save_dir), "results.csv")
        if os.path.exists(csv):
            rows = [l.strip().split(",") for l in open(csv).read().strip().splitlines()]
            hdr, body = rows[0], rows[1:]
            try:
                bi = hdr.index("train/box_loss")
                box_losses = [float(r[bi]) for r in body if r[bi] not in ("", "nan")]
                if box_losses:
                    rec["train_box_loss_min"] = min(box_losses)
                    rec["train_box_loss_final"] = box_losses[-1]
                    rec["train_box_loss_negative_epochs"] = sum(1 for v in box_losses if v < 0)
                    rec["train_box_loss_pathology"] = rec["train_box_loss_negative_epochs"] > 0
            except (ValueError, IndexError):
                pass
            try:
                mi = hdr.index("metrics/mAP50(B)")
                m50 = [float(r[mi]) for r in body if r[mi] not in ("", "nan")]
                rec["val_mAP50_best_epoch"] = max(m50) if m50 else None
            except (ValueError, IndexError):
                pass

        ev = dpeval.evaluate(best, protocols=SPEC.get("eval_protocols", ["M_test", "S_test", "Mixed_test"]),
                             imgsz=train_args["imgsz"], batch=train_args["batch"],
                             device=train_args["device"])
        rec["eval"] = ev
        rec["status"] = "ok"
    except Exception as exc:  # keep the batch running even if one arm fails
        import traceback
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    finally:
        rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        rec["wall_seconds"] = round(time.time() - t0, 1)
        with open(OUT_JSON, "w") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        print(f"[{RUN_ID}] {rec['status']} in {rec['wall_seconds']}s -> {OUT_JSON}")
        if rec.get("eval"):
            for p in rec["eval"]["protocols"]:
                print("   ", dpeval.summary_line(rec["eval"], p))


if __name__ == "__main__":
    main()
