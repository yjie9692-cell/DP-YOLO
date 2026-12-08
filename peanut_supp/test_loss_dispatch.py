#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- verify that the loss switch is actually exercised
inside ultralytics' own detection loss (not only in a standalone call).

The no-GPU instance of this host is capped at 0.5 CPU and 2 GiB RAM, so a real
training step cannot be run here; this drives one forward+backward through
DetectionModel.loss() at a tiny resolution instead, for every regression mode.

    python test_loss_dispatch.py
"""
import os
import sys

import torch

sys.path.insert(0, "/root/yolov12")
sys.path.insert(0, "/root/peanut_supp")

IMGSZ = 160
MODES = ["custom", "iou", "giou", "diou", "ciou", "wiou_v3"]


def make_batch(n_boxes=6):
    img = torch.rand(1, 3, IMGSZ, IMGSZ)
    bboxes = torch.tensor([[0.30, 0.30, 0.14, 0.14],
                           [0.62, 0.55, 0.10, 0.09],
                           [0.45, 0.78, 0.22, 0.16],
                           [0.20, 0.62, 0.06, 0.05],
                           [0.80, 0.25, 0.12, 0.11],
                           [0.55, 0.20, 0.05, 0.05]][:n_boxes])
    cls = torch.tensor([[0.0], [1.0], [2.0], [0.0], [1.0], [0.0]][:n_boxes])
    batch_idx = torch.zeros(n_boxes)
    return {"img": img, "bboxes": bboxes, "cls": cls, "batch_idx": batch_idx}


def run(mode, assigner):
    os.environ["DP_IOU_MODE"] = mode
    os.environ["DP_ASSIGNER_IOU"] = assigner
    import importlib
    import dp_iou
    importlib.reload(dp_iou)
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    model = YOLO("/root/yolov12/ablation_configs/yolov12m_p2.yaml").model
    model.args = get_cfg()   # the trainer normally does this
    model.train()
    batch = make_batch()
    out = model(batch)
    losses = list(out) if isinstance(out, (list, tuple)) else [out]
    total = sum(t.sum() for t in losses)
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    gnorm = float(sum(float(g.pow(2).sum()) for g in grads) ** 0.5)
    scalars = [float(t.detach().sum()) for t in losses]
    return scalars, gnorm


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    print(f"{'mode':9s} {'assigner':9s} {'total':>10s} {'box':>10s} {'cls':>10s} {'dfl':>10s} {'|grad|':>10s}")
    ok = True
    for mode in MODES:
        for assigner in ("ciou", "legacy") if mode in ("custom", "ciou") else ("ciou",):
            try:
                members, gnorm = run(mode, assigner)
            except Exception as exc:
                print(f"{mode:9s} {assigner:9s} FAILED {type(exc).__name__}: {exc}")
                ok = False
                continue
            m = list(members) + [float("nan")] * (3 - len(members))
            finite = all(x == x and abs(x) < 1e6 for x in members)
            print(f"{mode:9s} {assigner:9s} {sum(members):10.4f} {m[0]:10.4f} {m[1]:10.4f} {m[2]:10.4f} {gnorm:10.3f}"
                  + ("" if finite else "  <-- NON-FINITE"))
            ok = ok and finite and gnorm > 0
    print("\ndispatch OK" if ok else "\nPROBLEM: check the modes above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
