"""Extract the exact official 3-level YOLOv12m yaml from yolov12m.pt and preflight-check YOLO11m & YOLOv12m.

Why extract from yolov12m.pt?
The repo's ultralytics/cfg/models/v12/yolov12.yaml was modified into a 27.49 M 4-level P2 config,
whereas /root/yolov12/yolov12m.pt holds the authentic official 3-level YOLOv12m (20.17 M fused,
67.45 GFLOPs, stride [8, 16, 32]). Extracting ckpt['model'].yaml guarantees we train the genuine
official YOLOv12m architecture from scratch (pretrained=False) under the identical 300-epoch protocol.
"""
import argparse
import json
import os
import torch
import yaml
from ultralytics import YOLO


def check_model(name, cfg_path):
    m = YOLO(cfg_path)
    nn_m = m.model.eval()
    params_m = sum(p.numel() for p in nn_m.parameters()) / 1e6
    strides = [int(x) for x in nn_m.stride.tolist()]
    with torch.no_grad():
        out = nn_m(torch.zeros(1, 3, 640, 640))
    print(f"[OK] {name:10s} | cfg={cfg_path} | params={params_m:.3f} M | strides={strides}")
    assert strides == [8, 16, 32], f"Expected 3-level [8,16,32], got {strides}"
    assert 19.0 < params_m < 21.5, f"Unexpected param count {params_m:.3f}M (check yaml!)"
    return params_m, strides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v12-pt", default="/root/yolov12/yolov12m.pt")
    ap.add_argument("--out-dir", default="/root/peanut_supp/r1/scheme_a")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ["DP_IOU_MODE"] = "ciou"
    os.environ["DP_ASSIGNER_IOU"] = "ciou"

    # 1) Extract authentic official YOLOv12m yaml from yolov12m.pt
    ckpt = torch.load(args.v12_pt, map_location="cpu", weights_only=False)
    model_obj = ckpt.get("ema") or ckpt.get("model")
    cfg = dict(model_obj.yaml)
    cfg["nc"] = 4
    # Ensure scale 'm' is preserved cleanly (remove stale yaml_file path if present)
    cfg.pop("yaml_file", None)
    v12_yaml = os.path.join(args.out_dir, "official_yolov12m.yaml")
    with open(v12_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Extracted official YOLOv12m config -> {v12_yaml}")

    # 2) Preflight instantiate + CPU dummy forward on BOTH models
    check_model("YOLO11m", "yolo11m.yaml")
    check_model("YOLOv12m", v12_yaml)

    # 3) Also save spec metadata for traceability
    for rid, cfg_p, why in [
        ("B_v11m_ciou_s0", "yolo11m.yaml", "Official YOLO11m baseline (3-level, CIoU, scratch, 300 ep)"),
        ("B_v12m_ciou_s0", v12_yaml, "Official YOLOv12m baseline extracted from yolov12m.pt (3-level, CIoU, scratch, 300 ep)"),
    ]:
        spec = {
            "run_id": rid,
            "arm": rid.rsplit("_s", 1)[0],
            "group": "official_baseline",
            "model": cfg_p,
            "data": "/root/yolov12/data_Mixed.yaml",
            "data_key": "mixed",
            "loss": "ciou",
            "assigner": "ciou",
            "seed": 0,
            "epochs": 300,
            "device": "0",
            "why": why,
            "eval_protocols": ["M_test", "S_test", "Mixed_test"],
        }
        sp = os.path.join(args.out_dir, f"{rid}.json")
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
    print("PREFLIGHT PASSED for both YOLO11m and official YOLOv12m.")


if __name__ == "__main__":
    main()
