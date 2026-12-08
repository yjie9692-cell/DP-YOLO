# DP-YOLO: Complementary Dual-Domain Supervised Learning for Detecting Multi-Scale Peanut Leaf Lesions in Complex Field Scenes

Official code, configurations, evaluation scripts, experimental logs, and trained checkpoints supporting our *Frontiers in Plant Science* manuscript:

> **DP-YOLO: Complementary dual-domain supervised learning for detecting multi-scale peanut leaf lesions in complex field scenes**

---

## Overview

DP-YOLO is a customized three-level convolutional object detector (`P3–P5`; **13.183 M** fused parameters, **32.18 GFLOPs**, **25.56 MB** checkpoint) derived from Ultralytics `8.3.63` (commit `03bfd887`) and trained from scratch under complementary dual-domain supervision combining clean single-leaf (`S`-domain) and field canopy-scale (`M`-domain) imagery.

Under a unified 300-epoch from-scratch protocol (`640 × 640`, batch size `16`, `pretrained=False`, `optimizer=auto → SGD lr=0.01, momentum=0.9`, linear LR decay, decoupled CIoU `TaskAlignedAssigner`):

| Model | Loss | Seeds (`n`) | `M_test` mAP@50 (%) | `M_test` mAP@50–95 (%) | `Mixed_test` 3-disease mAP@50 (%) | Params (M) | GFLOPs | Real-Tile Speed (tiles/s, RTX 4090, `conf=0.25`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DP-YOLO (default)** | **CIoU** | 3 | **89.16 ± 0.62** | **74.86 ± 1.11** | **86.11 ± 0.50** | **13.183** | **32.18** | **111.4** |
| DP-YOLO (optional) | Custom `L_W` | 3 | 89.08 ± 0.15 | 74.22 ± 0.52 | 86.10 ± 0.28 | 13.183 | 32.18 | 111.4 |
| DP-YOLO + P2 | CIoU | 2 | 87.56 ± 1.07 | 74.16 ± 0.90 | 85.44 ± 0.42 | 13.465 | 44.49 | 87.1 |
| DP-YOLO + P2 | Custom `L_W` | 2 | 88.00 ± 0.10 | 73.24 ± 0.23 | 85.75 ± 0.08 | 13.465 | 44.49 | 87.1 |
| Official YOLO11m | CIoU | 1 | 83.02 | 66.99 | 80.50 | 20.033 | 67.66 | 100.1 |
| Official YOLOv12m | CIoU | 1 | 80.69 | 59.88 | 77.87 | 20.108 | 67.13 | 82.7 |

All canopy (`M_test`) metrics report the strict three-disease unweighted mean across *Leaf spot*, *Leaf scorch*, and *Rust* (excluding *Healthy*, which has no ground-truth annotations in `M_test`).

---

## Repository Structure

```text
.
├── configs/
│   ├── ablation_configs/        # Architecture YAMLs (three-level DP-YOLO, P2 ablation, etc.)
│   ├── data_M.yaml              # Canopy-only dataset split config
│   ├── data_Mixed.yaml          # Dual-domain pooled dataset split config
│   └── data_S.yaml              # Single-leaf dataset split config
├── ultralytics_utils/
│   ├── dp_iou.py                # Custom loss L_W and CIoU/DIoU/GIoU/WIoU-v3 runtime dispatcher
│   ├── loss.py                  # Patched Ultralytics v8DetectionLoss
│   └── tal.py                   # Patched TaskAlignedAssigner (decoupled CIoU assignment)
├── peanut_supp/
│   ├── apply_patches.py         # Reversible patch installer for Ultralytics 8.3.63
│   ├── backup/                  # Original pre-patch Ultralytics loss.py and tal.py
│   ├── runs/                    # Exact args.yaml for all 17 completed training runs
│   ├── results/                 # Per-run JSON/CSV/MD metrics, seed summaries, annotation stats
│   ├── RUNBOOK.md               # Complete experimental execution protocol
│   └── *.py / *.sh              # Training, evaluation, tiling, timing, and visualization scripts
├── r1/
│   ├── audit_out/               # Source-level M/S split manifests and integrity audit reports
│   ├── plant_prot_verify/       # Independent RTX 4090 real-tile/whole-photo timing & M_val stride check
│   ├── scheme_a/                # Official YOLO11m & YOLOv12m identical-protocol retraining scripts/results
│   ├── results/                 # Size-stratified COCO AP, whole-image stride CSVs, run manifest
│   └── *.py / *.sh              # Figure 12/13, full-image merging, and COCO size-stratified scripts
├── README.txt                   # Verbatim archive manifest accompanying the release package
└── SHA256SUMS.txt               # SHA-256 checksums for all release archives
```

---

## Trained Checkpoints & Release Archives (`v1.0.0`)

Because trained checkpoints exceed Git's 100 MB per-file limit, all **17 trained `best.pt` weights** and the complete verified release archives are hosted under **[Releases (`v1.0.0`)](https://github.com/yjie9692-cell/DP-YOLO/releases/tag/v1.0.0)**:

| File | Size | SHA-256 | Contents |
| :--- | :---: | :--- | :--- |
| `DP-YOLO_code_configs_results.tar.gz` | 221.1 KB (`226,457` B) | `f5de745f03039b517937cd61ac8441fa63babb5cefb27dc58528b4c00377dce3` | Complete source code, patches, YAMLs, scripts, logs, and results (165 entries) |
| `DP-YOLO_weights.tar.gz` | 428.4 MB (`449,243,274` B) | `74047f09882fbb8eff28e04b1fcf4d17e83a29cda4fbc00e14a43a5ad15b960c` | All 17 trained `best.pt` checkpoints (3-seed default DP-YOLO CIoU & custom, 2-seed P2 variants, official YOLO11m & YOLOv12m baselines, GIoU/DIoU/WIoU-v3 ablations, and M-only controls) |
| `README.txt` | 1,477 B | `4424abc7dc93402fb57cb0edd1572ed2d911de10f0e28b6ec3d849954a5f9ae2` | Release package manifest |
| `SHA256SUMS.txt` | — | — | Checksum verification file (`sha256sum -c SHA256SUMS.txt`) |

---

## Environment & Reproduction

- **Software**: Python 3.10+, PyTorch `2.2.2+cu121`, CUDA `12.1`, Ultralytics `8.3.63` (commit `03bfd887`)
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB)
- **Patching Ultralytics**:
  ```bash
  python peanut_supp/apply_patches.py
  ```
- **Loss & Assigner Selection**:
  - Positive-sample assignment in `TaskAlignedAssigner` is fixed to standard CIoU (`DP_ASSIGNER_IOU=ciou`).
  - Regression loss is selected at runtime via `DP_LOSS_TYPE` (`ciou`, `custom`, `diou`, `giou`, `wiou3`).
- See [`peanut_supp/RUNBOOK.md`](peanut_supp/RUNBOOK.md) for the exact step-by-step training, evaluation, whole-image merging, and RTX 4090 timing commands.

---

## Dataset Availability

The full annotated image datasets (`PeanutSpot-Bench`, 2.8 GB; `Peanut_YOLO_Ready`, 14 GB) exceed standard repository archive limits and are not bundled here. In accordance with the manuscript's *Data availability statement*, the annotated datasets and source images are available from the corresponding author upon reasonable request under a data-use agreement. Source-image split manifests (`r1/audit_out/M_split_manifest.csv`, `r1/audit_out/S_split_manifest.csv`) and complete annotation scale statistics (`peanut_supp/results/annotation_stats.json`) are included directly in this repository.
