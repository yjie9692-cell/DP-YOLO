DP-YOLO public release package (for reviewer C8 - reproducibility)
Generated: 2026-12-09
Manuscript: DP-YOLO (Frontiers submission)

This package contains:
  [1] DP-YOLO_code_configs_results.tar.gz
      - Custom loss implementation (dp_iou.py) and the reversible patch script
        (apply_patches.py) that injects it into ultralytics loss.py / tal.py
      - Backup of the original ultralytics loss.py / tal.py (pre-patch)
      - Model architecture YAMLs (ablation_configs/*.yaml) and data YAMLs
        (data_M.yaml, data_Mixed.yaml, data_S.yaml)
      - The patched ultralytics/utils/{dp_iou,loss,tal}.py used at training time
      - All training/evaluation/analysis scripts (peanut_supp/*.py, *.sh;
        peanut_supp/r1/*.py, *.sh and their results/audit outputs)
      - Per-run training configs (args.yaml) and run result JSON/CSV/MD
      - RUNBOOK.md documenting the full experiment protocol
      - plant_prot_verify scripts (independent M_val stride + timing checks)
  [2] DP-YOLO_weights.tar.gz
      - best.pt weights for every training run (seeds 0/1/2, baselines,
        loss ablations: GIoU/DIoU/WIoU-v3/CIoU/custom, P2 variants, M-only)

Paths inside each tarball preserve the original directory structure relative to
github-style roots: peanut_supp/, r1/, ultralytics_utils/, configs/ and runs/.

The annotated datasets (PeanutSpot-Bench, Peanut_YOLO_Ready) are NOT included
here due to size; they can be provided separately under a data-use agreement.
