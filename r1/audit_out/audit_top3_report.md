# Top-3 Forensic Audit Report

## 1. Weight Identity Audit (direct torch.load on best.pt)

| run_id | exists | sha256[:16] | yaml | Detect stride | params (M) | train_args.model | train_args.data |
|---|---|---|---|---|---:|---|---|
| F_base_ciou_s0 | YES | `0c9c93a7e3bd32b8` | `yolov12m_baseline.yaml` | `[8, 16, 32]` | 13.200 | `ablation_configs/yolov12m_baseline.yaml` | `data_Mixed.yaml` |
| F_base_custom_s0 | YES | `96e8ef59c35a323e` | `yolov12m_baseline.yaml` | `[8, 16, 32]` | 13.200 | `ablation_configs/yolov12m_baseline.yaml` | `data_Mixed.yaml` |
| F_p2_ciou_s0 | YES | `72cb8de6ef63e085` | `yolov12m_p2.yaml` | `[4, 8, 16, 32]` | 13.483 | `ablation_configs/yolov12m_p2.yaml` | `data_Mixed.yaml` |
| F_p2_custom_s0 | YES | `4217d9e85f1d001f` | `yolov12m_p2.yaml` | `[4, 8, 16, 32]` | 13.483 | `ablation_configs/yolov12m_p2.yaml` | `data_Mixed.yaml` |
| M_p2_ciou_s0 | YES | `c2d82755b97f3030` | `yolov12m_p2.yaml` | `[4, 8, 16, 32]` | 13.483 | `ablation_configs/yolov12m_p2.yaml` | `data_M.yaml` |
| M_base_ciou | NO | - | - | - | - | - | - |

## 2. Source-Image Split & Leakage Audit

- **M-domain tiles**: train=13440, val=1584, test=1776
- **M-domain unique source stems**: train=560, val=66, test=74, total=700
- **M-domain pairwise overlaps**: train∩val=0, train∩test=0, val∩test=0
- **M-domain filename suffix patterns (top 10)**: `{'field_nanning_20250412_01': 700}`
- **S-domain files**: train=1000, val=43, test=44
- **S-domain stripped base stems**: train=1000, val=43, test=44
- **S-domain pairwise overlaps (base stems)**: train∩val=0, train∩test=0, val∩test=0

## 3. Whole-Image Source-Test GT Audit

- Label files: 74 (empty: 0)
- Class counts: `{0: 436, 1: 142, 2: 26}`, total = **604** (expected: `{0: 436, 1: 142, 2: 26}`, total = 604)