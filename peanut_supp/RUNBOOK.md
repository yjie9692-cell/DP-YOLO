# DP-YOLO 补充实验 —— 服务器配置与执行手册

**主机**：`connect.nmb1.seetacloud.com:29560`（容器 `autodl-container-fe9b4e9aea-9632aaf9`）
**代码根目录**：`/root/yolov12`（ultralytics 8.3.63，commit `03bfd88`）
**补充实验目录**：`/root/peanut_supp`（本次全部新增内容都在这里，未改动原训练脚本）
**解释器**：`/root/miniconda3/envs/yolov12/bin/python`

> 当前实例处于"无卡模式"：`cpu.max = 50000 100000`（0.5 核）、`memory.max = 2 GiB`。
> 这个配置下**跑不了训练，也跑不了整集推理**（单个 640 前向约 25 s，M 测试集 1776 张需约 12 h）。
> 因此所有涉及网络的步骤都已封装成脚本，等 GPU 开启后直接执行。

---

## 1. 本轮已完成的配置

| 文件 | 对应意见 | 作用 |
|---|---|---|
| `dp_iou.py` | C5 / D2 / D9 | 把边界框回归项改成运行时开关：`DP_IOU_MODE=custom\|iou\|giou\|diou\|ciou\|wiou_v3`；分配器开关 `DP_ASSIGNER_IOU=legacy\|ciou\|iou` |
| `apply_patches.py` | C8 | 只改 `loss.py` 和 `tal.py` 两处（早返回注入），原实现完整保留，`--revert` 一键还原，`--selftest` 数值自检 |
| `dpeval.py` | C2 | 统一评估口径：按类 AP + 三类疾病均值 + "朴素四类均值"并列输出，Healthy 单独在 S 域报 |
| `run_matrix.py` / `run_one.py` | C4 / C5 / C6 / C7 | 实验矩阵调度器：单变量对照、多随机种子、断点续跑、结果汇总 CSV |
| `eval_protocol.py` | C2 / C7 | 对已有 checkpoint 重算三类口径指标 |
| `param_match.py` | C7 | 参数量 / GFLOPs 对照表与参数匹配配置生成 |
| `stats_annotations.py` | D1 / C3 | 从 LabelImg XML 统计 Table 1（已跑出真值） |
| `tiling_sensitivity.py` | D3 | 滑窗重叠率的定量分析（已跑出真值），并可生成 0% / 30% 重叠的训练集 |
| `stratify_eval.py` | D4 / D5 / D8 | 按病灶尺度、图像密度、亮度、植被比例分层算 AP；统计 Healthy 泄漏 |
| `viz_fpfn.py` | C9 | 图 12：GT + TP/FP/FN 四色叠加 |
| `eigencam_stratified.py` | C10 / D6 | 图 13：分层 EigenCAM，含失败案例，采样规则写进 manifest |
| `bench_timing.py` | C11 | 推理计时协议（batch / warmup / iters / 同步 / fp16 / 端到端切片） |
| `test_loss_dispatch.py` | C5 | 在 ultralytics 真实 `DetectionModel.loss` 里验证 6 种损失都能前向+反向 |

已验证：`apply_patches.py --selftest` 中 `custom` 模式与仓库原实现逐元素误差 2.98e-7（float32 噪声级）；
`test_loss_dispatch.py` 六种模式全部 `dispatch OK`（损失有限、梯度非零）。

---

## 2. 本轮已产出的真实结果（CPU 即可，无需 GPU）

### 2.1 Table 1：标注级统计（D1）

`results/table1_annotation_stats.md`。要点：

| 域 | 类别 | 含该类源图 | 病灶框数 | 640² 下 w×h 中位 [IQR] | 面积占比 | <32² 占比 |
|---|---|---|---|---|---|---|
| M | Leaf spot | 622 | 4850 | 95.6×95.0 [59.4, 62.5] | 2.24% | 4 (0.08%) |
| M | Leaf scorch | 388 | 1128 | 178.8×166.2 [121.2, 121.2] | 7.70% | 0 |
| M | Rust | 122 | 262 | 416.2×381.2 [222.7, 290.6] | 38.83% | 0 |
| M | Healthy | 0 | 0 | — | — | — |
| S | Leaf spot | 97 | 322 | 22.0×25.0 [10.0, 9.0] | 0.13% | 279 (86.65%) |
| S | Leaf scorch | 136 | 710 | 43.0×47.0 [24.8, 24.0] | 0.51% | 120 (16.90%) |
| S | Rust | 72 | 77 | 541×573 [99, 103] | 70.5% | 0 |
| S | Healthy | 75 | 78 | 537×536.5 [99.5, 116] | 66.3% | 0 |

（M 域 6240 个病灶框经切片后变成 14675 条标注；S 域 290 张源图 1187 个框，999 张增广图未计入。）

**需要修改稿子的三处事实**：
1. 标注单位不一致不只是 Healthy：**S 域的 Rust 也是整叶框**（中位 541×573 px），只有 Leaf spot / Leaf scorch 是病灶级（22–47 px）。C3 的表述可以比审稿人更准确。
2. **M 域在 640 输入下仅 0.06% 的框小于 32²**，中位 95.6×95.0 px。按 COCO 定义，M 域并不是"小目标"数据集；"微小病灶"的论证主要成立在 S 域。
3. M 域标注里有 1 个 `Web_Blotch` 未映射类别（700 张里的孤立异常），应在标注审计里说明。

### 2.2 切片重叠率（D3）

`results/tiling_sensitivity.md`。重建切片器后与已发布数据集**完全对齐**（16800 张、14675 条标注，逐项相等）：

| 名义重叠 | stride | 张/图 | 总切片 | 标注条数 | 重复倍数 | ≥2 张出现 | 至少一张完整 | 每张都被截断 |
|---|---|---|---|---|---|---|---|---|
| 0% | 1024 | 20 | 14000 | 11476 | 1.84× | 54.5% | 69.8% | 30.2% |
| 10% | 922 | 20 | 14000 | 12105 | 1.94× | 58.8% | 81.5% | 18.5% |
| **20%（现用）** | **819** | **24** | **16800** | **14675** | **2.35×** | **73.5%** | **88.7%** | **11.4%** |
| 30% | 717 | 30 | 21000 | 19386 | 3.11× | 88.9% | 93.6% | 6.4% |

**稿子需要修正的两点**：
- M 域不是全部 4608×3456：**159/700 张是竖幅 3456×4608**。
- 切片网格是"边缘对齐"的：最后一列 stride 只有 308 px，**边缘重叠 716/230 px（69.9%/22.5%）**，并非稿件写的均匀 205 px（20%）。写 "20% 重叠" 需要限定为内部相邻窗口。

### 2.3 参数量 / 计算量（C7）

`results/param_match.md`：

| 模型 | 参数 (M) | GFLOPs@640 |
|---|---|---|
| YOLOv8m | 25.90 | 79.3 |
| YOLO11m | 20.11 | 68.5 |
| YOLOv12m（官方预训练） | 20.20 | 68.1 |
| **DP-YOLO（P2 头）** | **13.48** | **45.0** |
| 三层基线（现用 m 尺度） | 13.20 | 32.5 |

结论：稿件里"比基线参数少"是真的（13.48 vs 20.20 M），但 **C7 要的"参数匹配基线"其实就是现成的三层基线（13.20 M）**，只差 2.1%。M-only 的 4 个 arm 已经按这个配对排进矩阵（`M_base_ciou` vs `M_p2_custom`），不需要另造模型。

---

## 3. GPU 开启后的执行顺序

先自检（30 秒）：

```bash
cd /root/peanut_supp
/root/miniconda3/envs/yolov12/bin/python apply_patches.py --check     # 应显示 patched=True
/root/miniconda3/envs/yolov12/bin/python run_matrix.py --list         # 17 个 arm
nvidia-smi
```

然后按档位推进（时间按实测 117 s/epoch @14440 图、640、bs16、4090 估算，按 75% epoch 预算折算）：

| 档位 | 内容 | 运行数 | 预估 GPU 时长 |
|---|---|---|---|
| Tier 1 | 2×2 因子实验（有/无 P2 × CIoU/custom）× 3 seed —— 直接回应 C4、C6 | 12 | ≈ 91 h |
| Tier 2 | + 4 种损失主对比 × seed0 —— 回应 C5、D2 | 16 | ≈ 123 h |
| Tier 3 | + M-only 四格 × 3 seed + 分配器耦合 2 组 —— 回应 C7、D4、D9 | 30 | ≈ 224 h |
| Tier 4 | + 切片 0%/30% + S-only × 3 seed —— 回应 D3、C1 的域间部分 | 41 | ≈ 288 h |

```bash
# 推荐先跑 Tier 1，边跑边看
cd /root/peanut_supp
nohup /root/miniconda3/envs/yolov12/bin/python run_matrix.py --tier 1 --epochs 300 --device 0 \
      > log_tier1.txt 2>&1 &
tail -f log_tier1.txt
```

预算紧张时用 `--epochs 150`（时间约减半，收敛曲线可另行附上）；有双卡时开两个进程分别 `--device 0` / `--device 1` 跑不同 `--only` 子集。

训练完成后：

```bash
# 汇总（每跑完一个 arm 自动更新）
column -s, -t results/summary_runs.csv | less -S

# C2：把主模型在三种口径下重算一遍（M 测试集三类均值 / S 测试集 Healthy / Mixed 四类）
python eval_protocol.py --weights runs/F_p2_custom_s0/weights/best.pt \
       --device 0 --tag final

# D4/D5/D8：分层错误分析 + Healthy 泄漏
python stratify_eval.py --weights runs/F_p2_custom_s0/weights/best.pt --device 0

# C9：图 12（GT+TP/FP/FN）
python viz_fpfn.py --weights runs/F_p2_custom_s0/weights/best.pt \
       --images /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/images/test \
       --labels /root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels/test --n 6

# C10/D6：图 13（分层 EigenCAM，含失败案例）
python eigencam_stratified.py --weights runs/F_p2_custom_s0/weights/best.pt --n 4

# C11：计时协议
python bench_timing.py --weights runs/F_p2_custom_s0/weights/best.pt --half
```

D3 的切片训练集需要先生成（CPU 即可，约 10 分钟 + 约 7 GB 磁盘）：

```bash
python tiling_sensitivity.py --generate 1024 --gen-splits train   # M_domain_ov0
python tiling_sensitivity.py --generate 717  --gen-splits train   # M_domain_ov30
```

---

## 4. 需要你决定 / 无法由我完成的

1. **C1 独立地点、季节、品种、病害阶段验证**：需要新数据，脚本已留好接口（`data_*.yaml` 换成新域即可），但没有数据就不能做，也不能编。
2. **D7 Jetson 实测**：需要 Orin NX/Nano/AGX 硬件。`bench_timing.py` 可以直接在该平台上跑同一协议。
3. **D3 的 0%/30% 训练**是否要跑（+14 个 GPU 小时/档），取决于你认为审稿人是否接受"仅解析论证 + 20% 基准"。
4. **C4 的种子数**：稿子要求 3–5 次。当前按 3 次配置，扩到 5 次每档时间 ×1.67。

---

## 5. 已知风险

- **custom 损失的负 box loss**：`L_WIoU = R·(1−IoU)·exp(...)`，其中 `R = exp(ρ²/c²·1.9)·IoU` 可以 >1，因此 `1−Q` 会大于 1，甚至出现负值——仓库里 `Exp4_YOLOv12_Full_Final` 的 `train/box_loss = −1.57` 就是这个原因（该 run 的 mAP50 只有 14.6%）。`run_one.py` 会记录 `train_box_loss_min` 和 `box_loss_negative_epochs`，这正是 C7 解释"我们自己的 M-only 掉到 38%"的最有力证据，建议正面写进讨论。
- **分配器与损失耦合**：`metrics.bbox_iou` 被改写成 WIoU 分数后，`TaskAlignedAssigner.iou_calculation` 也在用它（`tal.py:155`），且该副本的 `h1 = b1_y1 − b1_y1 + eps` 遗留 bug 会把高框压扁。新实验默认 `DP_ASSIGNER_IOU=ciou` 以隔离变量，`A_p2_custom_legacy` / `A_p2_ciou_legacy` 两组专门量化这个耦合（D9）。
- 无卡模式的 2 GiB 内存上限让"小规模试跑"也跑不起来；冒烟测试改为 `test_loss_dispatch.py`，在 160 px 下完成前向+反向验证。
