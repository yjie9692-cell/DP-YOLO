| run | 状态 | 轮 | seed | 模型 yaml | 层数 | strides | 参数(M) | GFLOPs | 损失(实测) | assigner | 数据 | val mAP50 | M_test 3类 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_base_ciou_s0 | ok | 300 | 0 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | ciou | ciou | mixed | 0.8235 | 0.8975 |
| F_base_ciou_s1 | ok | 300 | 1 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | ciou | ciou | mixed | 0.8159 | 0.8922 |
| F_base_ciou_s2 | ok | 300 | 2 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | ciou | ciou | mixed | 0.8318 | 0.8852 |
| F_base_custom_s0 | ok | 300 | 0 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | custom | ciou | mixed | 0.8239 | 0.8895 |
| F_base_custom_s1 | ok | 300 | 1 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | custom | ciou | mixed | 0.8313 | 0.8903 |
| F_base_custom_s2 | ok | 300 | 2 | yolov12m_baseline.yaml | 3 | 8,16,32 | 13.200 | 32.5 | custom | ciou | mixed | 0.8399 | 0.8924 |
| F_p2_ciou_s0 | ok | 300 | 0 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | ciou | ciou | mixed | 0.8181 | 0.8832 |
| F_p2_ciou_s1 | ok | 300 | 1 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | ciou | ciou | mixed | 0.8188 | 0.8681 |
| F_p2_custom_s0 | ok | 300 | 0 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | custom | ciou | mixed | 0.8145 | 0.8793 |
| L_p2_diou_s0 | ok | 300 | 0 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | diou | ciou | mixed | 0.8112 | 0.8739 |
| L_p2_giou_s0 | ok | 300 | 0 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | giou | ciou | mixed | 0.8120 | 0.8746 |
| L_p2_wiou3_s0 | ok | 300 | 0 | yolov12m_p2.yaml | 4 | 4,8,16,32 | 13.483 | 45.0 | wiou_v3 | ciou | mixed | 0.8091 | 0.8868 |
