#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- switchable box-regression terms (items C5 / D2 / D9).

The shipped repository hard-codes one custom Wise-IoU-inspired term into
ultralytics/utils/loss.py (and into metrics.bbox_iou, which the
TaskAlignedAssigner consumes). That makes a controlled loss comparison
impossible without editing source files between runs.

This module centralises every regression term behind one entry point that is
selected at run time by an environment variable, so that a comparison run
changes exactly one thing:

    DP_IOU_MODE = custom | iou | giou | diou | ciou | wiou_v3   (default: custom)

and, for the assigner experiment (D9):

    DP_ASSIGNER_IOU = legacy | ciou | iou                          (default: legacy)

Convention
----------
Every function returns a *quality score* Q such that the box-regression loss is
(1 - Q), because that is how ultralytics' BboxLoss consumes bbox_iou:

    loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

So
    mode='ciou'      Q = CIoU          -> loss = 1 - CIoU      (standard)
    mode='custom'    Q = 1 - L_custom  -> loss = L_custom = R_WIoU*(1-IoU)*exp((IoU-1)(1-IoU)/delta)

mode='custom' reproduces the shipped implementation exactly (copy of
ultralytics/utils/loss.py as of commit 03bfd88, h1 repaired), so that
DP_IOU_MODE='custom' is bit-identical to the published model.
"""
import math
import os

import torch

_MODES = ("custom", "iou", "giou", "diou", "ciou", "wiou_v3")
_ASSIGNER_MODES = ("legacy", "ciou", "iou")

# hyper-parameters of the shipped custom term (fixed in the paper)
CUSTOM_ALPHA = 1.9
CUSTOM_DELTA = 3.0
# hyper-parameters of the official WIoU v3 (Zhang et al., 2023)
V3_MOMENTUM = 0.9
V3_DELTA = 3.0

_state = {"l_iou_mean": None}


def iou_mode():
    m = os.environ.get("DP_IOU_MODE", "custom").strip().lower()
    if m not in _MODES:
        raise ValueError(f"DP_IOU_MODE={m!r} not in {_MODES}")
    return m


def assigner_mode():
    m = os.environ.get("DP_ASSIGNER_IOU", "legacy").strip().lower()
    if m not in _ASSIGNER_MODES:
        raise ValueError(f"DP_ASSIGNER_IOU={m!r} not in {_ASSIGNER_MODES}")
    return m


def reset_state():
    _state["l_iou_mean"] = None


def _xyxy(box1, box2, xywh, eps):
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    return (b1_x1, b1_y1, b1_x2, b1_y2), (b2_x1, b2_y1, b2_x2, b2_y2), (w1, h1), (w2, h2)


def _common(box1, box2, xywh, eps):
    (b1x1, b1y1, b1x2, b1y2), (b2x1, b2y1, b2x2, b2y2), (w1, h1), (w2, h2) = _xyxy(box1, box2, xywh, eps)
    inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * \
            (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
    ch = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2x1 + b2x2 - b1x1 - b1x2) ** 2 + (b2y1 + b2y2 - b1y1 - b1y2) ** 2) / 4
    return dict(iou=iou, inter=inter, union=union, c2=c2, rho2=rho2,
                w1=w1, h1=h1, w2=w2, h2=h2, eps=eps)


def iou_score(box1, box2, xywh=True, eps=1e-7, mode=None):
    """Return a quality score Q with loss = 1 - Q for the selected mode."""
    mode = mode or iou_mode()
    d = _common(box1, box2, xywh, eps)
    iou = d["iou"]

    if mode == "iou":
        return iou

    if mode == "giou":
        (b1x1, b1y1, b1x2, b1y2), (b2x1, b2y1, b2x2, b2y2), _, _ = _xyxy(box1, box2, xywh, eps)
        cwv = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
        chv = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
        c_area = cwv * chv + eps
        return iou - (c_area - d["union"]) / c_area

    if mode == "diou":
        return iou - d["rho2"] / d["c2"]

    if mode == "ciou":
        v = (4 / math.pi ** 2) * ((d["w2"] / d["h2"]).atan() - (d["w1"] / d["h1"]).atan()).pow(2)
        with torch.no_grad():
            alpha = v / (v - iou + (1 + eps))
        return iou - (d["rho2"] / d["c2"] + v * alpha)

    if mode == "wiou_v3":
        # official Wise-IoU v3: distance attention R_WIoU = exp(rho2/c2) with the
        # geometry term detached, plus the non-monotonic focusing term r = beta/delta
        # driven by a moving average of L_IoU.
        l_iou = (1.0 - iou).detach()
        with torch.no_grad():
            mean = _state["l_iou_mean"]
            cur = l_iou.mean()
            if mean is None:
                mean = cur
            else:
                mean = mean * V3_MOMENTUM + cur * (1.0 - V3_MOMENTUM)
            _state["l_iou_mean"] = mean
            beta = l_iou / mean.clamp(min=eps)
            r = (beta / V3_DELTA).clamp(1.0 / math.e, math.e)
        r_w = torch.exp((d["rho2"] / d["c2"]).detach())
        l_wiou = r * r_w * (1.0 - iou)
        return 1.0 - l_wiou

    # ---- shipped custom term (verbatim, h-term repaired) -------------------
    r_w = torch.exp((d["rho2"] / d["c2"]) * CUSTOM_ALPHA) * iou
    l_w = r_w * (1 - iou) * torch.exp((iou.detach() - 1) * (1 - iou.detach()) / CUSTOM_DELTA)
    return 1.0 - l_w


def assigner_iou(gt_bboxes, pd_bboxes):
    """IoU used by TaskAlignedAssigner.get_box_metrics.

    legacy  : the shipped behaviour -- metrics.bbox_iou, which the project had
              overwritten with the custom WIoU score (this couples the assigner
              to the custom loss; see item D9).
    ciou    : clean, loss-independent CIoU alignment metric.
    iou     : clean, loss-independent plain IoU.
    """
    m = assigner_mode()
    if m == "legacy":
        from ultralytics.utils.metrics import bbox_iou as _legacy
        return _legacy(gt_bboxes, pd_bboxes, xywh=False, CIoU=True)
    if m == "ciou":
        return iou_score(gt_bboxes, pd_bboxes, xywh=False, mode="ciou")
    return iou_score(gt_bboxes, pd_bboxes, xywh=False, mode="iou")
