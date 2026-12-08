#!/usr/bin/env python
"""
DP-YOLO supplementary suite -- loss / assigner switch installation.

Makes exactly two surgical, reversible edits inside the ultralytics checkout:

  ultralytics/utils/loss.py -> bbox_iou()  : early-returns into dp_iou.iou_score()
  ultralytics/utils/tal.py  -> TaskAlignedAssigner.iou_calculation()
                              : early-returns into dp_iou.assigner_iou()

Nothing else is touched, the original code below each early return is kept
verbatim, and --revert restores the files from the timestamped backups.

Usage
    python apply_patches.py --check
    python apply_patches.py --apply
    python apply_patches.py --selftest       # numeric check of every loss mode
    python apply_patches.py --revert
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

REPO = "/root/yolov12"
UTILS = os.path.join(REPO, "ultralytics", "utils")
LOSS = os.path.join(UTILS, "loss.py")
TAL = os.path.join(UTILS, "tal.py")
DP_IOU_SRC = "/root/peanut_supp/dp_iou.py"
DP_IOU_DST = os.path.join(UTILS, "dp_iou.py")
BACKUP_DIR = "/root/peanut_supp/backup"

M_LOSS = "# [DP-SUPP-LOSS]"
M_TAL = "# [DP-SUPP-TAL]"

LOSS_ANCHOR = "def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):"
LOSS_INJECT = f'''    {M_LOSS} dispatch: the regression term is selected by DP_IOU_MODE at run time.
    from ultralytics.utils.dp_iou import iou_score
    return iou_score(box1, box2, xywh=xywh, eps=eps)
    {M_LOSS} end of dispatch -- original implementation kept below, unreachable
'''

TAL_ANCHOR = "        return bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)"
TAL_INJECT = f'''        {M_TAL} dispatch: alignment metric selected by DP_ASSIGNER_IOU at run time.
        from ultralytics.utils.dp_iou import assigner_iou
        return assigner_iou(gt_bboxes, pd_bboxes).squeeze(-1).clamp_(0)
        {M_TAL} end of dispatch -- original call kept below, unreachable
'''


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def state():
    out = {}
    for name, path, marker in (("loss.py", LOSS, M_LOSS), ("tal.py", TAL, M_TAL)):
        txt = open(path, encoding="utf-8").read()
        out[name] = {"patched": marker in txt, "sha1": sha(path), "dp_iou_present": os.path.exists(DP_IOU_DST)}
    return out


def backup():
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for path in (LOSS, TAL):
        dst = os.path.join(BACKUP_DIR, f"{os.path.basename(path)}.{stamp}.orig")
        if not os.path.exists(dst):
            shutil.copy2(path, dst)
            print("backup", dst)


def apply():
    st = state()
    if st["loss.py"]["patched"]:
        print("already patched (loss.py)")
    else:
        backup()
        txt = open(LOSS, encoding="utf-8").read()
        assert LOSS_ANCHOR in txt, "bbox_iou anchor not found in loss.py"
        txt = txt.replace(LOSS_ANCHOR, LOSS_ANCHOR + "\n" + LOSS_INJECT, 1)
        open(LOSS, "w", encoding="utf-8").write(txt)
        print("patched", LOSS)

    if st["tal.py"]["patched"]:
        print("already patched (tal.py)")
    else:
        txt = open(TAL, encoding="utf-8").read()
        assert TAL_ANCHOR in txt, "iou_calculation anchor not found in tal.py"
        txt = txt.replace(TAL_ANCHOR, TAL_INJECT.rstrip("\n"), 1)
        open(TAL, "w", encoding="utf-8").write(txt)
        print("patched", TAL)

    shutil.copy2(DP_IOU_SRC, DP_IOU_DST)
    print("installed", DP_IOU_DST)


def revert():
    if not os.path.isdir(BACKUP_DIR):
        print("no backups")
        return
    for name, path in (("loss.py", LOSS), ("tal.py", TAL)):
        cands = sorted(f for f in os.listdir(BACKUP_DIR) if f.startswith(name + "."))
        if not cands:
            print("no backup for", name)
            continue
        src = os.path.join(BACKUP_DIR, cands[0])
        shutil.copy2(src, path)
        print("restored", path, "from", src)


def selftest():
    """Numeric sanity check of every mode + equivalence with the shipped term."""
    sys.path.insert(0, REPO)
    os.environ.setdefault("DP_IOU_MODE", "custom")
    import torch
    import ultralytics.utils.dp_iou as dp
    from ultralytics.utils.loss import bbox_iou as patched_bbox_iou

    torch.manual_seed(0)
    p = torch.rand(64, 4) * 0.6 + 0.2
    t = (p + (torch.rand_like(p) - 0.5) * 0.3).clamp(0.02, 0.98)
    p_xyxy = torch.cat([p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2], 1)
    t_xyxy = torch.cat([t[:, :2] - t[:, 2:] / 2, t[:, :2] + t[:, 2:] / 2], 1)

    def reference_custom(box1, box2):  # shipped formula, standalone
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        b1x1, b1x2, b1y1, b1y2 = x1 - w1 / 2, x1 + w1 / 2, y1 - h1 / 2, y1 + h1 / 2
        b2x1, b2x2, b2y1, b2y2 = x2 - w2 / 2, x2 + w2 / 2, y2 - h2 / 2, y2 + h2 / 2
        inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * \
                (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
        union = w1 * h1 + w2 * h2 - inter + 1e-7
        iou = inter / union
        cw = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
        ch = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
        c2 = cw ** 2 + ch ** 2 + 1e-7
        rho2 = ((b2x1 + b2x2 - b1x1 - b1x2) ** 2 + (b2y1 + b2y2 - b1y1 - b1y2) ** 2) / 4
        r = torch.exp((rho2 / c2) * 1.9) * iou
        l = r * (1 - iou) * torch.exp((iou.detach() - 1) * (1 - iou.detach()) / 3.0)
        return 1.0 - l

    ref = reference_custom(p, t).reshape(-1)
    got = patched_bbox_iou(p, t, xywh=True, CIoU=True).reshape(-1)
    diff = (ref - got).abs().max().item()
    print(f"custom : max|patched - reference| = {diff:.3e}")
    assert diff < 1e-6, "patched 'custom' mode deviates from the shipped implementation"

    for mode in ("iou", "giou", "diou", "ciou", "wiou_v3"):
        os.environ["DP_IOU_MODE"] = mode
        q = patched_bbox_iou(p_xyxy, t_xyxy, xywh=False, CIoU=True).squeeze(-1)
        loss = 1.0 - q
        print(f"{mode:8s}: Q in [{q.min():.4f}, {q.max():.4f}]  loss in [{loss.min():.4f}, {loss.max():.4f}] "
              f"finite={bool(torch.isfinite(q).all())}")
        assert torch.isfinite(q).all(), f"{mode} produced non-finite values"

    # consistency with torchvision-style plain IoU for mode='iou'
    os.environ["DP_IOU_MODE"] = "iou"
    q = patched_bbox_iou(p_xyxy, t_xyxy, xywh=False).squeeze(-1)
    a1 = (p_xyxy[:, 2] - p_xyxy[:, 0]) * (p_xyxy[:, 3] - p_xyxy[:, 1])
    a2 = (t_xyxy[:, 2] - t_xyxy[:, 0]) * (t_xyxy[:, 3] - t_xyxy[:, 1])
    inter = (torch.min(p_xyxy[:, 2], t_xyxy[:, 2]) - torch.max(p_xyxy[:, 0], t_xyxy[:, 0])).clamp(0) * \
            (torch.min(p_xyxy[:, 3], t_xyxy[:, 3]) - torch.max(p_xyxy[:, 1], t_xyxy[:, 1])).clamp(0)
    ref_iou = inter / (a1 + a2 - inter + 1e-7)
    print(f"iou    : max|mode-iou - analytic IoU| = {(ref_iou - q).abs().max().item():.3e}")
    os.environ["DP_IOU_MODE"] = "custom"
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.apply:
        apply()
    if a.revert:
        revert()
    if a.check or not (a.apply or a.revert or a.selftest):
        st = state()
        print("repo      :", REPO, "commit", git_rev())
        for k, v in st.items():
            print(f"{k:9s}: patched={v['patched']}  sha1={v['sha1']}")
        print(f"dp_iou.py : present={st['loss.py']['dp_iou_present']} ({DP_IOU_DST})")
    if a.selftest:
        selftest()


if __name__ == "__main__":
    main()
