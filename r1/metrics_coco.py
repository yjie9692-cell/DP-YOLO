"""COCO-style size-stratified AP (all-point interpolation), no pycocotools needed.

preds[img] : ndarray (n,6)  x1,y1,x2,y2,conf,cls    (coordinates in "network-scale" pixels)
gts[img]   : ndarray (m,5)  cls,x1,y1,x2,y2          (same coordinate system)
Size bins use box area in network-input pixels (640x640):  small <32^2, medium 32^2-96^2, large >96^2
"""
import numpy as np

BINS = {"all": (0, 1e10), "small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}
IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def _iou(a, b):
    """a (n,4), b (m,4) xyxy -> (n,m)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def ap_one(preds, gts, cls, thr, rng):
    lo, hi = rng
    dets = []  # (conf, img, box)
    for im, p in preds.items():
        for r in p[p[:, 5] == cls]:
            dets.append((r[4], im, r[:4]))
    dets.sort(key=lambda t: -t[0])
    g_by_img, n_pos = {}, 0
    for im, g in gts.items():
        g = g[g[:, 0] == cls]
        if len(g) == 0:
            continue
        ar = _area(g[:, 1:5])
        ign = (ar < lo) | (ar >= hi)
        g_by_img[im] = [g[:, 1:5], ign, np.zeros(len(g), bool)]
        n_pos += int((~ign).sum())
    if n_pos == 0:
        return np.nan
    tp, fp = [], []
    for conf, im, box in dets:
        darea = (box[2] - box[0]) * (box[3] - box[1])
        d_out = (darea < lo) or (darea >= hi)
        if im not in g_by_img:
            if not d_out:
                tp.append(0); fp.append(1)
            continue
        gb, ign, used = g_by_img[im]
        ious = _iou(box[None], gb)[0]
        ious[used] = -1
        # prefer non-ignored gt
        cand = np.where(ious >= thr)[0]
        if len(cand):
            non = [c for c in cand if not ign[c]]
            pick = max(non, key=lambda c: ious[c]) if non else max(cand, key=lambda c: ious[c])
            used[pick] = True
            if ign[pick]:
                continue  # matched an out-of-range gt -> ignore detection
            tp.append(1); fp.append(0)
        elif not d_out:
            tp.append(0); fp.append(1)
    if not tp:
        return 0.0
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_pos
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds, gts, classes, bins=BINS):
    """returns {bin: {'AP50':..,'AP50-95':.., 'per_class_AP50':{c:..}, 'n_gt':..}}"""
    out = {}
    for name, rng in bins.items():
        per50, per5095, ngt = {}, {}, {}
        for c in classes:
            aps = [ap_one(preds, gts, c, t, rng) for t in IOU_THRS]
            per50[c] = aps[0]
            per5095[c] = float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else np.nan
            ngt[c] = int(sum(((g[:, 0] == c) & (_area(g[:, 1:5]) >= rng[0]) & (_area(g[:, 1:5]) < rng[1])).sum()
                             for g in gts.values()))
        v50 = [v for v in per50.values() if not np.isnan(v)]
        v95 = [v for v in per5095.values() if not np.isnan(v)]
        out[name] = {"AP50": float(np.mean(v50)) * 100 if v50 else float("nan"),
                     "AP50-95": float(np.mean(v95)) * 100 if v95 else float("nan"),
                     "per_class_AP50": {c: (None if np.isnan(v) else v * 100) for c, v in per50.items()},
                     "n_gt": ngt}
    return out


if __name__ == "__main__":  # self-test
    rs = np.random.RandomState(0)
    gts, preds = {}, {}
    for i in range(20):
        g = []
        for _ in range(5):
            w = rs.choice([20, 60, 150]); x, y = rs.uniform(0, 400, 2)
            g.append([rs.randint(0, 3), x, y, x + w, y + w])
        g = np.array(g, float); gts[i] = g
        p = g[:, [1, 2, 3, 4, 0, 0]].copy(); p[:, 4] = rs.uniform(.5, 1, len(p)); p[:, 5] = g[:, 0]
        preds[i] = p  # perfect predictions
    r = evaluate(preds, gts, [0, 1, 2])
    print({k: round(v["AP50"], 1) for k, v in r.items()}, "(expected 100.0 for all bins with GT)")
