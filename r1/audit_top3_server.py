"""Read-only CPU audit script for Priorities 1, 2, and 3 on the AutoDL server (<15 s, zero GPU load).

Checks:
  1. Weight identity: loads best.pt for F_base_ciou_s0, F_base_custom_s0, F_p2_ciou_s0, F_p2_custom_s0
     directly via torch.load and prints exact layer count, params, Detect stride, yaml name, and SHA256.
  2. Source-image split leakage: recovers source stems from M_domain/labels/{train,val,test}
     (expecting 560/66/74, empty pairwise intersections) and S_domain/labels/{train,val,test},
     saves M_split_manifest.csv & S_split_manifest.csv, and summarizes filename date/location tokens.
  3. Whole-image GT audit: counts exact XML/txt boxes in src_test/labels (verifying 436/142/26 = 604).

Usage on server:
  python audit_top3_server.py --out-dir /root/peanut_supp/r1/audit_out
"""
import argparse
import csv
import glob
import hashlib
import os
import re
from collections import Counter
import torch


def sha256_short(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def audit_weights(runs_root):
    lines = ["## 1. Weight Identity Audit (direct torch.load on best.pt)", ""]
    lines.append("| run_id | exists | sha256[:16] | yaml | Detect stride | params (M) | train_args.model | train_args.data |")
    lines.append("|---|---|---|---|---|---:|---|---|")
    targets = ["F_base_ciou_s0", "F_base_custom_s0", "F_p2_ciou_s0", "F_p2_custom_s0", "M_p2_ciou_s0", "M_base_ciou"]
    for rid in targets:
        pt = os.path.join(runs_root, rid, "weights", "best.pt")
        if not os.path.exists(pt):
            lines.append(f"| {rid} | NO | - | - | - | - | - | - |")
            continue
        ckpt = torch.load(pt, map_location="cpu", weights_only=False)
        m = ckpt.get("ema") or ckpt.get("model")
        stride = [int(x) for x in m.stride.tolist()] if hasattr(m, "stride") else "?"
        nparams = sum(p.numel() for p in m.parameters()) / 1e6
        yaml_file = m.yaml.get("yaml_file", "?") if hasattr(m, "yaml") and isinstance(m.yaml, dict) else "?"
        ta = ckpt.get("train_args", {}) or {}
        lines.append(
            f"| {rid} | YES | `{sha256_short(pt)}` | `{os.path.basename(str(yaml_file))}` | "
            f"`{stride}` | {nparams:.3f} | `{ta.get('model', '?')}` | `{os.path.basename(str(ta.get('data', '?')))}` |"
        )
    return "\n".join(lines)


def audit_splits(m_lbl_root, s_lbl_root, out_dir):
    lines = ["\n## 2. Source-Image Split & Leakage Audit", ""]
    m_sets = {}
    m_tile_counts = {}
    m_rows = []
    site_date_tokens = Counter()
    for split in ("train", "val", "test"):
        files = sorted(glob.glob(os.path.join(m_lbl_root, split, "*.txt")))
        m_tile_counts[split] = len(files)
        stems = set()
        for f in files:
            bn = os.path.basename(f)
            m = re.match(r"^(.+)_\d+_\d+\.txt$", bn)
            st = m.group(1) if m else os.path.splitext(bn)[0]
            stems.add(st)
        m_sets[split] = stems
        for st in sorted(stems):
            m_rows.append((split, st))
            # collect naming pattern after M_NNN_
            m2 = re.match(r"^M_\d+_(.+)$", st)
            site_date_tokens[m2.group(1) if m2 else "OTHER"] += 1

    tv = m_sets["train"] & m_sets["val"]
    tt = m_sets["train"] & m_sets["test"]
    vt = m_sets["val"] & m_sets["test"]
    lines.append(f"- **M-domain tiles**: train={m_tile_counts['train']}, val={m_tile_counts['val']}, test={m_tile_counts['test']}")
    lines.append(f"- **M-domain unique source stems**: train={len(m_sets['train'])}, val={len(m_sets['val'])}, test={len(m_sets['test'])}, total={len(m_sets['train'] | m_sets['val'] | m_sets['test'])}")
    lines.append(f"- **M-domain pairwise overlaps**: train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}")
    lines.append(f"- **M-domain filename suffix patterns (top 10)**: `{dict(site_date_tokens.most_common(10))}`")

    with open(os.path.join(out_dir, "M_split_manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "source_stem"])
        w.writerows(m_rows)

    # S-domain check (strip common aug suffixes like _aug0 / _flip / _rot if present)
    s_sets_raw, s_sets_base, s_rows = {}, {}, []
    for split in ("train", "val", "test"):
        files = sorted(glob.glob(os.path.join(s_lbl_root, split, "*.txt")))
        raw = {os.path.splitext(os.path.basename(f))[0] for f in files}
        base = {re.sub(r"(_aug\d+|_flip.*|_bright.*|_noise.*|_rot\d+)$", "", st) for st in raw}
        s_sets_raw[split] = raw
        s_sets_base[split] = base
        for st in sorted(raw):
            s_rows.append((split, st))

    stv = s_sets_base["train"] & s_sets_base["val"]
    stt = s_sets_base["train"] & s_sets_base["test"]
    svt = s_sets_base["val"] & s_sets_base["test"]
    lines.append(f"- **S-domain files**: train={len(s_sets_raw['train'])}, val={len(s_sets_raw['val'])}, test={len(s_sets_raw['test'])}")
    lines.append(f"- **S-domain stripped base stems**: train={len(s_sets_base['train'])}, val={len(s_sets_base['val'])}, test={len(s_sets_base['test'])}")
    lines.append(f"- **S-domain pairwise overlaps (base stems)**: train∩val={len(stv)}, train∩test={len(stt)}, val∩test={len(svt)}")
    if stv or stt or svt:
        lines.append(f"  - Overlap examples: tv={sorted(stv)[:5]}, tt={sorted(stt)[:5]}, vt={sorted(svt)[:5]}")

    with open(os.path.join(out_dir, "S_split_manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "stem"])
        w.writerows(s_rows)

    return "\n".join(lines)


def audit_src_test(src_test_lbl_dir):
    lines = ["\n## 3. Whole-Image Source-Test GT Audit", ""]
    if not os.path.isdir(src_test_lbl_dir):
        lines.append(f"- Directory not found: `{src_test_lbl_dir}`")
        return "\n".join(lines)
    files = sorted(glob.glob(os.path.join(src_test_lbl_dir, "*.txt")))
    cnt = Counter()
    empty = 0
    for f in files:
        txt = open(f, encoding="utf-8").read().strip()
        if not txt:
            empty += 1
            continue
        for ln in txt.splitlines():
            parts = ln.split()
            if parts:
                cnt[int(float(parts[0]))] += 1
    total = sum(cnt.values())
    lines.append(f"- Label files: {len(files)} (empty: {empty})")
    lines.append(f"- Class counts: `{dict(sorted(cnt.items()))}`, total = **{total}** (expected: `{{0: 436, 1: 142, 2: 26}}`, total = 604)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="/root/peanut_supp/runs")
    ap.add_argument("--m-labels", default="/root/autodl-tmp/Peanut_YOLO_Ready/M_domain/labels")
    ap.add_argument("--s-labels", default="/root/autodl-tmp/Peanut_YOLO_Ready/S_domain/labels")
    ap.add_argument("--src-test-labels", default="/root/peanut_supp/r1/src_test/labels")
    ap.add_argument("--out-dir", default="/root/peanut_supp/r1/audit_out")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report = "\n".join([
        "# Top-3 Forensic Audit Report",
        "",
        audit_weights(args.runs_root),
        audit_splits(args.m_labels, args.s_labels, args.out_dir),
        audit_src_test(args.src_test_labels),
    ])
    out_md = os.path.join(args.out_dir, "audit_top3_report.md")
    open(out_md, "w", encoding="utf-8").write(report)
    print(report)
    print(f"\nSaved report + split manifests to: {args.out_dir}")


if __name__ == "__main__":
    main()
