"""Emit the authoritative run -> configuration manifest.

Every completed run record stores the environment used at launch
(env.DP_IOU_MODE / env.DP_ASSIGNER_IOU) together with the model params, the actual
prediction strides and the spec (model yaml, seed, data). That makes the mapping
verifiable without trusting filenames.
"""
import glob
import json
import os

RUNS = "/root/peanut_supp/results/runs"
OUT_CSV = "/root/peanut_supp/r1/results/run_manifest.csv"
OUT_MD = "/root/peanut_supp/r1/results/run_manifest.md"

HEAD = ("run_id|status|epochs|seed|model_yaml|levels|strides|params_M|GFLOPs|"
        "DP_IOU_MODE|DP_ASSIGNER_IOU|data|val_mAP50|M_test_3cls|note")


def one(p):
    d = json.load(open(p, encoding="utf-8"))
    spec = d.get("spec") or {}
    env = d.get("env") or {}
    strides = d.get("model_stride") or []
    ev = ((d.get("eval") or {}).get("protocols") or {}).get("M_test") or {}
    n_lv = len(strides)
    note = []
    if d.get("status") == "ok":
        note.append("complete")
    if d.get("train_box_loss_negative_epochs"):
        note.append(f"box_loss<0 in {d['train_box_loss_negative_epochs']} ep")
    return dict(
        run_id=d.get("run_id") or os.path.basename(p)[:-5],
        status=d.get("status"),
        epochs=d.get("epochs_completed"),
        seed=spec.get("seed"),
        model_yaml=os.path.basename(spec.get("model", "")),
        levels=n_lv if n_lv else "-",
        strides=",".join(str(int(s)) for s in strides) if strides else "-",
        params_M=round((d.get("model_params") or 0) / 1e6, 3),
        GFLOPs=d.get("model_gflops"),
        DP_IOU_MODE=env.get("DP_IOU_MODE", "?"),
        DP_ASSIGNER_IOU=env.get("DP_ASSIGNER_IOU", "?"),
        data=spec.get("data_key"),
        val_mAP50=d.get("val_mAP50_best_epoch"),
        M_test_3cls=(round(ev["mAP50_disease3"], 4) if ev.get("mAP50_disease3") is not None else None),
        note="; ".join(note),
    )


rows = [one(p) for p in sorted(glob.glob(os.path.join(RUNS, "*.json")))]
rows.sort(key=lambda r: (r["model_yaml"], r["DP_IOU_MODE"], r["seed"] or 0))

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
cols = HEAD.split("|")
with open(OUT_CSV, "w", encoding="utf-8-sig") as f:
    f.write(",".join(cols) + "\n")
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            v = "" if v is None else str(v)
            if "," in v:
                v = '"' + v + '"'
            vals.append(v)
        f.write(",".join(vals) + "\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("| run | 状态 | 轮 | seed | 模型 yaml | 层数 | strides | 参数(M) | GFLOPs | 损失(实测) | assigner | 数据 | val mAP50 | M_test 3类 |\n")
    f.write("|" + "---|" * 14 + "\n")
    for r in rows:
        f.write("| " + " | ".join([
            r["run_id"], str(r["status"]), str(r["epochs"] or ""), str(r["seed"]),
            r["model_yaml"], str(r["levels"]), r["strides"], f'{r["params_M"]:.3f}',
            str(r["GFLOPs"] or ""), r["DP_IOU_MODE"], r["DP_ASSIGNER_IOU"], str(r["data"]),
            (f'{r["val_mAP50"]:.4f}' if isinstance(r["val_mAP50"], float) else ""),
            (f'{r["M_test_3cls"]:.4f}' if isinstance(r["M_test_3cls"], float) else ""),
        ]) + " |\n")

print(open(OUT_MD).read())
print(f"{len(rows)} runs -> {OUT_CSV}")
