#!/usr/bin/env python
"""Repair two run-record JSONs whose final evaluation crashed.

Both checkpoints finished 300 epochs; only the in-run evaluation died with the
old dpeval IndexError (the run_one processes had started before the patched
dpeval was uploaded, so they held the stale module in memory). The evaluation
was re-run afterwards with eval_protocol.py and saved as eval_<run>_final.json.

This script copies that evaluation into the run record and flips status to ok,
so run_matrix does not waste another 16 h retraining an already-finished run.
The original record is kept as <run>.json.bak.
"""
import glob
import json
import os
import shutil

RUNS = "/root/peanut_supp/results/runs"
EVAL = "/root/peanut_supp/results"

for run in ("F_base_ciou_s0", "F_p2_ciou_s0"):
    rp = os.path.join(RUNS, run + ".json")
    ep = os.path.join(EVAL, "eval_%s_final.json" % run)
    if not (os.path.exists(rp) and os.path.exists(ep)):
        print("skip %s: missing file" % run)
        continue
    rec = json.load(open(rp))
    ev = json.load(open(ep))
    if rec.get("status") == "ok":
        print("skip %s: already ok" % run)
        continue
    shutil.copy(rp, rp + ".bak")
    rec["eval"] = {"protocols": ev["protocols"]}
    rec["status"] = "ok"
    rec["status_note"] = ("training ok; in-run eval crashed with the old dpeval IndexError "
                          "(stale module in the run_one process). Evaluation re-attached from "
                          "eval_protocol.py on the same best.pt.")
    rec["error_original"] = rec.get("error")
    rec["error"] = None
    rec["traceback"] = None
    json.dump(rec, open(rp, "w"), indent=2)
    print("repaired %s: status error -> ok, 3 protocols attached" % run)
