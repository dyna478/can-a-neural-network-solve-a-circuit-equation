"""Step 3: collect classical + PINN results into median / IQR tables.  Run: python src/aggregate.py"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")


def load():
    rows = json.load(open(os.path.join(RES, "classical.json")))
    for f in sorted(glob.glob(os.path.join(RES, "pinn", "pinn_*.json"))):
        r = json.load(open(f))
        fin = r["final"]
        if r["mode"] == "forward":
            rows.append(dict(method="pinn_forward", sigma=0.0, seed=r["seed"], state_err=fin["rel_l2"],
                             iters=r["iters"], best_state_err=min(h["rel_l2"] for h in r["hist"])))
        else:
            rows.append(dict(method="pinn_inverse_" + r["case"], sigma=r["sigma"], seed=r["seed"],
                             state_err=fin["rel_l2"], iters=r["iters"], **r["errs"]))
    return rows


def med_iqr(x):
    x = np.array([v for v in x if v is not None], float)
    n_bad = int(np.sum(~np.isfinite(x)))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan"), n_bad
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75)), n_bad


def table(rows):
    out = {}
    for m in sorted({r["method"] for r in rows}):
        for s in sorted({r["sigma"] for r in rows if r["method"] == m}):
            sel = [r for r in rows if r["method"] == m and r["sigma"] == s]
            cell = {"n": len(sel)}
            for k in ("state_err", "R", "L", "C", "a", "b"):
                if any(k in r for r in sel):
                    cell[k] = med_iqr([r.get(k) for r in sel])
            if sel[0].get("support_ok") is not None:
                cell["support_ok"] = int(sum(bool(r["support_ok"]) for r in sel))
            out[(m, s)] = cell
    return out


def fmt(c, k):
    if k not in c:
        return "-"
    med, q1, q3, bad = c[k]
    if not np.isfinite(med):
        return "n/a"
    return "%.1e [%.0e, %.0e]" % (med, q1, q3) + (" (%d fail)" % bad if bad else "")


if __name__ == "__main__":
    t = table(load())
    print("%-16s %5s %3s  %-26s %-26s %-26s %-26s %-26s %s" % ("method", "noise", "n", "state L2", "R", "L", "C", "a=1/RC", "b=1/LC"))
    for (m, s), c in t.items():
        print("%-16s %5.2f %3d  %-26s %-26s %-26s %-26s %-26s %-26s %s" % (
            m, s, c["n"], fmt(c, "state_err"), fmt(c, "R"), fmt(c, "L"), fmt(c, "C"), fmt(c, "a"), fmt(c, "b"),
            ("support %d/%d" % (c["support_ok"], c["n"])) if "support_ok" in c else ""))
