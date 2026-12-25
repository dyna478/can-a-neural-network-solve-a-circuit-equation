"""Step 3 figure: baselines. (a) parameter error vs noise, (b) state error at 1 % noise, (c) vanilla forward PINN training.
Run: python figures/fig_step3.py   (reads results/classical.json and results/pinn/*.json)
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from aggregate import load  # noqa: E402

INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.axisbelow": True})

rows = load()
IDENT = {"V": ("a", "b"), "VI": ("R", "L", "C")}      # what each data case can identify


def worst_err(r, case):
    return max(r[k] for k in IDENT[case])


# (family, case, method key, colour, linestyle/marker)
SERIES = [
    ("curve fit, v only", "V", "curvefit_V", BLUE, "--", "o", False),
    ("curve fit, v + iL", "VI", "curvefit_VI", BLUE, "-", "o", True),
    ("SINDy (integral), v only", "V", "sindy_V_int", ORANGE, "--", "s", False),
    ("SINDy (integral), v + iL", "VI", "sindy_VI_int", ORANGE, "-", "s", True),
    ("vanilla PINN, v only", "V", "pinn_inverse_V", AQUA, "--", "^", False),
    ("vanilla PINN, v + iL", "VI", "pinn_inverse_VI", AQUA, "-", "^", True),
]


def stats(key, case, key_err=None):
    out = {}
    for s in sorted({r["sigma"] for r in rows if r["method"] == key}):
        v = np.array([worst_err(r, case) for r in rows if r["method"] == key and r["sigma"] == s], float)
        v = v[np.isfinite(v)]
        if len(v):
            out[s] = (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    return out


fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1.15]))

# (a) worst identifiable-parameter error vs noise
a = ax[0]
xpos = {0.0: 0, 0.01: 1, 0.05: 2}
for name, case, key, col, ls, mk, filled in SERIES:
    st = stats(key, case)
    xs = np.array([xpos[s] for s in st])
    med = np.array([st[s][0] for s in st])
    lo = np.array([st[s][1] for s in st])
    hi = np.array([st[s][2] for s in st])
    off = {"curvefit": -0.07, "sindy": 0.0, "pinn": 0.07}[key.split("_")[0]]
    a.plot(xs + off, np.maximum(med, 1e-13), ls, color=col, marker=mk, ms=5.5, lw=1.5,
           mfc=col if filled else "white", mew=1.4, label=name)
    a.vlines(xs + off, np.maximum(lo, 1e-13), np.maximum(hi, 1e-13), color=col, lw=1.2, alpha=0.7)
a.set_yscale("log")
a.set_xticks([0, 1, 2], ["0 %", "1 %", "5 %"])
a.set_xlabel("measurement noise (of peak)")
a.set_ylabel("worst relative parameter error")
a.axhline(0.05, color=INK2, lw=0.8, ls=":")
a.text(2.35, 0.058, "5 %", color=INK2, fontsize=7, ha="right")
a.set_title("(a) identifiable quantities: median, IQR, 10 seeds", fontsize=8.5, color=INK2, loc="left")
a.legend(fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.6, labelspacing=0.35)

# (b) state error at 1 % noise (same data for every method)
b = ax[1]
order = [("sindy_V_int", None), ("sindy_VI_int", None), ("pinn_inverse_V", None), ("pinn_inverse_VI", None)]
rng = np.random.default_rng(0)
labels = ["SINDy\nv", "SINDy\nv+iL", "PINN\nv", "PINN\nv+iL"]
cols = [ORANGE, ORANGE, AQUA, AQUA]
for i, ((key, _), col) in enumerate(zip(order, cols)):
    sig = 0.01
    v = np.array([r.get("state_err", np.nan) for r in rows if r["method"] == key and r["sigma"] == sig], float)
    v = v[np.isfinite(v)]
    b.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", ms=3.5, color=col, alpha=0.55, mew=0)
    b.hlines(np.median(v), i - 0.28, i + 0.28, color=col, lw=2.2)
b.set_yscale("log")
b.set_xticks(range(4), labels, fontsize=7)
b.set_ylabel("relative L2 error of v(t)")
b.axhline(1.0, color=INK2, lw=0.8, ls=":")
b.text(3.45, 1.12, "predicting 0", color=INK2, fontsize=7, ha="right")
b.set_title("(b) state error at 1 % noise (curve fit: parameters only)", fontsize=8.5, color=INK2, loc="left")

# (c) vanilla forward PINN: relative L2 error vs iteration, 10 seeds
c = ax[2]
files = sorted(glob.glob(os.path.join(HERE, "..", "results", "pinn", "pinn_forward_V_s*_n100000.json")))
H = []
for f in files:
    r = json.load(open(f))
    it = np.array([h["it"] for h in r["hist"]])
    e = np.array([h["rel_l2"] for h in r["hist"]])
    H.append(e)
    c.plot(it, e, color=AQUA, lw=0.9, alpha=0.5)
if H:
    c.plot(it, np.median(np.array(H), 0), color=AQUA, lw=2.2, label="median of %d seeds" % len(H))
c.axhline(1.0, color=INK2, lw=0.8, ls=":")
c.text(99000, 1.04, "v = 0", color=INK2, fontsize=7, ha="right", va="bottom")
c.axhline(4.52, color=ORANGE, lw=1.0, ls="--")
c.text(99000, 4.62, "plateau: v = const = 1 (error 4.52)", color=ORANGE, fontsize=7, ha="right", va="bottom")
c.set_xlabel("Adam iteration")
c.set_ylabel("relative L2 error of v(t)")
c.set_ylim(0, 5.6)
c.set_title("(c) forward PINN, raw units, known R, L, C", fontsize=8.5, color=INK2, loc="left")
c.legend(fontsize=7, loc="lower right")

fig.tight_layout()
out = os.path.join(HERE, "step3_baselines.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
