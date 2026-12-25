"""Step 4 figure: diagnose the vanilla PINN failure.  Run: python figures/fig_step4.py
Needs results/diagnose.json (python src/diagnose.py). Panels that need the batch (results/step45/) show 'pending' until it exists.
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
RES = os.path.join(HERE, "..", "results")
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.axisbelow": True})


def runs(pattern_dirs, tag_glob, variant=None):
    out = []
    for d in pattern_dirs:
        for f in sorted(glob.glob(os.path.join(RES, d, "p2_%s_*.json" % tag_glob))):
            r = json.load(open(f))
            if variant is None or r["variant"] == variant:
                out.append(r)
    return out


def err_at(r, it):
    return min(h["rel_l2"] for h in r["hist"] if h["it"] == it) if any(h["it"] == it for h in r["hist"]) else np.nan


def step3_forward_A():
    out = []
    for f in sorted(glob.glob(os.path.join(RES, "pinn", "pinn_forward_V_s*_n100000.json"))):
        out.append(json.load(open(f)))
    return out


fig = plt.figure(figsize=(12.2, 7.4))
gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.32)

# ---------------- (a) failed prediction ----------------
import torch  # noqa: E402
from pinn2 import make_problem, train  # noqa: E402

ax = fig.add_subplot(gs[0, 0])
cache = os.path.join(RES, "fig4_pred_A.json")
if os.path.exists(cache):
    P = json.load(open(cache))
else:
    R, L, C, T = make_problem(1000.0, 0.2, 0.03 * 1000 / (2 * np.pi))
    r = train("A", R, L, C, T, 0, 5000, log_every=1000)
    t, p, ex = r["_pred"]
    P = dict(t=t.tolist(), pred=p.tolist(), exact=ex.tolist())
    json.dump(P, open(cache, "w"))
t, p, ex = np.array(P["t"]), np.array(P["pred"]), np.array(P["exact"])
ax.plot(t * 1e3, ex, color=BLUE, lw=1.8, label="exact v(t)")
ax.plot(t * 1e3, p, color=ORANGE, lw=1.8, ls="--", label="vanilla PINN (raw units)")
ax.set_xlabel("time (ms)")
ax.set_ylabel("v (V)")
ax.set_title("(a) prediction after training: v = const", fontsize=8.5, color=INK2, loc="left")
ax.legend(fontsize=7, loc="center right")

# ---------------- (b) loss and gradient magnitudes at initialisation ----------------
ax = fig.add_subplot(gs[0, 1])
D = json.load(open(os.path.join(RES, "diagnose.json")))
rows = D["rows"]
keys = [("loss_res", "residual\nloss"), ("loss_ic", "initial-cond.\nloss"), ("g_res", "|grad|\nresidual"), ("g_ic", "|grad|\ninit.-cond.")]
w = 0.36
for j, (var, col, lab) in enumerate((("A", ORANGE, "A: raw units"), ("B", AQUA, "B: nondimensional"))):
    vals = [np.median([r[k] for r in rows if r["variant"] == var]) for k, _ in keys]
    bars = ax.bar(np.arange(4) + (j - 0.5) * w, vals, w * 0.92, color=col, label=lab)
    for x, v in zip(np.arange(4) + (j - 0.5) * w, vals):
        ax.text(x + (-0.02 if j == 0 else 0.02), v * 1.5, "%.0e" % v, ha="right" if j == 0 else "left", fontsize=6.3, color=INK2)
ax.set_yscale("log")
ax.set_ylim(1e-8, 1e3)
ax.set_xticks(range(4), [k[1] for k in keys], fontsize=7)
ax.set_title("(b) at initialisation (median of 10 seeds)", fontsize=8.5, color=INK2, loc="left")
ax.legend(fontsize=7, loc="upper left")

# ---------------- (d) cause isolation ----------------
ax = fig.add_subplot(gs[0, 2])
A_runs = step3_forward_A()
iso = {"A\nraw": [err_at(r, 30000) for r in A_runs]}
src = ["step45", "step45_explore"]
for lab, var, tag in (("A_res\nresidual\nrescaled", "A_res", "iso"), ("A_in\ninput\nrescaled", "A_in", "iso"), ("B\nboth", "B", None)):
    rr = [r for r in runs(src, "*", var) if r["iters"] == 30000 and r["tag"] in ("iso", "explore")] if tag else [r for r in runs(src, "*", "B") if r["iters"] >= 30000 and r["tag"] in ("explore", "abl")]
    seen, vals = set(), []
    for r in rr:
        if r["seed"] in seen:
            continue
        seen.add(r["seed"])
        vals.append(err_at(r, 30000))
    if vals:
        iso[lab] = vals
for i, (lab, v) in enumerate(iso.items()):
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    ax.plot(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)) * (len(v) > 1), v, "o", color=AQUA, ms=4.5, alpha=0.8, mew=0)
    ax.hlines(np.median(v), i - 0.27, i + 0.27, color=AQUA, lw=2.2)
ax.set_yscale("log")
ax.set_xticks(range(len(iso)), list(iso.keys()), fontsize=7)
ax.set_xlim(-0.6, len(iso) - 0.4)
ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
ax.set_ylabel("rel. L2 error after 30k iterations")
ax.set_title("(c) which scaling matters? paper circuit", fontsize=8.5, color=INK2, loc="left")

# ---------------- (e) heat maps: raw vs nondimensional ----------------
NOSC, ZETA = [1, 2, 4, 8], [0.05, 0.2, 1.0]
for k, var in enumerate(("A", "B")):
    ax = fig.add_subplot(gs[1, k])
    M = np.full((len(ZETA), len(NOSC)), np.nan)
    for i, z in enumerate(ZETA):
        for j, n in enumerate(NOSC):
            rr = runs(["step45"], "heat_N%g_z%g" % (n, z), var)
            if rr:
                M[i, j] = rr[0]["final"]["rel_l2"]
    ax.grid(False)
    if np.all(np.isnan(M)):
        ax.text(0.5, 0.5, "pending: run\npython src/run_step45.py --groups heat", ha="center", va="center", color=INK2, fontsize=8, transform=ax.transAxes)
        ax.set_xticks([]), ax.set_yticks([])
    else:
        im = ax.imshow(np.log10(np.clip(M, 1e-4, 10)), cmap="Blues", vmin=-3, vmax=1, origin="lower", aspect="auto")
        for i in range(len(ZETA)):
            for j in range(len(NOSC)):
                if np.isfinite(M[i, j]):
                    v = np.log10(np.clip(M[i, j], 1e-4, 10))
                    ax.text(j, i, "%.2g" % M[i, j], ha="center", va="center", fontsize=8, color="white" if v > -0.5 else INK)
        ax.set_xticks(range(len(NOSC)), [str(n) for n in NOSC])
        ax.set_yticks(range(len(ZETA)), [str(z) for z in ZETA])
        ax.set_xlabel("oscillations in the window  $\\omega_0 T / 2\\pi$")
        ax.set_ylabel("damping ratio $\\zeta$")
    ax.set_title("(d%d) %s: final rel. L2 error, 30k its" % (k + 1, "A raw units" if var == "A" else "B nondimensional"), fontsize=8.5, color=INK2, loc="left")

# ---------------- (f) scale sweep (same dimensionless problem) ----------------
ax = fig.add_subplot(gs[1, 2])
W0 = [1.0, 10.0, 100.0, 1000.0, 10000.0]
xs, med, allv = [], [], []
for i, w0 in enumerate(W0):
    rr = runs(["step45"], "scale_w%g" % w0, "A")
    v = [r["final"]["rel_l2"] for r in rr]
    if v:
        xs.append(i)
        med.append(np.median(v))
        ax.plot(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)) * (len(v) > 1), v, "o", color=ORANGE, ms=4.5, alpha=0.7, mew=0)
if xs:
    ax.plot(xs, med, "-", color=ORANGE, lw=1.6, label="A raw units")
    import glob as _g, json as _j
    _b = []
    for _f in sorted(_g.glob("results/step45/p2_abl_B_s*_n100000.json")):
        _h = _j.load(open(_f))["hist"]
        _b += [e["rel_l2"] for e in _h if e["it"] == 30000]
    ax.axhline(np.median(_b) if _b else np.nan, color=AQUA, lw=1.6,
               label="B, median of 10 seeds (same problem for every $\\omega_0$)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.32), frameon=False)
    ax.set_yscale("log")
else:
    ax.text(0.5, 0.5, "pending: run\npython src/run_step45.py --groups scale", ha="center", va="center", color=INK2, fontsize=8, transform=ax.transAxes)
    ax.set_xticks([]), ax.set_yticks([])
ax.set_xticks(range(len(W0)), ["%g" % w for w in W0])
ax.set_xlabel("$\\omega_0$ (rad/s), same $\\zeta$ and same number of oscillations")
ax.set_ylabel("rel. L2 error after 30k iterations")
ax.set_title("(e) physical scale alone, nothing else changes", fontsize=8.5, color=INK2, loc="left")

out = os.path.join(HERE, "step4_diagnosis.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
