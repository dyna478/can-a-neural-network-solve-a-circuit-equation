"""Step 5b figure: honest PINN improvements.  python figures/fig_step5b.py"""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results")
INK2, GRID, BASE = "#666666", "#e7e7e7", "#c2c2c2"
GREY, BLUE, ORANGE, AQUA = "#8a8a8a", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False})
def load(pat): return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, pat)))]
def at30k(r): return [h["rel_l2"] for h in r["hist"] if h["it"] == 30000][0]
cases = [("paper", "paper circuit\n4.8 osc, $\\zeta$=0.2"), ("N4_z0.05", "4 osc, $\\zeta$=0.05"), ("N8_z0.05", "8 osc, $\\zeta$=0.05")]
B = {"paper": [at30k(r) for r in load("step45/p2_abl_B_s*_n100000.json")],
     "N4_z0.05": [at30k(r) for r in load("step45/p2_heat_N4_z0.05_B_s0_n30000.json")],
     "N8_z0.05": [at30k(r) for r in load("step45/p2_heat_N8_z0.05_B_s0_n30000.json")]}
V = [("B", GREY, "B: Adam 1e-4 (Step 5), 30k it"), ("E", BLUE, "E: + lr 1e-3 with decay, 20k it"), ("F", ORANGE, "F: E + L-BFGS"), ("G", AQUA, "G: F + Fourier features")]
fig, ax = plt.subplots(figsize=(8.6, 4.4)); out = {}
for ci, (c, lab) in enumerate(cases):
    for vi, (v, col, vl) in enumerate(V):
        y = B[c] if v == "B" else [r["final"]["rel_l2"] for r in load("step5b/p3_%s_%s_s*_n20000.json" % (c, v))]
        x = ci + (vi - 1.5) * 0.17
        ax.plot([x] * len(y), y, "o", color=col, ms=5, alpha=0.85, mew=0, label=vl if ci == 0 else None)
        ax.plot([x - 0.06, x + 0.06], [np.median(y)] * 2, color=col, lw=2)
        out["%s/%s" % (c, v)] = dict(median=float(np.median(y)), n=len(y), values=[float(t) for t in y])
ax.set_yscale("log"); ax.set_ylim(1.5e-6, 1.5); ax.set_xticks(range(3), [l for _, l in cases]); ax.grid(axis="x", visible=False)
ax.set_ylabel("rel. L2 error of v(t)"); ax.legend(fontsize=7.5, loc="lower left", ncol=2)
ax.set_title("Honest PINN: optimiser fixes, then generic Fourier features (none uses $\\omega_0$ or the closed form)", fontsize=8.5, color=INK2, loc="left")
fig.savefig(os.path.join(H, "step5b_improvements.png"), dpi=170, bbox_inches="tight", facecolor="white")
json.dump(out, open(os.path.join(R, "step5b_stats.json"), "w"), indent=1)
for k, v in out.items(): print(k, "median %.2e n=%d" % (v["median"], v["n"]))
