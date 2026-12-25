"""Step 6 figure: identifiability of R, L, C.  Run: python figures/fig_step6.py   (needs results/step6/*.json from src/identifiability*.py)"""
import json, os
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results", "step6")
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.axisbelow": True})
I = json.load(open(os.path.join(RES, "identifiability.json"))); MC = json.load(open(os.path.join(RES, "mc.json")))
fig = plt.figure(figsize=(13.5, 8.4)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.34)

# (a) singular values of the Jacobian
ax = fig.add_subplot(gs[0, 0]); w = 0.36; x = np.arange(3)
sv, sw = np.array(I["v"]["singular_values"]), np.array(I["v+iL"]["singular_values"])
ax.bar(x - w / 2 - 0.01, sv, w, color=ORANGE, label="v only"); ax.bar(x + w / 2 + 0.01, sw, w, color=BLUE, label="v and $i_L$")
ax.set_yscale("log"); ax.set_ylim(1e-8, 1e4); ax.set_xticks(x, ["largest", "middle", "smallest"]); ax.grid(axis="x", visible=False)
ax.text(2 - w / 2 - 0.01, sv[2] * 3, "%.0e\n(= 0)" % sv[2], ha="center", fontsize=7.5, color=INK2)
ax.set_ylabel("singular value of the sensitivity matrix"); ax.legend(loc="upper right", fontsize=7.5)
ax.set_title("(a) one direction is invisible from v alone", fontsize=8.5, color=INK2, loc="left")

# (b) Monte-Carlo fits
ax = fig.add_subplot(gs[0, 1]); th0 = np.array(MC["theta0"])
for key, col, lab in (("v", ORANGE, "v only"), ("v+iL", BLUE, "v and $i_L$")):
    f = np.array(MC[key]["fits"]) - th0
    ax.plot(np.exp(f[:, 0]), np.exp(f[:, 2]), "o", ms=3.2 if key == "v" else 7, color=col, alpha=0.5 if key == "v" else 0.9, mew=0, label=lab, zorder=2 if key == "v" else 3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$R_{fit}/R_{true}$"); ax.set_ylabel("$C_{fit}/C_{true}$")
kk = np.array([0.1, 10]); ax.plot(kk, 1 / kk, color=INK2, lw=0.8, ls=":")
ax.text(0.12, 7, "$RC$ = const: the symmetry", color=INK2, fontsize=7.5); ax.legend(loc="lower left", fontsize=7.5, markerscale=1.6)
ax.set_title("(b) 300 noisy fits (1% noise), random starts", fontsize=8.5, color=INK2, loc="left")

# (c) what each setup can estimate: CRB vs Monte-Carlo
ax = fig.add_subplot(gs[0, 2])
names = ["a = 1/RC", "b = 1/LC", "R", "L", "C"]
crb = [I["paper_crb_ab_from_v"][0], I["paper_crb_ab_from_v"][1]] + I["paper_crb_vil"]
mc = [MC["v"]["std_loga"], MC["v"]["std_logb"], MC["v+iL"]["std_logR"], MC["v+iL"]["std_logL"], MC["v+iL"]["std_logC"]]
xx = np.arange(5)
ax.bar(xx - 0.19, np.array(crb) * 100, 0.36, color=BLUE, label="Cramér-Rao bound"); ax.bar(xx + 0.19, np.array(mc) * 100, 0.36, color=AQUA, label="Monte-Carlo fits")
ax.set_xticks(xx, names); ax.grid(axis="x", visible=False); ax.set_ylabel("relative error (%)"); ax.legend(fontsize=7.5, loc="upper left", ncol=1)
ax.text(3.5, 0.66, "R, L, C from v alone:\nnot identifiable\n(error unbounded)", fontsize=7.5, color=ORANGE, ha="center", va="top")
ax.set_ylim(0, 0.85); ax.set_title("(c) precision at 1% noise, paper circuit", fontsize=8.5, color=INK2, loc="left")

# (d), (e), (f) maps
Z, N = I["map"]["zeta"], I["map"]["n_osc"]
def heat(ax, M, title, lab):
    M = np.array(M); im = ax.imshow(M * 100, origin="lower", aspect="auto", cmap="Blues", norm=LogNorm(vmin=0.1, vmax=50))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j] * 100; ax.text(j, i, ("%.2g" % v) if v < 10 else "%.0f" % v, ha="center", va="center", fontsize=7, color="white" if v > 1.2 else INK)
    ax.set_xticks(range(len(N)), [str(n) for n in N]); ax.set_yticks(range(len(Z)), [str(z) for z in Z]); ax.grid(False)
    ax.set_xlabel("oscillations in the window"); ax.set_ylabel("damping ratio $\\zeta$"); ax.set_title(title, fontsize=8.5, color=INK2, loc="left")
heat(fig.add_subplot(gs[1, 0]), I["map"]["a"], "(d) error on $a=1/RC$ from v alone (%)", "")
heat(fig.add_subplot(gs[1, 1]), I["map"]["b"], "(e) error on $b=1/LC$ from v alone (%)", "")
Rm = np.maximum.reduce([np.array(I["map"][k]) for k in ("R_vil", "L_vil", "C_vil")])
heat(fig.add_subplot(gs[1, 2]), Rm, "(f) worst of R, L, C from v and $i_L$ (%)", "")
fig.savefig(os.path.join(HERE, "step6_identifiability.png"), dpi=170, bbox_inches="tight", facecolor="white")
print("wrote step6_identifiability.png")
