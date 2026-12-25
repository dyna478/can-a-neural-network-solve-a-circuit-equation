"""Figure for the two extra experiments (stiffness + high dimension).   python figures/fig_extra.py [--quick]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
quick = "--quick" in sys.argv
sfx = "_quick" if quick else ""
load = lambda pat: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "results", pat)))]
isq = lambda f: "_quick" in f
cl = json.load(open(os.path.join(root, "results", "stiff", "classical.json")))
pin = [r for f, r in zip(sorted(glob.glob(os.path.join(root, "results", "stiff", "pinn_*.json"))), load("stiff/pinn_*.json")) if isq(f) == quick]
lad = [r for f, r in zip(sorted(glob.glob(os.path.join(root, "results", "ladder", "ladder_*.json"))), load("ladder/ladder_*.json")) if isq(f) == quick]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))

zs = sorted({r["zeta"] for r in cl})
for m, c, ls in [("RK45", "#f47230", "-"), ("DOP853", "#f4a261", "--"), ("Radau", "#257de0", "-"), ("BDF", "#5aa9f0", "--"), ("LSODA", "#2a9d8f", ":")]:
    ax[0].plot(zs, [next(r["nfev"] for r in cl if r["zeta"] == z and r["method"] == m) for z in zs], "o" + ls, color=c, label=m)
ax[0].set(xscale="log", yscale="log", xlabel="damping ratio $\\zeta$  (stiffness ratio $\\approx 4\\zeta^2$)", ylabel="function evaluations",
          title="(a) classical solvers: explicit vs implicit")
ax[0].legend(frameon=False, fontsize=8)

cols = {"U": "#f47230", "L": "#257de0", "LF": "#2a9d8f"}
names = {"U": "uniform points", "L": "log-spaced points", "LF": "log points + log feature"}
if pin:
    zz = sorted({r["zeta"] for r in pin}); xs = np.arange(len(zz) * 2)
    labs = [(z, ic) for z in zz for ic in ("charge", "kick")]
    for k, v in enumerate(("U", "L", "LF")):
        med = [np.median([r["rel_l2"] for r in pin if r["zeta"] == z and r["ic"] == ic and r["variant"] == v] or [np.nan]) for z, ic in labs]
        ax[1].bar(xs + (k - 1) * 0.27, med, 0.25, color=cols[v], label=names[v])
    ax[1].set_xticks(xs); ax[1].set_xticklabels(["$\\zeta$=%g\n%s" % (z, ic) for z, ic in labs], fontsize=7.5)
    ax[1].set(yscale="log", ylabel="relative L2 error (median)", title="(b) PINN on the stiff circuit"); ax[1].legend(frameon=False, fontsize=7.5)
    ax[1].axhline(1, color="#999", lw=.6, ls=":")

if lad:
    Ns = sorted({r["N"] for r in lad})
    for v, c, n in [("A", "#f47230", "A raw units"), ("B", "#257de0", "B dimensionless"), ("G", "#2a9d8f", "G dimensionless + Fourier")]:
        y = [np.median([r["rel_l2"] for r in lad if r["N"] == N and r["variant"] == v] or [np.nan]) for N in Ns]
        ax[2].plot([2 * N for N in Ns], y, "o-", color=c, label=n)
    ax[2].set(xscale="log", yscale="log", xlabel="number of unknowns (2N)", ylabel="relative L2 error (median)", title="(c) N coupled RLC circuits")
    dim_ticks = sorted({2 * N for N in Ns})
    ax[2].set_xticks(dim_ticks)
    ax[2].set_xticklabels([str(d) for d in dim_ticks])
    ax[2].legend(frameon=False, fontsize=8)

if lad:
    G = [r for r in lad if r["variant"] == "G"]
    if G:
        Ns = sorted({r["N"] for r in G})
        y = [np.median([r["seconds"] for r in G if r["N"] == N]) for N in Ns]
        ax[3].plot([2 * N for N in Ns], y, "o-", color="#9b5de5", label="PINN G")

classical_path = os.path.join(root, "results", "ladder", "classical_timing.json")
if os.path.exists(classical_path):
    with open(classical_path) as fh:
        classical = json.load(fh)
    colors = {"expm": "#f4a261", "Radau": "#257de0", "LSODA": "#2a9d8f"}
    for method in ("expm", "Radau", "LSODA"):
        Ns = sorted({r["N"] for r in classical if r["method"] == method})
        y = [np.median([r["seconds"] for r in classical if r["N"] == N and r["method"] == method]) for N in Ns]
        ax[3].plot([2 * N for N in Ns], y, "o-", color=colors[method], label=method)

ax[3].set(xscale="log", yscale="log", xlabel="number of unknowns (2N)", ylabel="wall-clock seconds",
               title="(d) cost vs dimension")
ax[3].legend(frameon=False, fontsize=8)
fig.tight_layout()
out = os.path.join(root, "figures", "step7_stiff_ladder%s.png" % sfx)
fig.savefig(out, dpi=200); print("saved", out)
