"""Step 5 figure: ablation A/B/C/D.  Run: python figures/fig_step5.py"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"A": "#8a8a8a", "B": "#257de0", "C": "#f47230", "D": "#00b894"}
LAB = {"A": "A raw (vanilla)", "B": "B nondimensional", "C": "C = B + hard ICs", "D": "D = B + ansatz"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.axisbelow": True})

def load():
    R = {v: [] for v in "ABCD"}
    for f in sorted(glob.glob(os.path.join(RES, "pinn", "pinn_forward_V_s*_n100000.json"))):
        r = json.load(open(f)); R["A"].append(r)
    for f in sorted(glob.glob(os.path.join(RES, "step45", "p2_abl_*_n100000.json"))):
        r = json.load(open(f)); R[r["variant"]].append(r)
    return R

def curve(r):
    h = r["hist"]
    if "it" in h[0] and "rel_l2" in h[0]:
        return np.array([x["it"] for x in h]), np.array([x["rel_l2"] for x in h])
    raise KeyError(h[0].keys())

def final(r):
    return r["final"]["rel_l2"] if "final" in r and "rel_l2" in r["final"] else curve(r)[1][-1]

if __name__ == "__main__":
    R = load()
    stats = {}
    for v in "ABCD":
        e = np.array([final(r) for r in R[v]])
        stats[v] = dict(n=len(e), median=float(np.median(e)), q25=float(np.percentile(e, 25)),
                        q75=float(np.percentile(e, 75)), min=float(e.min()), max=float(e.max()),
                        vals=[float(x) for x in e])
        print(v, len(e), "median %.3g  IQR [%.3g, %.3g]  range %.3g-%.3g" % (np.median(e), *np.percentile(e, [25, 75]), e.min(), e.max()))
    json.dump(stats, open(os.path.join(RES, "step5_ablation_stats.json"), "w"), indent=1)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.28})
    for v in "ABCD":
        cs = []
        for r in R[v]:
            it, e = curve(r); cs.append((it, e))
        grid = np.arange(0, 100001, 1000)
        M = np.array([np.interp(grid, it, e) for it, e in cs])
        med = np.median(M, 0); lo, hi = np.percentile(M, 25, 0), np.percentile(M, 75, 0)
        ax.fill_between(grid, lo, hi, color=COL[v], alpha=0.18, lw=0)
        ax.plot(grid, med, color=COL[v], lw=2, label=LAB[v])
    ax.set_yscale("log"); ax.set_xlabel("Adam iteration"); ax.set_ylabel("relative L2 error")
    ax.set_title("Median and IQR over seeds (paper circuit)", loc="left", fontsize=9.5, color=INK)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3), fontsize=8.5)
    ax.set_xlim(0, 100000)

    rng = np.random.default_rng(0)
    for i, v in enumerate("ABCD"):
        e = np.array(stats[v]["vals"])
        bx.scatter(i + rng.uniform(-0.12, 0.12, len(e)), e, s=22, color=COL[v], alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
        bx.hlines(stats[v]["median"], i - 0.25, i + 0.25, color=INK, lw=1.6, zorder=4)
    bx.set_yscale("log"); bx.set_xticks(range(4)); bx.set_xticklabels(list("ABCD"))
    bx.set_ylabel("final relative L2 error"); bx.set_title("Final error per seed (bar = median)", loc="left", fontsize=9.5, color=INK)
    fig.savefig(os.path.join(HERE, "step5_ablation.png"), dpi=200, bbox_inches="tight", facecolor="white")
    print("saved")
