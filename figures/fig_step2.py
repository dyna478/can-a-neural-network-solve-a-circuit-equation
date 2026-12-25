"""Step 2 figure: simulator, validation and the three damping regimes.  Run: python figures/fig_step2.py"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sim import (PAPER, T_END, R_for_zeta, add_noise, closed_form, derived, make_rng,
                 simulate, simulate_dimensionless)

R, L, C = PAPER["R"], PAPER["L"], PAPER["C"]
d = derived(R, L, C)
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.axisbelow": True})

fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))

# (a) the paper's circuit: exact curve, decay envelope, 2% noisy samples (seed 0)
t, v, dv = simulate(R, L, C, n=2001)
ts, vs, _ = simulate(R, L, C, n=301)
noisy = add_noise(vs, 0.02, make_rng(0))
env = np.exp(-d["alpha"] * t)
ax[0].plot(ts * 1e3, noisy, ".", ms=3, color=BASE, label="noisy samples (2%)")
ax[0].plot(t * 1e3, v, color=BLUE, lw=1.8, label="v(t), simulator")
ax[0].plot(t * 1e3, env, "--", color=INK2, lw=1, label="envelope e$^{-\\alpha t}$")
ax[0].plot(t * 1e3, -env, "--", color=INK2, lw=1)
ax[0].set_xlabel("time (ms)")
ax[0].set_ylabel("capacitor voltage v (V)")
ax[0].set_title("paper circuit: $\\zeta$=0.2, period 6.41 ms", fontsize=8.5, color=INK2)
ax[0].legend(fontsize=7, loc="upper right")

# (b) validation: simulator minus closed form
err = np.abs(v - closed_form(t, R, L, C)[0])
ax[1].semilogy(t * 1e3, np.maximum(err, 1e-17), color=ORANGE, lw=1.4)
ax[1].set_xlabel("time (ms)")
ax[1].set_ylabel("|simulator $-$ closed form| (V)")
ax[1].set_title("validation: error ~1e-11 at its worst", fontsize=8.5, color=INK2)
ax[1].set_ylim(1e-16, 1e-9)

# (c) dimensionless form: three regimes, x(tau); the only parameter is zeta
for z, c, ls, lab in [(0.2, BLUE, "-", "$\\zeta$=0.2 underdamped (paper)"), (1.0, ORANGE, "--", "$\\zeta$=1 critical"),
                      (2.0, AQUA, ":", "$\\zeta$=2 overdamped")]:
    tau, x, _ = simulate_dimensionless(z, 20.0, n=1500)
    ax[2].plot(tau, x, color=c, ls=ls, lw=2, label=lab)
ax[2].set_xlabel("$\\tau = \\omega_0 t$")
ax[2].set_ylabel("$x = v / v_0$")
ax[2].set_title("dimensionless: x'' + 2$\\zeta$x' + x = 0", fontsize=8.5, color=INK2)
ax[2].legend(fontsize=7, loc="upper right")

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "step2_simulator.png")
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("saved", out)
