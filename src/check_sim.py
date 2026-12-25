"""Step 2 'done when' checks. Run:  python src/check_sim.py   (exit code 0 = all pass)."""
import sys

import numpy as np

from sim import (PAPER, T_END, V0, DV0, R_for_zeta, add_noise, closed_form, derived,
                 from_dimensionless, make_rng, simulate, simulate_dimensionless, to_dimensionless)

R, L, C = PAPER["R"], PAPER["L"], PAPER["C"]
results = []


def check(name, ok, detail):
    results.append(ok)
    print(("PASS  " if ok else "FAIL  ") + name + "   " + detail)


def rel_err(a, b):
    """max |a - b| / max |b|"""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# 1. derived quantities of the paper's circuit (hand calculation: w0 = 1000, alpha = 200, zeta = 0.2)
d = derived(R, L, C)
ok = np.isclose(d["w0"], 1000.0) and np.isclose(d["alpha"], 200.0) and np.isclose(d["zeta"], 0.2)
check("paper circuit: w0=1000, alpha=200, zeta=0.2", ok,
      "w0=%.6g alpha=%.6g zeta=%.6g wd=%.2f period=%.3f ms" % (d["w0"], d["alpha"], d["zeta"], d["wd"], 1e3 * d["period"]))

# 2. numerical simulator vs closed form, all three regimes (R chosen through zeta)
for z, label in [(0.2, "paper, underdamped"), (0.02, "lightly damped"), (1.0, "critical"), (2.0, "overdamped")]:
    Rz = R if z == 0.2 else R_for_zeta(z, L, C)
    t, v, dv = simulate(Rz, L, C)
    ve, dve = closed_form(t, Rz, L, C)
    e1, e2 = rel_err(v, ve), rel_err(dv, dve)
    check("simulator vs closed form, zeta=%.2f (%s)" % (z, label), max(e1, e2) < 1e-9,
          "rel.err v=%.1e  v'=%.1e   (limit 1e-9)" % (e1, e2))

# 3. dimensionless simulator reproduces the dimensional one after rescaling
t, v, dv = simulate(R, L, C)
tau, x, dx = simulate_dimensionless(d["zeta"], d["w0"] * T_END)
t2, v2, dv2 = from_dimensionless(tau, x, dx, d["w0"])
e1, e2 = rel_err(v2, v), rel_err(dv2, dv)
check("dimensionless -> physical equals physical", max(e1, e2) < 1e-8 and np.allclose(t2, t),
      "rel.err v=%.1e  v'=%.1e   (limit 1e-8)" % (e1, e2))
tau3, x3, dx3 = to_dimensionless(t, v, dv, d["w0"])
e1 = rel_err(x3, x)
check("physical -> dimensionless equals dimensionless", e1 < 1e-8 and np.allclose(tau3, tau), "rel.err x=%.1e" % e1)

# 4. energy never increases for f = 0:  E = C v^2/2 + L iL^2/2,  iL = -C v' - v/R,  dE/dt = -v^2/R
iL = -C * dv - v / R
E = 0.5 * C * v**2 + 0.5 * L * iL**2
check("energy non-increasing (f = 0)", bool(np.all(np.diff(E) <= 1e-12 * E[0])),
      "E(T)/E(0) = %.3e" % (E[-1] / E[0]))

# 4b. driven circuit: after the transient dies out, v(t) must match the steady-state phasor solution
#     C v'' + v'/R + v/L = F cos(w t)   ->   v_ss = Re[ (F/C) e^{iwt} / (w0^2 - w^2 + 2i alpha w) ]
F, w = 1e-4, 900.0
tt, vd, _ = simulate(R, L, C, T=0.2, n=4001, f=lambda s: F * np.cos(w * s))
vss = np.real((F / C) * np.exp(1j * w * tt) / (d["w0"] ** 2 - w**2 + 2j * d["alpha"] * w))
late = tt > 0.16                                     # transient e^{-alpha t} < e^{-32} here
e1 = float(np.max(np.abs(vd[late] - vss[late])) / np.max(np.abs(vss)))
check("driven circuit matches steady-state phasor solution", e1 < 1e-8, "rel.err=%.1e (limit 1e-8)" % e1)

# 5. noise: right standard deviation, reproducible with a seed
y = np.sin(np.linspace(0, 40 * np.pi, 200000))
yn = add_noise(y, 0.05, make_rng(0))
std = float(np.std(yn - y))
check("noise std = sigma * max|y|", abs(std - 0.05) / 0.05 < 0.02, "measured %.4f, expected 0.0500" % std)
check("noise reproducible with a seed", np.array_equal(add_noise(y, 0.05, make_rng(1)), add_noise(y, 0.05, make_rng(1))),
      "same seed gives identical samples")

print("\n%d/%d checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
