"""Step 3a: nonlinear curve-fit baseline.

Model: closed-form free-decay solution v(t; R, L, C) with v0 = 1, dv0 = 0 known.
Parameters are fitted in LOG space (positivity, and R, L, C span many decades) from random starts
drawn log-normally around the truth (sigma_log = 0.5, i.e. a factor ~1.6).

Two cases:
  "V"  : only v(t) observed.    v depends on (R, L, C) only through a = 1/(RC), b = 1/(LC)
         -> R, L, C individually are NOT identifiable (scaling symmetry (kR, kL, C/k)).
  "VI" : v(t) and iL(t) observed. iL = -C v' - v/R changes under the symmetry -> R, L, C identifiable.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

from data import A_TRUE, B_TRUE, C0, L0, R0, rel_err
from sim import V0, DV0, closed_form

TRUE = np.array([R0, L0, C0])
BOUND = np.log(1000.0)


def _model(theta_log, t):
    R, L, C = np.exp(theta_log)
    v, dv = closed_form(t, R, L, C, V0, DV0)
    return v, -C * dv - v / R


def fit(data, case: str = "V", start_seed: int = 0, sigma_log: float = 0.5):
    """Least squares on log(R, L, C). Residuals are scaled by each signal's peak so v and iL weigh equally."""
    t, vm, im = data["t"], data["v"], data["iL"]
    sv, si = np.max(np.abs(vm)), np.max(np.abs(im))
    rng = np.random.default_rng(10_000 + start_seed)
    x0 = np.log(TRUE) + sigma_log * rng.standard_normal(3)

    def resid(x):
        v, i = _model(x, t)
        r = (v - vm) / sv
        return r if case == "V" else np.concatenate([r, (i - im) / si])

    try:
        lo, hi = np.log(TRUE) - BOUND, np.log(TRUE) + BOUND          # +-3 decades around the truth
        sol = least_squares(resid, x0, method="trf", bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14,
                            max_nfev=4000, x_scale=1.0)
        R, L, C = np.exp(sol.x)
        cost = float(sol.cost)
    except Exception:                       # numerical blow-up from a very bad start
        R, L, C, cost = np.nan, np.nan, np.nan, np.nan
    return dict(R=R, L=L, C=C, a=1 / (R * C), b=1 / (L * C), cost=cost, x0=np.exp(x0))


def errors(est):
    """Relative errors of R, L, C and of the two v-only identifiable combinations a, b."""
    return dict(R=rel_err(est["R"], R0), L=rel_err(est["L"], L0), C=rel_err(est["C"], C0),
                a=rel_err(est["a"], A_TRUE), b=rel_err(est["b"], B_TRUE))


if __name__ == "__main__":
    from data import make_dataset
    for sigma in (0.0, 0.01):
        d = make_dataset(0, sigma)
        for case in ("V", "VI"):
            rows = [errors(fit(d, case, s)) for s in range(10)]
            med = {k: np.nanmedian([r[k] for r in rows]) for k in rows[0]}
            print("sigma=%.2f case=%-2s  median rel.err  " % (sigma, case) +
                  "  ".join("%s=%.2e" % (k, v) for k, v in med.items()))
