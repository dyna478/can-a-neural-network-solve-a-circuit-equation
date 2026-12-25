"""Step 6: identifiability of (R, L, C) from the free decay of the parallel RLC circuit.

Model:  C v'' + v'/R + v/L = 0,  v(0)=1, v'(0)=0.     v(t) = F(t; a, b)  with  a = 1/(RC),  b = 1/(LC).
=> from v(t) alone only (a, b) can be identified; (R, L, C) -> (kR, kL, C/k) leaves a and b, hence v, unchanged.
The inductor current  iL = -C v' - v/R  scales as iL -> iL/k under that map, so measuring (v, iL) breaks the symmetry.

Everything below is numerical (central differences on log-parameters, float64), cross-checked by Monte-Carlo fits.
Noise model: Gaussian, sigma = 1% of the max |signal|, N uniform samples on [0, T], T = 2 pi n_osc / w0.
"""
from __future__ import annotations

import json
import os

import numpy as np

from sim import closed_form
from pinn2 import make_problem

SIGMA = 0.01
N = 200


def signals(theta, t, which):
    """theta = log(R, L, C).  which: 'v' or 'v+iL'.  Returns stacked signal."""
    R, L, C = np.exp(theta)
    v, dv = closed_form(t, R, L, C, 1.0, 0.0)
    if which == "v":
        return v
    iL = -C * dv - v / R
    return np.concatenate([v, iL])


def jacobian(theta, t, which, h=1e-5):
    cols = []
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        cols.append((signals(theta + e, t, which) - signals(theta - e, t, which)) / (2 * h))
    return np.stack(cols, axis=1)


def weights(theta, t, which):
    s = signals(theta, t, which)
    if which == "v":
        return np.full(len(s), 1.0 / (SIGMA * np.max(np.abs(s))))
    n = len(t)
    return np.concatenate([np.full(n, 1.0 / (SIGMA * np.max(np.abs(s[:n])))), np.full(n, 1.0 / (SIGMA * np.max(np.abs(s[n:]))))])


def fim(theta, t, which):
    J = jacobian(theta, t, which) * weights(theta, t, which)[:, None]
    return J.T @ J, J


def ab_fim(theta, t):
    """FIM for (log a, log b) from v alone: chain rule J_ab = J_theta @ pinv(dab/dtheta)... done directly instead:
    log a = -(log R + log C), log b = -(log L + log C). Pick the section C = const (v is invariant along the orbit)."""
    # Reparametrise theta = (log R, log L, log C0) with log C0 fixed: theta_ab = (log a, log b) -> R = 1/(a C0), L = 1/(b C0)
    R, L, C = np.exp(theta)
    a, b = 1 / (R * C), 1 / (L * C)
    out = []
    for k in range(2):
        h = 1e-5
        da = np.array([h if k == 0 else 0.0, h if k == 1 else 0.0])
        vals = []
        for sgn in (+1, -1):
            a2, b2 = a * np.exp(sgn * da[0]), b * np.exp(sgn * da[1])
            vals.append(signals(np.log([1 / (a2 * C), 1 / (b2 * C), C]), t, "v"))
        out.append((vals[0] - vals[1]) / (2 * h))
    J = np.stack(out, axis=1) * weights(theta, t, "v")[:, None]
    return J.T @ J


def crb_std(F, idx=None):
    """sqrt(diag(F^-1)) = lower bound on the relative std of each (log-)parameter."""
    return np.sqrt(np.diag(np.linalg.inv(F)))


def case(zeta, n_osc, w0=1000.0, C=0.125e-6):
    R, L, C, T = make_problem(w0, zeta, n_osc, C)
    t = np.linspace(0, T, N)
    return np.log([R, L, C]), t, T


if __name__ == "__main__":
    os.makedirs("results/step6", exist_ok=True)
    out = {}
    # ---- 1. the paper circuit: singular values of the Jacobian ----
    theta, t, T = case(0.2, 0.03 * 1000 / (2 * np.pi))
    for which in ("v", "v+iL"):
        F, J = fim(theta, t, which)
        U, S, Vt = np.linalg.svd(J, full_matrices=False)
        print(which, "singular values", S, " weakest direction (log R, log L, log C):", np.round(Vt[-1], 3))
        out[which] = dict(singular_values=S.tolist(), weakest_direction=Vt[-1].tolist())
    # ---- 2. CRB for the paper circuit ----
    Fv = fim(theta, t, "v")[0]
    Fvi = fim(theta, t, "v+iL")[0]
    out["paper_crb_vil"] = crb_std(Fvi).tolist()      # relative std of R, L, C
    out["paper_crb_ab_from_v"] = crb_std(ab_fim(theta, t)).tolist()
    print("CRB rel. std (R, L, C) from (v, iL):", np.round(crb_std(Fvi), 5))
    print("CRB rel. std (a, b)    from v      :", np.round(crb_std(ab_fim(theta, t)), 5))
    print("F(v) eigenvalues", np.linalg.eigvalsh(Fv))
    # ---- 3. map over damping ratio and window length ----
    ZET = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 0.95, 1.05, 1.5, 2.5, 5.0]
    NOSC = [0.25, 0.5, 1, 2, 4.77, 8]
    M = {k: np.full((len(ZET), len(NOSC)), np.nan) for k in ("a", "b", "R_vil", "L_vil", "C_vil")}
    for i, z in enumerate(ZET):
        for j, n in enumerate(NOSC):
            th, tt, _ = case(z, n)
            try:
                s_ab = crb_std(ab_fim(th, tt))
                s_rlc = crb_std(fim(th, tt, "v+iL")[0])
                M["a"][i, j], M["b"][i, j] = s_ab
                M["R_vil"][i, j], M["L_vil"][i, j], M["C_vil"][i, j] = s_rlc
            except np.linalg.LinAlgError:
                pass
    out["map"] = dict(zeta=ZET, n_osc=NOSC, **{k: v.tolist() for k, v in M.items()})
    json.dump(out, open("results/step6/identifiability.json", "w"), indent=1)
    np.set_printoptions(precision=3, suppress=False, linewidth=160)
    print("CRB relative std of a  (rows zeta, cols n_osc)\n", M["a"])
    print("CRB relative std of R from (v,iL)\n", M["R_vil"])
