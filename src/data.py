"""Step 3: one dataset generator shared by ALL methods (same data, same noise, same seed).

Free decay of the paper's parallel RLC circuit, sampled on n uniform points of [0, T].
Observables:  v(t)  (capacitor voltage)   and   iL(t) = -C v' - v/R  (inductor current).
Noise is added independently to each observable: y + sigma * max|y| * N(0,1).
"""
from __future__ import annotations

import numpy as np

from sim import PAPER, T_END, V0, DV0, add_noise, make_rng, simulate

R0, L0, C0 = PAPER["R"], PAPER["L"], PAPER["C"]
A_TRUE = 1.0 / (R0 * C0)          # 1/(RC) = 400 s^-1      (only v-only identifiable quantity #1)
B_TRUE = 1.0 / (L0 * C0)          # 1/(LC) = 1e6 s^-2      (only v-only identifiable quantity #2)


def make_dataset(seed: int, sigma: float, n: int = 400, R=R0, L=L0, C=C0, drive=None, T: float = T_END):
    """Return dict with t, v (noisy), iL (noisy), clean versions, and the true parameters.

    drive = (F, w): a sinusoidal current source i_s(t) = (F/w) sin(w t), so f = i_s' = F cos(w t) enters
    C v'' + v'/R + v/L = f.  Then  C v' + v/R + iL = i_s  gives  iL = i_s - C v' - v/R.
    The source current i_s is returned (noise-free: a known, controlled input) as 'u'.
    drive = None is free decay (u = 0).
    """
    if drive is None:
        f, u = None, np.zeros(n)
    else:
        F, w = drive
        f = lambda s: F * np.cos(w * s)                      # noqa: E731
    t, v, dv = simulate(R, L, C, v0=V0, dv0=DV0, T=T, n=n, f=f)
    if drive is not None:
        u = (drive[0] / drive[1]) * np.sin(drive[1] * t)
    iL = u - C * dv - v / R
    rng = make_rng(seed)
    return dict(t=t, v=add_noise(v, sigma, rng), iL=add_noise(iL, sigma, rng), u=u,
                v_clean=v, iL_clean=iL, dv_clean=dv, sigma=sigma, seed=seed, R=R, L=L, C=C, drive=drive)


def rel_l2(pred, ref):
    """relative L2 error  ||pred - ref|| / ||ref||"""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def rel_err(est, true):
    return float(abs(est - true) / abs(true))
