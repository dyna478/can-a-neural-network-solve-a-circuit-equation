"""Step 3b: SINDy baseline, written out explicitly (STLSQ) so every choice is visible.

State (v, iL), true model (what SINDy should find):
    v'  = -a v - (1/C) iL + (1/C) i_s        a = 1/(RC)
    iL' = (1/L) v
Variables are scaled FROM THE DATA (Vs = max|v|, Is = max|iL|, Ts = 1/w_est, w_est from the FFT peak),
never from the true parameters. Library: all monomials up to degree 2 in (v, iL) plus a constant
(+ the control i_s when it is present) -> the true model uses 3 (free) or 4 (driven) of the 12-13 columns.

Derivative modes
  "fd"       : Savitzky-Golay smoothed derivative (window 21, order 3), regress  X' = Theta xi
  "integral" : integrate both sides (cumulative trapezoid), regress  X(tau) - c = int Theta xi dtau
               (c = free intercept, so the noisy first sample is not used as an initial value)
Voltage-only variant: library [v, v'] -> v'' = -a v' - b v (derivatives of v from Savitzky-Golay).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.signal import savgol_filter

from data import A_TRUE, B_TRUE, C0, L0, R0, rel_err, rel_l2
from sim import V0, simulate

warnings.filterwarnings("ignore")
THRESH = 0.1          # STLSQ threshold on SCALED coefficients (all true ones are O(1))
SG_WIN, SG_ORD = 21, 3
NAMES = ["1", "v", "i", "v^2", "v*i", "i^2"]


def _theta(V, I, U=None):
    cols = [np.ones_like(V), V, I, V * V, V * I, I * I]
    names = list(NAMES)
    if U is not None:
        cols.append(U)
        names.append("u")
    return np.column_stack(cols), names


def stlsq(A, y, thresh=THRESH, iters=10, free=()):
    """Sequentially thresholded least squares. Columns in `free` are never thresholded (intercept)."""
    xi = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(iters):
        small = (np.abs(xi) < thresh)
        small[list(free)] = False
        xi[small] = 0.0
        big = ~small
        if big.sum() == 0:
            break
        xi[big] = np.linalg.lstsq(A[:, big], y, rcond=None)[0]
    return xi


def scales(d):
    t, v, i = d["t"], d["v"], d["iL"]
    Vs, Is = np.max(np.abs(v)), np.max(np.abs(i))
    dt = t[1] - t[0]
    spec = np.abs(np.fft.rfft(v - np.mean(v), n=8 * len(v)))
    w_est = 2 * np.pi * np.fft.rfftfreq(8 * len(v), dt)[np.argmax(spec)]
    return Vs, Is, 1.0 / w_est


def _simulate_learned(xi_v, xi_i, d, Vs, Is, Ts, uf=None):
    """Integrate the identified model in scaled variables from the (known) initial state, back to v(t)."""
    t = d["t"]
    tau = t / Ts
    i0 = d["iL_clean"][0]

    def rhs(s, X):
        u = 0.0 if uf is None else uf(s * Ts) / Is
        th, _ = _theta(np.array([X[0]]), np.array([X[1]]), None if uf is None else np.array([u]))
        return [float(th[0] @ xi_v), float(th[0] @ xi_i)]

    sol = solve_ivp(rhs, (0, tau[-1]), [V0 / Vs, i0 / Is], t_eval=tau, method="LSODA", rtol=1e-9, atol=1e-12)
    if (not sol.success) or sol.y.shape[1] != len(tau) or not np.all(np.isfinite(sol.y)):
        return None
    return Vs * sol.y[0]


def run_vi(d, mode="fd", with_control=False):
    """SINDy on (v, iL) [+ control]. Returns recovered parameters, support check, state error."""
    t = d["t"]
    Vs, Is, Ts = scales(d)
    V, I = d["v"] / Vs, d["iL"] / Is
    tau = t / Ts
    # Control: the source current i_s(t) is a known, controlled input, scaled with Is
    U = d["u"] / Is if with_control else None
    TH, names = _theta(V, I, U)
    if mode == "fd":
        h = tau[1] - tau[0]
        dV = savgol_filter(V, SG_WIN, SG_ORD, deriv=1, delta=h)
        dI = savgol_filter(I, SG_WIN, SG_ORD, deriv=1, delta=h)
        xi_v, xi_i = stlsq(TH, dV), stlsq(TH, dI)
    else:
        IT = cumulative_trapezoid(TH, tau, axis=0, initial=0.0)        # int Theta dtau, column by column
        A = np.column_stack([np.ones_like(tau), IT])            # free intercept (not thresholded)
        xv = stlsq(A, V, free=(0,))
        xi_ = stlsq(A, I, free=(0,))
        xi_v, xi_i = xv[1:], xi_[1:]
    support_ok = (set(np.flatnonzero(xi_v)) == ({1, 2, 6} if with_control else {1, 2}) and
                  set(np.flatnonzero(xi_i)) == {1})
    # map scaled coefficients back to physical parameters
    a = -xi_v[1] / Ts
    invC = -xi_v[2] * Vs / (Ts * Is)
    invL = xi_i[1] * Is / (Ts * Vs)
    out = dict(support_ok=bool(support_ok), n_terms=int(np.count_nonzero(xi_v) + np.count_nonzero(xi_i)))
    ok = (a > 0) and (invC > 0) and (invL > 0)
    if ok:
        C, L = 1.0 / invC, 1.0 / invL
        R = 1.0 / (a * C)
        out.update(R=R, L=L, C=C, a=a, b=invL * invC, errs=dict(R=rel_err(R, R0), L=rel_err(L, L0), C=rel_err(C, C0),
                                                                a=rel_err(a, A_TRUE), b=rel_err(invL * invC, B_TRUE)))
    else:
        out.update(errs=dict(R=np.nan, L=np.nan, C=np.nan, a=np.nan, b=np.nan))
    uf = None
    if with_control and d["drive"] is not None:
        F, w = d["drive"]
        uf = lambda s: (F / w) * np.sin(w * s)                  # noqa: E731
    vs = _simulate_learned(xi_v, xi_i, d, Vs, Is, Ts, uf)
    out["state_err"] = rel_l2(vs, d["v_clean"]) if vs is not None else np.nan
    return out


def run_v_only(d, mode="fd"):
    """SINDy on v alone: v'' = -a v' - b v. Only a = 1/(RC), b = 1/(LC) can come out.

    fd       : Savitzky-Golay v, v', v'' (window 31) then least squares
    integral : integrate twice, v = c0 + c1*tau - a*int(v) - b*iint(v)   (c0, c1 free: no derivative, no initial values)
    """
    t, v = d["t"], d["v"]
    Vs, _, Ts = scales(d)
    V, tau = v / Vs, t / Ts
    h = tau[1] - tau[0]
    if mode == "fd":
        V0s = savgol_filter(V, 31, SG_ORD, deriv=0, delta=h)
        V1 = savgol_filter(V, 31, SG_ORD, deriv=1, delta=h)
        V2 = savgol_filter(V, 31, SG_ORD, deriv=2, delta=h)
        xi = np.linalg.lstsq(np.column_stack([V1, V0s]), V2, rcond=None)[0]      # v'' = xi0 v' + xi1 v
        a, b = -xi[0] / Ts, -xi[1] / Ts**2
    else:
        I1 = cumulative_trapezoid(V, tau, initial=0.0)
        I2 = cumulative_trapezoid(I1, tau, initial=0.0)
        c = np.linalg.lstsq(np.column_stack([np.ones_like(tau), tau, I1, I2]), V, rcond=None)[0]
        a, b = -c[2] / Ts, -c[3] / Ts**2
    ok = (a > 0) and (b > 0)
    errs = dict(R=np.nan, L=np.nan, C=np.nan, a=rel_err(a, A_TRUE) if ok else np.nan,
                b=rel_err(b, B_TRUE) if ok else np.nan)
    # state error: v from the identified 2nd-order ODE with known v(0)=V0, v'(0)=0
    sol = solve_ivp(lambda s, y: [y[1], -a * y[1] - b * y[0]], (0, t[-1]), [V0, 0.0], t_eval=t, method="LSODA",
                    rtol=1e-9, atol=1e-12) if ok else None
    se = rel_l2(sol.y[0], d["v_clean"]) if (sol is not None and sol.success) else np.nan
    return dict(errs=errs, state_err=se, a=a, b=b)


if __name__ == "__main__":
    from data import make_dataset
    for sigma in (0.0, 0.01, 0.05):
        d = make_dataset(0, sigma)
        dd = make_dataset(0, sigma, drive=(2e-2, 900.0))
        print("--- sigma = %.2f" % sigma)
        for label, res in [("(v,iL) fd        ", run_vi(d, "fd")), ("(v,iL) integral  ", run_vi(d, "integral")),
                           ("(v,iL) driven fd ", run_vi(dd, "fd", True)),
                           ("(v,iL) driven int", run_vi(dd, "integral", True)),
                           ("v only fd        ", run_v_only(d))]:
            e = res["errs"]
            print("%s support=%s state_err=%.2e  " % (label, res.get("support_ok", "-"), res["state_err"]) +
                  " ".join("%s=%.1e" % (k, e[k]) for k in ("R", "L", "C", "a", "b")))
