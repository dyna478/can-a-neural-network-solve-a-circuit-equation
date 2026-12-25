"""Step 2: ground-truth simulator for the paper's PARALLEL RLC circuit.

Equation for the capacitor voltage v(t)   (arXiv 2511.00043, Section 2.1.4):

    C v'' + v'/R + v/L = f(t),        v(0) = v0,  v'(0) = dv0

Dimensionless form with tau = w0 * t and x = v / v0:

    x'' + 2 zeta x' + x = g(tau),     w0 = 1/sqrt(L C),   zeta = (1/(2R)) sqrt(L/C)

Conventions
-----------
* float64 everywhere (the physical time scales make float32 a hidden source of failures).
* SI units (ohm, henry, farad, second, volt). The paper gives no units: this is an assumption.
* The paper does NOT state initial conditions or the time span. v0 = 1, dv0 = 0 and
  T_END = 0.03 s (about 4.7 periods) are OUR assumptions (see notes/step1).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# Paper, Example 1 (parameters as extracted; units assumed SI).
PAPER = dict(R=20000.0, L=8.0, C=0.125e-6)

# Our assumptions (NOT from the paper): free decay from a charged capacitor, 0.03 s window.
V0, DV0, T_END = 1.0, 0.0, 0.03


# --------------------------------------------------------------------------------------
# Physics helpers
# --------------------------------------------------------------------------------------
def derived(R: float, L: float, C: float) -> dict:
    """Natural frequency, damping rate, damping ratio, quality factor, damped frequency, period."""
    w0 = 1.0 / np.sqrt(L * C)
    alpha = 1.0 / (2.0 * R * C)
    zeta = alpha / w0
    out = dict(w0=w0, alpha=alpha, zeta=zeta, Q=1.0 / (2.0 * zeta))
    if zeta < 1.0:
        out["wd"] = float(np.sqrt(w0**2 - alpha**2))
        out["period"] = float(2.0 * np.pi / out["wd"])
    else:
        out["wd"], out["period"] = float("nan"), float("inf")
    return out


def R_for_zeta(zeta: float, L: float, C: float) -> float:
    """Resistance that gives a chosen damping ratio in the PARALLEL circuit (larger R = less damping)."""
    return 0.5 * np.sqrt(L / C) / zeta


# --------------------------------------------------------------------------------------
# Closed form (free decay, f = 0), all three regimes
# --------------------------------------------------------------------------------------
def closed_form(t, R: float, L: float, C: float, v0: float = V0, dv0: float = DV0):
    """Exact v(t) and v'(t) for f = 0. Handles underdamped, critically damped and overdamped."""
    t = np.asarray(t, dtype=np.float64)
    d = derived(R, L, C)
    w0, a, z = d["w0"], d["alpha"], d["zeta"]
    if np.isclose(z, 1.0, rtol=1e-9, atol=0.0):                      # critical: v = e^{-a t}(A + B t)
        A, B = v0, dv0 + a * v0
        e = np.exp(-a * t)
        return e * (A + B * t), e * (B - a * A - a * B * t)
    if z < 1.0:                                                      # underdamped
        wd = d["wd"]
        A, B = v0, (dv0 + a * v0) / wd
        e = np.exp(-a * t)
        c, s = np.cos(wd * t), np.sin(wd * t)
        return e * (A * c + B * s), e * ((-a * A + B * wd) * c + (-a * B - A * wd) * s)
    beta = np.sqrt(a**2 - w0**2)                                     # overdamped: two real decay rates
    s1, s2 = -a + beta, -a - beta
    c1, c2 = (dv0 - s2 * v0) / (s1 - s2), (s1 * v0 - dv0) / (s1 - s2)
    e1, e2 = np.exp(s1 * t), np.exp(s2 * t)
    return c1 * e1 + c2 * e2, c1 * s1 * e1 + c2 * s2 * e2


# --------------------------------------------------------------------------------------
# Numerical simulator in physical units
# --------------------------------------------------------------------------------------
def _rhs(t, y, R, L, C, f):
    drive = 0.0 if f is None else f(t)
    return [y[1], (drive - y[1] / R - y[0] / L) / C]


def simulate(R: float, L: float, C: float, v0: float = V0, dv0: float = DV0,
             T: float = T_END, n: int = 2001, f=None, rtol: float = 1e-11, atol: float = 1e-14):
    """Integrate C v'' + v'/R + v/L = f(t) with DOP853. Returns t, v, dv on n uniform points in [0, T].

    f is an optional callable f(t) -> float (driven circuit); f = None means free decay.
    """
    t = np.linspace(0.0, T, n)
    sol = solve_ivp(_rhs, (0.0, T), [v0, dv0], t_eval=t, args=(R, L, C, f),
                    method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return t, sol.y[0], sol.y[1]


# --------------------------------------------------------------------------------------
# Dimensionless form: the only parameter left is zeta
# --------------------------------------------------------------------------------------
def simulate_dimensionless(zeta: float, tau_end: float, n: int = 2001,
                           x0: float = 1.0, dx0: float = 0.0, g=None,
                           rtol: float = 1e-11, atol: float = 1e-14):
    """Integrate x'' + 2 zeta x' + x = g(tau) directly in (tau, x). Returns tau, x, dx."""
    tau = np.linspace(0.0, tau_end, n)

    def rhs(s, y):
        return [y[1], (0.0 if g is None else g(s)) - 2.0 * zeta * y[1] - y[0]]

    sol = solve_ivp(rhs, (0.0, tau_end), [x0, dx0], t_eval=tau, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return tau, sol.y[0], sol.y[1]


def to_dimensionless(t, v, dv, w0: float, v0: float = V0):
    """(t, v, v') in physical units -> (tau, x, x') with tau = w0 t, x = v / v0."""
    return w0 * np.asarray(t), np.asarray(v) / v0, np.asarray(dv) / (v0 * w0)


def from_dimensionless(tau, x, dx, w0: float, v0: float = V0):
    """(tau, x, x') -> (t, v, v') in physical units."""
    return np.asarray(tau) / w0, v0 * np.asarray(x), v0 * w0 * np.asarray(dx)


# --------------------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------------------
def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def add_noise(y, sigma: float, rng: np.random.Generator):
    """y_noisy = y + sigma * max|y| * N(0, 1).  sigma is a fraction of the signal's peak amplitude,
    so noise levels are comparable across signals with different units."""
    y = np.asarray(y, dtype=np.float64)
    return y + sigma * np.max(np.abs(y)) * rng.standard_normal(y.shape)
