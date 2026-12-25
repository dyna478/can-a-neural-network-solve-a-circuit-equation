"""Timing for classical solvers on the coupled dimensionless RLC ladder."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

SCRIPT_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path.insert(0, SCRIPT_DIR)
from ladder import exact, init_state, matrices
from sim import PAPER, T_END


ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
OUT = os.path.join(ROOT, "results", "ladder")


def median_expm_seconds(N, tau, A, x0):
    samples = []
    reference = None
    for _ in range(5):
        t0 = time.perf_counter()
        reference = exact(N, tau, A, x0)
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples)), reference


def median_solve_ivp_seconds(A, x0, tau_end, tau, method):
    samples = []
    sol = None
    rhs = lambda _, x: A @ x
    for _ in range(3):
        t0 = time.perf_counter()
        sol = solve_ivp(rhs, (0.0, tau_end), x0, t_eval=tau, method=method,
                        rtol=1e-6, atol=1e-10)
        samples.append(time.perf_counter() - t0)
    if not sol.success:
        raise RuntimeError("%s failed: %s" % (method, sol.message))
    return float(np.median(samples)), sol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100, 200])
    args = ap.parse_args()

    R, L, C = PAPER["R"], PAPER["L"], PAPER["C"]
    rows = []
    print("N  dim  method   seconds       nfev  rel_l2")
    print("-- ---- -------- ------------ ----- --------")
    for N in args.N:
        A, _, w0, zeta, kappa = matrices(N, R, L, C, Rc=R)
        tau_end = w0 * T_END
        tau = np.linspace(0.0, tau_end, 1000)
        x0 = init_state(N, zeta, kappa)

        expm_seconds, reference = median_expm_seconds(N, tau, A, x0)
        rows.append(dict(N=N, dim=2 * N, method="expm", seconds=expm_seconds,
                         nfev=0, rel_l2=0.0))
        print("%-3d %-4d expm     %.6e     0  %.2e" % (N, 2 * N, expm_seconds, 0.0))

        for method in ("RK45", "Radau", "LSODA"):
            seconds, sol = median_solve_ivp_seconds(A, x0, tau_end, tau, method)
            rel_l2 = float(np.linalg.norm(sol.y.T - reference) / np.linalg.norm(reference))
            rows.append(dict(N=N, dim=2 * N, method=method, seconds=seconds,
                             nfev=int(sol.nfev), rel_l2=rel_l2))
            print("%-3d %-4d %-8s %.6e %5d  %.2e" % (
                N, 2 * N, method, seconds, int(sol.nfev), rel_l2))

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "classical_timing.json")
    with open(path, "w") as fh:
        json.dump(rows, fh)
    print("wrote %s" % path)


if __name__ == "__main__":
    main()
