"""Extra experiment 2: HIGH DIMENSION.  A chain of N identical parallel RLC circuits coupled by resistors Rc.
State = (v_1..v_N, iL_1..iL_N)  ->  2N unknowns (N = 1 is exactly our single parallel RLC circuit).

    C v_k' = -v_k/R - iL_k + (v_{k-1} - 2 v_k + v_{k+1})/Rc      (open ends: Neumann)
    L iL_k' = v_k

Dimensionless (tau = w0 t, y = iL / (v0 sqrt(C/L))):   x' = -2 zeta x - y + kappa * Lap x ,   y' = x,   kappa = sqrt(L/C)/Rc.
Reference = matrix exponential of the linear system (exact up to rounding).
Initial state: v_1(0) = 1, other v_k(0) = 0, iL(0) chosen so that v_k'(0) = 0 (as for the single circuit).  Window: the paper's (tau_end = w0 * 0.03).

Variants (same optimiser recipe for all: Adam lr 1e-3 -> 1e-5, then L-BFGS):
  A  raw units (t in s, v in V, iL in A), network input t
  B  dimensionless
  G  dimensionless + Fourier features of tau (sin/cos(2 pi j tau / tau_end), j = 1..J)

  python src/ladder.py --quick
  python src/ladder.py --N 1 2 5 10 --variants A B G --seeds 0 1 --workers 2
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(__file__))
from sim import PAPER, T_END, derived, R_for_zeta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "ladder")


def lap(N):
    M = -2.0 * np.eye(N) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
    if N > 1:
        M[0, 0] = M[-1, -1] = -1.0
    else:
        M[0, 0] = 0.0
    return M


def matrices(N, R, L, C, Rc):
    """Dimensionless A (2N x 2N) and raw-unit A_raw, plus w0, zeta, kappa."""
    w0, zeta = 1 / np.sqrt(L * C), 0.5 * np.sqrt(L / C) / R
    kappa = np.sqrt(L / C) / Rc
    Lp, I = lap(N), np.eye(N)
    A = np.block([[-2 * zeta * I + kappa * Lp, -I], [I, np.zeros((N, N))]])
    Araw = np.block([[(-I / R + Lp / Rc) / C, -I / C], [I / L, np.zeros((N, N))]])
    return A, Araw, w0, zeta, kappa


def init_state(N, zeta, kappa):
    """v_1(0) = 1, other voltages 0, and iL(0) chosen so that v_k'(0) = 0 for every node (same assumption as the single circuit)."""
    v0 = np.zeros(N); v0[0] = 1.0
    y0 = (-2 * zeta * np.eye(N) + kappa * lap(N)) @ v0
    return np.concatenate([v0, y0])


def exact(N, tau, A, x0):
    return np.stack([expm(A * t) @ x0 for t in tau])          # (n, 2N)


def run(N, variant, seed, adam_iters, lbfgs_iters, J=16, n_col=400, width=50, tag=""):
    import torch, torch.nn as nn
    torch.set_default_dtype(torch.float64); torch.set_num_threads(1); torch.manual_seed(seed)
    R, L, C = PAPER["R"], PAPER["L"], PAPER["C"]
    A, Araw, w0, zeta, kappa = matrices(N, R, L, C, Rc=R)
    tau_end = w0 * T_END
    raw = variant == "A"
    scale_t = 1.0 / w0 if raw else 1.0                       # physical time = tau * scale_t
    T_in = tau_end * scale_t                                   # end of the network's input range
    Mat = torch.tensor(Araw if raw else A)
    y_scale = np.sqrt(C / L)                                   # raw iL = y * y_scale (v0 = 1)
    out_scale = torch.tensor([1.0] * N + [y_scale] * N) if raw else torch.ones(2 * N)
    freqs = 2 * np.pi * torch.arange(1, J + 1).reshape(1, -1) / T_in

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            n_in = 1 + 2 * J if variant == "G" else 1
            sizes = [n_in, width, width, width, 2 * N]
            Ls = []
            for i in range(4):
                lin = nn.Linear(sizes[i], sizes[i + 1]); nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
                Ls.append(lin)
                if i < 3: Ls.append(nn.Tanh())
            s.m = nn.Sequential(*Ls)

        def forward(s, t):                                     # t in the network's own units (tau, or seconds if raw)
            if variant == "G":
                a = t * freqs
                t = torch.cat([t / T_in, torch.sin(a), torch.cos(a)], 1)
            return s.m(t) * out_scale                           # raw: output in (V, A)

    net = Net()
    t = torch.linspace(0, T_in, n_col).reshape(-1, 1).requires_grad_(True)
    x0_nd = init_state(N, zeta, kappa)
    x0 = torch.tensor(x0_nd).reshape(1, -1) * out_scale.reshape(1, -1)      # raw: iL(0) = y0 * sqrt(C/L)
    t0 = torch.zeros(1, 1)

    def deriv(tt):
        f = lambda z: net(z)
        out, dout = torch.func.jvp(f, (tt,), (torch.ones_like(tt),))
        return out, dout

    def losses():
        out, dout = deriv(t)
        res = (dout - out @ Mat.T)
        if raw:
            res = res / torch.cat([torch.full((N,), 1.0), torch.full((N,), 1.0)]).reshape(1, -1)   # raw residual, NO rescaling
        res = (res ** 2).mean()
        ic = ((net(t0) - x0) ** 2).sum()
        return res, ic

    te_tau = np.linspace(0, tau_end, 1000)
    ex = exact(N, te_tau, A, x0_nd)                                    # dimensionless reference
    tt = torch.tensor(te_tau * scale_t).reshape(-1, 1)

    def err():
        with torch.no_grad():
            p = net(tt).numpy()
        if raw:
            p = p / np.concatenate([np.ones(N), np.full(N, y_scale)])      # back to dimensionless
        return float(np.linalg.norm(p - ex) / np.linalg.norm(ex))

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (1e-5 / 1e-3) ** (1.0 / max(adam_iters, 1)))
    t_start = time.time()
    for it in range(adam_iters):
        opt.zero_grad(); r, i = losses(); (r + i).backward(); opt.step(); sched.step()
        if it % max(adam_iters // 4, 1) == 0:
            print("   N=%d %s adam it=%d loss=%.2e relL2=%.3e" % (N, variant, it, float((r + i).detach()), err()), flush=True)
    if lbfgs_iters > 0:
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-14, tolerance_change=1e-16)
        def closure():
            lb.zero_grad(); r, i = losses(); l = r + i; l.backward(); return l
        for _ in range(lbfgs_iters // 20):
            lb.step(closure)
    r, i = losses()
    res = dict(N=N, dim=2 * N, variant=variant, seed=seed, rel_l2=err(), res=float(r.detach()), icloss=float(i.detach()),
               seconds=time.time() - t_start, adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, width=width,
               zeta=zeta, kappa=kappa, tau_end=tau_end)
    os.makedirs(OUT, exist_ok=True)
    suffix = ""
    if width != 50:
        suffix += "_w%d" % width
    if tag:
        suffix += tag if tag.startswith("_") else "_" + tag
    json.dump(res, open(os.path.join(OUT, "ladder_N%d_%s_s%d%s.json" % (N, variant, seed, suffix)), "w"))
    return res


def _job(j):
    N, v, s, ai, li, width, tag = j
    r = run(N, v, s, ai, li, width=width, tag=tag)
    print("N=%-3d dim=%-3d var=%s seed=%d  relL2=%.3e  (%.0fs)" % (N, 2 * N, v, s, r["rel_l2"], r["seconds"]), flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--variants", nargs="+", default=["A", "B", "G"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--adam", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--width", type=int, default=50)
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    if a.quick:
        a.N, a.seeds, a.adam, a.lbfgs = [1, 5], [0], 1500, 100
    tag = a.tag if a.tag else ("_quick" if a.quick else "")
    from multiprocessing import Pool
    jobs = [(N, v, s, a.adam, a.lbfgs, a.width, tag) for N in a.N for v in a.variants for s in a.seeds]
    print("%d runs, %d workers" % (len(jobs), a.workers), flush=True)
    with Pool(a.workers) as p:
        rows = p.map(_job, jobs, chunksize=1)
    print("\nSummary (median rel L2 vs matrix-exponential reference):")
    for N in a.N:
        print("  N=%-3d (dim %-3d) " % (N, 2 * N) + "  ".join(
            "%s=%.2e" % (v, np.median([r["rel_l2"] for r in rows if r["N"] == N and r["variant"] == v])) for v in a.variants))
