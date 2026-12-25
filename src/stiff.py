"""Extra experiment 1: STIFFNESS.  Parallel RLC with large damping ratio zeta is stiff (two real roots, ratio ~ 4 zeta^2).

  python src/stiff.py classical            # explicit vs implicit solvers: steps, time, error vs closed form
  python src/stiff.py pinn [--quick] [--workers 4] [--seeds 0 1 2]   # nondimensional PINN on the stiff circuit (uniform vs log collocation)

Classical part: physical units, paper's L and C, R chosen to give the wanted zeta, window = 5 slow time constants
(for zeta < 1 the paper window 0.03 s).  Reference = closed form.
PINN part: dimensionless x'' + 2 zeta x' + x = 0 on tau in [0, 10 zeta] (= 5 slow time constants), network input tau/tau_end.
  U   uniform collocation points
  L   log-spaced collocation points (dense near tau = 0, where the fast transient lives)
  LF  L + extra input feature log(1 + 2 zeta tau)   (uses the fast time scale, so it is a PRIOR, not a generic fix)
Initial conditions:  'charge' x(0)=1, x'(0)=0  (fast mode almost invisible)   'kick' x(0)=0, x'(0)=1  (fast transient clearly visible)
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(__file__))
from sim import PAPER, closed_form, derived, R_for_zeta, _rhs

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "stiff")


def window(zeta, L, C):
    d = derived(R_for_zeta(zeta, L, C), L, C)
    if zeta < 1:
        return 0.03
    slow = d["alpha"] - np.sqrt(d["alpha"] ** 2 - d["w0"] ** 2)      # slow decay rate
    return 5.0 / slow


def classical(zetas=(0.2, 5, 50, 200), rtol=1e-6, atol=1e-10):
    L, C = PAPER["L"], PAPER["C"]
    rows = []
    for z in zetas:
        R = R_for_zeta(z, L, C)
        T = window(z, L, C)
        t = np.linspace(0, T, 2001)
        v_ex, _ = closed_form(t, R, L, C, 1.0, 0.0)
        for m in ("RK45", "DOP853", "Radau", "BDF", "LSODA"):
            t0 = time.time()
            sol = solve_ivp(_rhs, (0, T), [1.0, 0.0], t_eval=t, args=(R, L, C, None), method=m, rtol=rtol, atol=atol)
            sec = time.time() - t0
            err = float(np.linalg.norm(sol.y[0] - v_ex) / np.linalg.norm(v_ex)) if sol.success else float("nan")
            rows.append(dict(zeta=z, method=m, nfev=int(sol.nfev), njev=int(sol.njev), steps=int(len(sol.t)) if hasattr(sol, "t") else -1,
                             seconds=sec, rel_l2=err, ratio=4 * z * z))
            print("zeta=%-6g ratio~%-8.3g %-7s nfev=%-8d  %.3fs  relL2=%.2e" % (z, 4 * z * z, m, sol.nfev, sec, err), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "classical.json"), "w"), indent=1)
    print("\nsaved results/stiff/classical.json")


# ---------------------------------------------------------------- PINN part
def exact_nd(tau, zeta, x0, dx0):
    """Closed form of x'' + 2 zeta x' + x = 0 (zeta > 1)."""
    b = np.sqrt(zeta ** 2 - 1)
    s1, s2 = -zeta + b, -zeta - b
    c1, c2 = (dx0 - s2 * x0) / (s1 - s2), (s1 * x0 - dx0) / (s1 - s2)
    return c1 * np.exp(s1 * tau) + c2 * np.exp(s2 * tau)


def pinn(zeta, ic, variant, seed, adam_iters, lbfgs_iters, n_col=1000, tag=""):
    import torch, torch.nn as nn
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x0, dx0 = (1.0, 0.0) if ic == "charge" else (0.0, 1.0)
    tau_end = 10.0 * zeta
    use_feat = variant == "LF"

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            n_in = 2 if use_feat else 1
            sizes = [n_in, 40, 40, 40, 1]
            L = []
            for i in range(4):
                lin = nn.Linear(sizes[i], sizes[i + 1]); nn.init.xavier_normal_(lin.weight); nn.init.zeros_(lin.bias)
                L.append(lin)
                if i < 3: L.append(nn.Tanh())
            s.m = nn.Sequential(*L)

        def forward(s, tau):
            f = [tau / tau_end]
            if use_feat:
                f.append(torch.log1p(2 * zeta * tau) / np.log1p(2 * zeta * tau_end))
            return s.m(torch.cat(f, 1))

    net = Net()
    if variant == "U":
        tau = torch.linspace(0, tau_end, n_col).reshape(-1, 1)
    else:
        lo = 1e-2 / zeta
        tau = torch.cat([torch.zeros(1), torch.logspace(np.log10(lo), np.log10(tau_end), n_col - 1)]).reshape(-1, 1)
    tau = tau.clone().requires_grad_(True)
    tau0 = torch.zeros(1, 1, requires_grad=True)

    def d(y, x):
        return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]

    def losses():
        x = net(tau); x1 = d(x, tau); x2 = d(x1, tau)
        res = ((x2 + 2 * zeta * x1 + x) ** 2).mean()
        xi = net(tau0)
        ic_ = (xi - x0).pow(2).sum() + (d(xi, tau0) - dx0).pow(2).sum()
        return res, ic_

    te = np.concatenate([np.linspace(0, tau_end, 2000), np.geomspace(1e-3 / zeta, tau_end, 2000)])
    te = np.unique(te)
    ex = exact_nd(te, zeta, x0, dx0)
    tt = torch.tensor(te).reshape(-1, 1)

    def err():
        with torch.no_grad():
            p = net(tt).numpy().ravel()
        return float(np.linalg.norm(p - ex) / np.linalg.norm(ex)), p

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (1e-5 / 1e-3) ** (1.0 / max(adam_iters, 1)))
    for it in range(adam_iters):
        opt.zero_grad(); r, i = losses(); (r + i).backward(); opt.step(); sched.step()
        if it % max(adam_iters // 5, 1) == 0:
            print("   adam it=%d loss=%.2e relL2=%.3e" % (it, float((r + i).detach()), err()[0]), flush=True)
    if lbfgs_iters > 0:
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-14, tolerance_change=1e-16)
        def closure():
            lb.zero_grad(); r, i = losses(); l = r + i; l.backward(); return l
        for _ in range(lbfgs_iters // 20):
            lb.step(closure)
    e, p = err()
    r, i = losses()
    res = dict(zeta=zeta, ic=ic, variant=variant, seed=seed, rel_l2=e, res=float(r.detach()), icloss=float(i.detach()),
               adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, tau_end=tau_end)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "pinn_z%g_%s_%s_s%d%s.json" % (zeta, ic, variant, seed, tag)), "w"))
    return res


def _job(job):
    z, ic, v, sd, iters, lb, tag = job
    t0 = time.time()
    r = pinn(z, ic, v, sd, iters, lb, tag=tag)
    print("zeta=%-4g ic=%-6s var=%-2s seed=%d  relL2=%.3e  (%.0fs)" % (z, ic, v, sd, r["rel_l2"], time.time() - t0), flush=True)
    return r


def run_pinn(args):
    from multiprocessing import Pool
    zetas = [5, 50] if args.quick else [5, 50, 200]
    iters, lb = (1500, 100) if args.quick else (args.adam, args.lbfgs)
    tag = "_quick" if args.quick else ""
    jobs = [(z, ic, v, s, iters, lb, tag) for z in zetas for ic in ("charge", "kick") for v in ("U", "L", "LF") for s in args.seeds]
    print("%d runs, %d workers" % (len(jobs), args.workers), flush=True)
    with Pool(args.workers) as p:
        rows = p.map(_job, jobs, chunksize=1)
    print("\nSummary (median rel L2 over seeds):")
    for z in zetas:
        for ic in ("charge", "kick"):
            print("  zeta=%-4g %-6s " % (z, ic) + "  ".join(
                "%s=%.2e" % (v, np.median([r["rel_l2"] for r in rows if r["zeta"] == z and r["ic"] == ic and r["variant"] == v]))
                for v in ("U", "L", "LF")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["classical", "pinn"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--adam", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=1000)
    a = ap.parse_args()
    classical() if a.mode == "classical" else run_pinn(a)
