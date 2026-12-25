"""Step 3c: VANILLA PINN in raw (SI) units, paper-like settings. This is the baseline that is expected to struggle.

Settings (assumed paper-like, NOT tuned): MLP 1-25-25-25-1 tanh, Glorot-normal weights, zero biases, float64,
Adam lr 1e-4, 400 uniform collocation points on [0, 0.03] s, equal loss weights, soft initial conditions.
Input t in seconds and output v in volts are used as they are (no nondimensionalisation).

Loss = mean(res^2) + (v(0)-v0)^2 + (v'(0)-dv0)^2  [+ data terms in inverse mode]
res  = C v'' + v'/R + v/L

Modes
  forward : R, L, C known, no data. Error = rel. L2 of v vs the exact solution.
  inverse : data v (case "V") or v and iL (case "VI"); log R, log L, log C trainable, started from the SAME random
            log-normal starts as the curve fit (sigma_log = 0.5). Data terms use v/max|v| and iL/max|iL|.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import A_TRUE, B_TRUE, C0, L0, R0, make_dataset, rel_err, rel_l2
from sim import V0, DV0, T_END, closed_form

torch.set_default_dtype(torch.float64)


def grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def make_net(seed: int):
    torch.manual_seed(seed)
    layers = []
    sizes = [1, 25, 25, 25, 1]
    for i in range(4):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < 3:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def train(seed: int, mode: str = "forward", case: str = "V", sigma: float = 0.01, iters: int = 20000,
          log_every: int = 500, n_col: int = 400, lr: float = 1e-4, threads: int = 1, out_dir: str | None = None):
    torch.set_num_threads(threads)
    net = make_net(seed)
    t_col = torch.linspace(0, T_END, n_col).reshape(-1, 1).requires_grad_(True)
    t0 = torch.zeros(1, 1, requires_grad=True)
    t_eval = np.linspace(0, T_END, 2001)
    v_exact, _ = closed_form(t_eval, R0, L0, C0, V0, DV0)
    te = torch.tensor(t_eval).reshape(-1, 1)

    params = list(net.parameters())
    if mode == "inverse":
        data = make_dataset(seed, sigma)                    # same data for every method (same seed)
        rng = np.random.default_rng(10_000 + seed)          # same random start as fit.py (start_seed = seed)
        x0 = np.log([R0, L0, C0]) + 0.5 * rng.standard_normal(3)
        logp = torch.tensor(x0, requires_grad=True)
        params.append(logp)
        td = torch.tensor(data["t"]).reshape(-1, 1).requires_grad_(True)
        vd = torch.tensor(data["v"]).reshape(-1, 1)
        idd = torch.tensor(data["iL"]).reshape(-1, 1)
        sv, si = float(np.max(np.abs(data["v"]))), float(np.max(np.abs(data["iL"])))
    opt = torch.optim.Adam(params, lr=lr)

    hist, t_start = [], time.time()
    for it in range(iters + 1):
        opt.zero_grad()
        if mode == "inverse":
            R, L, C = torch.exp(logp)
        else:
            R, L, C = R0, L0, C0
        v = net(t_col)
        v1 = grad(v, t_col)
        v2 = grad(v1, t_col)
        res = C * v2 + v1 / R + v / L
        l_res = (res**2).mean()
        vi = net(t0)
        l_ic = (vi - V0).pow(2).sum() + (grad(vi, t0) - DV0).pow(2).sum()
        loss = l_res + l_ic
        l_data = torch.zeros(())
        if mode == "inverse":
            vv = net(td)
            l_data = ((vv - vd) / sv).pow(2).mean()
            if case == "VI":
                iL = -C * grad(vv, td) - vv / R
                l_data = l_data + ((iL - idd) / si).pow(2).mean()
            loss = loss + l_data
        if it % log_every == 0 or it == iters:
            with torch.no_grad():
                err = rel_l2(net(te).numpy().ravel(), v_exact)
            rec = dict(it=it, loss=loss.item(), res=l_res.item(), ic=l_ic.item(), data=l_data.item(), rel_l2=err,
                       sec=time.time() - t_start)
            if mode == "inverse":
                Rn, Ln, Cn = torch.exp(logp).detach().tolist()
                rec.update(R=Rn, L=Ln, C=Cn)
            hist.append(rec)
        if it == iters:
            break
        loss.backward()
        opt.step()

    result = dict(mode=mode, case=case, sigma=sigma, seed=seed, iters=iters, final=hist[-1], hist=hist)
    if mode == "inverse":
        f = hist[-1]
        a, b = 1 / (f["R"] * f["C"]), 1 / (f["L"] * f["C"])
        result["errs"] = dict(R=rel_err(f["R"], R0), L=rel_err(f["L"], L0), C=rel_err(f["C"], C0),
                              a=rel_err(a, A_TRUE), b=rel_err(b, B_TRUE))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = "pinn_%s_%s_s%d_n%d%s.json" % (mode, case, seed, iters, "" if mode == "forward" else "_sig%g" % sigma)
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(result, fh)
    return result


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    r = train(0, "forward", iters=n, log_every=max(n // 6, 1))
    for h in r["hist"]:
        print("it %6d  loss %.3e  res %.3e  ic %.3e  relL2 %.3f  (%.0fs)" % (h["it"], h["loss"], h["res"], h["ic"], h["rel_l2"], h["sec"]))
