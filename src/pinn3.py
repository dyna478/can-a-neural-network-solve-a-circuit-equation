"""Step 5b: can the honest nondimensional PINN (B) be made accurate WITHOUT putting the answer in the network?

All variants use the nondimensional residual  x'' + 2 zeta x' + x = 0,  x(0)=1, x'(0)=0  (soft ICs), same collocation points.
  B    baseline from Step 5: Adam lr 1e-4 constant                                  (reference, run in Step 4/5)
  E    B + Adam lr 1e-3 with exponential decay to 1e-5                              (optimiser fix only)
  F    E + L-BFGS refinement (strong Wolfe)                                         (optimiser fix, second stage)
  G    F + Fourier features of tau: sin/cos(2 pi j tau / tau_end), j = 1..J         (generic, does NOT use w0 or zeta)
Nothing in E, F, G uses the closed-form solution or the value of the frequency, so they are honest PINNs.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from sim import closed_form
from pinn2 import Problem, grad, make_problem

torch.set_default_dtype(torch.float64)
VARIANTS = ("E", "F", "G")


class FourierNet(nn.Module):
    def __init__(self, seed, tau_end, J=16, width=25):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("freqs", 2 * np.pi * torch.arange(1, J + 1).reshape(1, -1) / tau_end)
        sizes = [1 + 2 * J, width, width, width, 1]
        layers = []
        for i in range(4):
            lin = nn.Linear(sizes[i], sizes[i + 1])
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if i < 3:
                layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)
        self.tau_end = tau_end

    def forward(self, tau):
        a = tau * self.freqs
        return self.mlp(torch.cat([tau / self.tau_end, torch.sin(a), torch.cos(a)], dim=1))


def plain_net(seed):
    torch.manual_seed(seed)
    sizes, layers = [1, 25, 25, 25, 1], []
    for i in range(4):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < 3:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def loss_fn(net, zeta, tau, tau0):
    x = net(tau)
    x1 = grad(x, tau)
    x2 = grad(x1, tau)
    res = ((x2 + 2 * zeta * x1 + x) ** 2).mean()
    x0 = net(tau0)
    ic = (x0 - 1.0).pow(2).sum() + grad(x0, tau0).pow(2).sum()
    return res, ic


def train(variant, R, L, C, T, seed, adam_iters=20000, lbfgs_iters=3000, lr0=1e-3, lr1=1e-5, n_col=None,
          log_every=1000, threads=1, out_dir=None, tag=""):
    torch.set_num_threads(threads)
    prob = Problem(R, L, C, T)
    n_col = n_col or int(max(400, 85 * prob.n_osc))
    net = FourierNet(seed, prob.tau_end) if variant == "G" else plain_net(seed)
    tau = torch.linspace(0, prob.tau_end, n_col).reshape(-1, 1).requires_grad_(True)
    tau0 = torch.zeros(1, 1, requires_grad=True)
    t_eval = np.linspace(0, T, 2001)
    v_exact, _ = closed_form(t_eval, R, L, C, 1.0, 0.0)
    te = torch.tensor(t_eval * prob.w0).reshape(-1, 1)

    def err():
        with torch.no_grad():
            p = net(te).numpy().ravel()
        return float(np.linalg.norm(p - v_exact) / np.linalg.norm(v_exact)), p

    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    gamma = (lr1 / lr0) ** (1.0 / max(adam_iters, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    hist, t_start = [], time.time()

    def log(stage, it):
        l_res, l_ic = loss_fn(net, prob.zeta, tau, tau0)
        e, _ = err()
        hist.append(dict(stage=stage, it=it, loss=float((l_res + l_ic).detach()), res=float(l_res.detach()), ic=float(l_ic.detach()), rel_l2=e,
                         sec=time.time() - t_start))

    for it in range(adam_iters + 1):
        if it % log_every == 0 or it == adam_iters:
            log("adam", it)
        if it == adam_iters:
            break
        opt.zero_grad()
        l_res, l_ic = loss_fn(net, prob.zeta, tau, tau0)
        (l_res + l_ic).backward()
        opt.step()
        sched.step()

    if variant in ("F", "G") and lbfgs_iters > 0:
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure():
            lb.zero_grad()
            l_res, l_ic = loss_fn(net, prob.zeta, tau, tau0)
            loss = l_res + l_ic
            loss.backward()
            return loss

        n_outer = lbfgs_iters // 20
        for k in range(n_outer + 1):
            if k % max(n_outer // 10, 1) == 0 or k == n_outer:
                log("lbfgs", adam_iters + 20 * k)
            if k == n_outer:
                break
            lb.step(closure)

    result = dict(variant=variant, seed=seed, R=R, L=L, C=C, T=T, zeta=prob.zeta, w0=prob.w0, n_osc=prob.n_osc,
                  adam_iters=adam_iters, lbfgs_iters=lbfgs_iters, n_col=n_col, final=hist[-1], hist=hist, tag=tag)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = "p3_%s_%s_s%d_n%d.json" % (tag or "run", variant, seed, adam_iters)
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(result, fh)
    return result
