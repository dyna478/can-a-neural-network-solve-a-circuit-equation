"""Steps 4-5: PINN variants for  C v'' + v'/R + v/L = 0,  v(0)=1, v'(0)=0  (free decay), any (R, L, C, T).

Variants (same network, optimizer, collocation points, budget; only the listed thing changes)
  A      raw units: input t [s], output v [V], residual C v'' + v'/R + v/L, soft initial conditions   (= Step 3 baseline)
  A_in   A, but the INPUT is rescaled:   tau = w0 t            (residual keeps its raw coefficients)
  A_res  A, but the RESIDUAL is rescaled: divided by 1/L        (input stays t in seconds)
  B      nondimensional: input tau = w0 t, output x = v/v0, residual x'' + 2 zeta x' + x, soft ICs
  C      B + hard initial conditions  x = 1 + tau^2 N(tau)
  C2     B + hard initial conditions with normalised time  x = 1 + (tau/tau_end)^2 N(tau)   (my variant, not in the plan)
  D      B + ansatz  x = exp(-zeta tau) (A(tau) cos(wd tau) + B(tau) sin(wd tau)), soft ICs   (underdamped only)
Net: MLP 1-25-25-25-out tanh, Glorot normal, zero bias, float64. Adam lr 1e-4, equal weights. Not tuned.
Error: relative L2 of v(t) against the exact solution on 2001 points.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from sim import closed_form, derived

torch.set_default_dtype(torch.float64)
VARIANTS = ("A", "A_in", "A_res", "B", "C", "C2", "D")


def grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def make_net(seed, n_out=1):
    torch.manual_seed(seed)
    sizes, layers = [1, 25, 25, 25, n_out], []
    for i in range(4):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < 3:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Problem:
    def __init__(self, R, L, C, T):
        d = derived(R, L, C)
        self.R, self.L, self.C, self.T = R, L, C, T
        self.w0, self.zeta = d["w0"], d["zeta"]
        self.wd = d["wd"]
        self.tau_end = d["w0"] * T
        self.n_osc = d["w0"] * T / (2 * np.pi)          # undamped oscillations in the window


def build(variant, prob, seed):
    """Returns net, f(t_input_tensor)->(v_model_output in the variant's variables), and helpers."""
    n_out = 2 if variant == "D" else 1
    return make_net(seed, n_out)


def evaluate_fn(variant, net, prob):
    w0, zeta, wd = prob.w0, prob.zeta, prob.wd

    def x_of_tau(tau):
        o = net(tau)
        if variant == "C":
            return 1.0 + tau**2 * o
        if variant == "C2":
            return 1.0 + (tau / prob.tau_end) ** 2 * o
        if variant == "D":
            return torch.exp(-zeta * tau) * (o[:, :1] * torch.cos(wd / w0 * tau) + o[:, 1:] * torch.sin(wd / w0 * tau))
        return o

    return x_of_tau


def losses(variant, net, prob, t_in, t0):
    """Return (loss_res, loss_ic) for the given variant. t_in/t0 are leaf tensors with requires_grad."""
    R, L, C, w0, zeta = prob.R, prob.L, prob.C, prob.w0, prob.zeta
    x_of_tau = evaluate_fn(variant, net, prob)
    if variant == "A":
        v = net(t_in)
        v1 = grad(v, t_in)
        v2 = grad(v1, t_in)
        res = C * v2 + v1 / R + v / L
        v0_ = net(t0)
        ic = (v0_ - 1.0).pow(2).sum() + grad(v0_, t0).pow(2).sum()
    elif variant == "A_res":
        v = net(t_in)
        v1 = grad(v, t_in)
        v2 = grad(v1, t_in)
        res = (C * v2 + v1 / R + v / L) * L              # = v''/w0^2 + 2 zeta v'/w0 + v
        v0_ = net(t0)
        ic = (v0_ - 1.0).pow(2).sum() + grad(v0_, t0).pow(2).sum()
    elif variant == "A_in":
        tau, tau0 = t_in, t0                              # t_in already holds tau = w0 t for this variant
        v = net(tau)
        v1 = grad(v, tau)
        v2 = grad(v1, tau)
        res = C * w0**2 * v2 + w0 * v1 / R + v / L        # raw coefficients, derivatives w.r.t. tau
        v0_ = net(tau0)
        ic = (v0_ - 1.0).pow(2).sum() + grad(v0_, tau0).pow(2).sum()
    else:                                                 # B, C, D: nondimensional
        x = x_of_tau(t_in)
        x1 = grad(x, t_in)
        x2 = grad(x1, t_in)
        res = x2 + 2 * zeta * x1 + x
        x0 = x_of_tau(t0)
        ic = (x0 - 1.0).pow(2).sum() + grad(x0, t0).pow(2).sum()
        if variant in ("C", "C2"):
            ic = ic * 0.0                                 # exact by construction (kept at 0 for logging)
    return (res**2).mean(), ic


def train(variant, R, L, C, T, seed, iters=10000, lr=1e-4, n_col=None, log_every=500, threads=1, out_dir=None, tag=""):
    torch.set_num_threads(threads)
    prob = Problem(R, L, C, T)
    n_col = n_col or int(max(400, 85 * prob.n_osc))
    net = build(variant, prob, seed)
    nondim_input = variant in ("A_in", "B", "C", "C2", "D")
    scale = prob.w0 if nondim_input else 1.0
    t_col = torch.linspace(0, T * scale, n_col).reshape(-1, 1).requires_grad_(True)
    t0 = torch.zeros(1, 1, requires_grad=True)
    t_eval = np.linspace(0, T, 2001)
    v_exact, _ = closed_form(t_eval, R, L, C, 1.0, 0.0)
    te = torch.tensor(t_eval * scale).reshape(-1, 1)
    x_of_tau = evaluate_fn(variant, net, prob)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def predict():
        with torch.no_grad():
            if variant in ("A", "A_res", "A_in"):
                return net(te).numpy().ravel()
            return x_of_tau(te).numpy().ravel()

    hist, t_start = [], time.time()
    for it in range(iters + 1):
        opt.zero_grad()
        l_res, l_ic = losses(variant, net, prob, t_col, t0)
        loss = l_res + l_ic
        if it % log_every == 0 or it == iters:
            p = predict()
            err = float(np.linalg.norm(p - v_exact) / np.linalg.norm(v_exact))
            hist.append(dict(it=it, loss=loss.item(), res=l_res.item(), ic=float(l_ic), rel_l2=err, sec=time.time() - t_start))
        if it == iters:
            break
        loss.backward()
        opt.step()
    result = dict(variant=variant, seed=seed, R=R, L=L, C=C, T=T, zeta=prob.zeta, w0=prob.w0, n_osc=prob.n_osc,
                  iters=iters, n_col=n_col, final=hist[-1], hist=hist, tag=tag)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = "p2_%s_%s_s%d_n%d.json" % (tag or "run", variant, seed, iters)
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(result, fh)
    result["_pred"] = (t_eval, predict(), v_exact)
    return result


def make_problem(w0=1000.0, zeta=0.2, n_osc=4.77, C=0.125e-6):
    """Circuit with natural frequency w0 [rad/s], damping ratio zeta, window of n_osc undamped periods. C is fixed."""
    L = 1.0 / (w0**2 * C)
    R = 0.5 * np.sqrt(L / C) / zeta
    T = 2 * np.pi * n_osc / w0
    return R, L, C, T


if __name__ == "__main__":
    import sys
    variant, iters = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    R, L, C, T = make_problem(1000.0, 0.2, 0.03 * 1000 / (2 * np.pi))     # the paper circuit, T = 0.03 s
    r = train(variant, R, L, C, T, seed, iters, log_every=max(iters // 10, 1), out_dir="results/step45_explore", tag="explore")
    for h in r["hist"]:
        print("%s it %6d loss %.3e res %.3e ic %.3e relL2 %.4f (%.0fs)" % (variant, h["it"], h["loss"], h["res"], h["ic"], h["rel_l2"], h["sec"]), flush=True)
