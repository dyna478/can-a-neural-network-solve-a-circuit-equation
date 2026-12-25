"""Step 4b: numbers behind the failure. At initialisation, for 10 seeds, raw (A) vs nondimensional (B):
  - RMS size of each term of the ODE residual,
  - size of the residual loss and of the initial-condition loss,
  - gradient norm (w.r.t. the network weights) of each loss term.
Also: the loss of the trivial 'collapsed' solution v = const = 1, and the same three RMS values for the TRUE solution.
Run: python src/diagnose.py  -> results/diagnose.json
"""
import json
import os

import numpy as np
import torch

from pinn2 import Problem, evaluate_fn, grad, losses, make_net, make_problem
from sim import closed_form

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
R, L, C, T = make_problem(1000.0, 0.2, 0.03 * 1000 / (2 * np.pi))     # the paper circuit
prob = Problem(R, L, C, T)


def gnorm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x**2).sum() for x in g if x is not None)))


rows = []
for variant in ("A", "B"):
    for seed in range(10):
        net = make_net(seed)
        scale = prob.w0 if variant == "B" else 1.0
        t = torch.linspace(0, T * scale, 400).reshape(-1, 1).requires_grad_(True)
        t0 = torch.zeros(1, 1, requires_grad=True)
        v = net(t)
        v1 = grad(v, t)
        v2 = grad(v1, t)
        if variant == "A":
            terms = [C * v2, v1 / R, v / L]
        else:
            terms = [v2, 2 * prob.zeta * v1, v]
        rms = [float(x.pow(2).mean().sqrt()) for x in terms]
        l_res, l_ic = losses(variant, net, prob, t, t0)
        params = list(net.parameters())
        rows.append(dict(variant=variant, seed=seed, rms_d2=rms[0], rms_d1=rms[1], rms_v=rms[2],
                         loss_res=float(l_res), loss_ic=float(l_ic),
                         g_res=gnorm(l_res, params), g_ic=gnorm(l_ic, params)))

# the true solution and the collapsed one, in raw units
tt = np.linspace(0, T, 2001)
v, dv = closed_form(tt, R, L, C, 1.0, 0.0)
h = tt[1] - tt[0]
d2 = np.gradient(dv, h)
true_terms = dict(C_v2=float(np.sqrt(np.mean((C * d2) ** 2))), v1_R=float(np.sqrt(np.mean((dv / R) ** 2))),
                  v_L=float(np.sqrt(np.mean((v / L) ** 2))))
const_loss = float(np.mean((1.0 / L) ** 2))                           # residual loss of v = 1 for all t
out = dict(rows=rows, true_terms=true_terms, const_solution_residual_loss=const_loss,
           coefficients=dict(C=C, one_over_R=1 / R, one_over_L=1 / L))
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, "diagnose.json"), "w"), indent=1)

print("coefficients  C=%.3g  1/R=%.3g  1/L=%.3g" % (C, 1 / R, 1 / L))
print("TRUE solution term RMS (raw):", {k: "%.3g" % x for k, x in true_terms.items()})
print("loss of the collapsed solution v=1:  mean(res^2) = %.5f" % const_loss)
for variant in ("A", "B"):
    s = [r for r in rows if r["variant"] == variant]
    med = lambda k: np.median([r[k] for r in s])      # noqa: E731
    print("%s  init: rms(d2)=%.2e  rms(d1)=%.2e  rms(v)=%.2e | loss_res=%.2e loss_ic=%.2e | |grad res|=%.2e |grad ic|=%.2e" % (
        variant, med("rms_d2"), med("rms_d1"), med("rms_v"), med("loss_res"), med("loss_ic"), med("g_res"), med("g_ic")))
