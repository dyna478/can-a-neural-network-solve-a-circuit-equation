"""Step 6b: Monte-Carlo check of the Cramer-Rao bounds. Perfect model, 1% noise, paper circuit.
v only: start each fit from a random point on the symmetry orbit (R,L,C)->(kR,kL,C/k), k log-uniform in [0.2, 5], then least squares.
v+iL  : same starts."""
import json
import numpy as np
from scipy.optimize import least_squares
from identifiability import case, signals, weights, SIGMA

rng = np.random.default_rng(0)
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
theta0, t, T = case(0.2, 0.03 * 1000 / (2 * np.pi))
res = {}
for which in ("v", "v+iL"):
    clean = signals(theta0, t, which)
    n = len(t)
    sig = np.concatenate([np.full(n, SIGMA * np.abs(clean[:n]).max())] + ([np.full(n, SIGMA * np.abs(clean[n:]).max())] if which != "v" else []))
    fits = []
    for r in range(300):
        y = clean + sig * rng.standard_normal(len(clean))
        k = np.exp(rng.uniform(np.log(0.2), np.log(5)))
        start = theta0 + np.array([np.log(k), np.log(k), -np.log(k)]) + 0.02 * rng.standard_normal(3)
        f = least_squares(lambda th: (signals(th, t, which) - y) / sig, start, method="trf", bounds=(theta0 - np.log(10), theta0 + np.log(10)), x_scale=1.0, xtol=1e-14, ftol=1e-14)
        fits.append(f.x)
    fits = np.array(fits)
    d = fits - theta0                         # error in log R, log L, log C
    a_err = -(d[:, 0] + d[:, 2])              # log a = -(log R + log C)
    b_err = -(d[:, 1] + d[:, 2])
    res[which] = dict(std_logR=d[:, 0].std(), std_logL=d[:, 1].std(), std_logC=d[:, 2].std(), std_loga=a_err.std(), std_logb=b_err.std(),
                      mean_abs_err_R=float(np.abs(np.expm1(d[:, 0])).mean()), fits=fits.tolist())
    print(which, {k: round(v, 5) for k, v in res[which].items() if k != "fits"})
json.dump(dict(theta0=theta0.tolist(), **res), open("../results/step6/mc.json", "w"))
