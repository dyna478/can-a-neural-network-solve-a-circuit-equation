"""Step 3: curve fit + SINDy over 10 seeds x noise {0, 1%, 5%}. Same dataset (seed, sigma) for every method.
Run: python src/run_step3.py   -> results/classical.json
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from data import make_dataset
from fit import errors, fit
from sindy_run import run_v_only, run_vi

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
SIGMAS, SEEDS, DRIVE = (0.0, 0.01, 0.05), range(10), (2e-2, 900.0)
rows = []
for sigma in SIGMAS:
    for seed in SEEDS:
        d, dd = make_dataset(seed, sigma), make_dataset(seed, sigma, drive=DRIVE)
        for name, case in (("curvefit_V", "V"), ("curvefit_VI", "VI")):
            est = fit(d, case, seed)
            rows.append(dict(method=name, sigma=sigma, seed=seed, **errors(est)))
        for name, res in (("sindy_VI_fd", run_vi(d, "fd")), ("sindy_VI_int", run_vi(d, "integral")),
                          ("sindy_VIu_fd", run_vi(dd, "fd", True)), ("sindy_VIu_int", run_vi(dd, "integral", True)),
                          ("sindy_V_fd", run_v_only(d, "fd")), ("sindy_V_int", run_v_only(d, "integral"))):
            rows.append(dict(method=name, sigma=sigma, seed=seed, state_err=res["state_err"],
                             support_ok=res.get("support_ok"), **res["errs"]))
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "classical.json"), "w") as fh:
    json.dump(rows, fh)
print("wrote", len(rows), "rows")
