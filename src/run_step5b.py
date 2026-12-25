"""Step 5b batch.  python src/run_step5b.py --workers 4            (full)   |   --quick  (2-minute smoke test)
Cases: the paper circuit (4.77 osc, zeta 0.2) plus the two hard heat-map cells (4 and 8 osc, zeta 0.05) where B failed.
Variants E, F, G; seeds 0-2 on the paper circuit, seed 0 on the hard cells.  Existing result files are skipped."""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pinn3
from pinn2 import make_problem

OUT = "results/step5b"


def job(a):
    tag, variant, seed, adam, lb, prob = a
    name = "p3_%s_%s_s%d_n%d.json" % (tag, variant, seed, adam)
    if os.path.exists(os.path.join(OUT, name)):
        print("(skipped)", name, flush=True)
        return
    R, L, C, T = prob
    r = pinn3.train(variant, R, L, C, T, seed, adam_iters=adam, lbfgs_iters=lb, log_every=max(adam // 10, 1),
                    out_dir=OUT, tag=tag)
    print("%s %s s%d  relL2 %.3e  loss %.2e  (%.0fs)" % (tag, variant, seed, r["final"]["rel_l2"], r["final"]["loss"],
                                                          r["final"]["sec"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    adam, lb = (500, 100) if a.quick else (20000, 3000)
    if a.quick:
        OUT = "results/step5b_quick"
    os.makedirs(OUT, exist_ok=True)
    paper = make_problem(1000.0, 0.2, 0.03 * 1000 / (2 * np.pi))
    jobs = []
    for v in pinn3.VARIANTS:
        for s in range(3):
            jobs.append(("paper", v, s, adam, lb, paper))
        jobs.append(("N4_z0.05", v, 0, adam, lb, make_problem(1000.0, 0.05, 4)))
        jobs.append(("N8_z0.05", v, 0, adam, lb, make_problem(1000.0, 0.05, 8)))
    if a.quick:
        jobs = [j for j in jobs if j[0] == "paper" and j[2] == 0]
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
