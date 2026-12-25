"""Steps 4-5 batch. Every run is a PINN trained with src/pinn2.py (Adam lr 1e-4, 1-25-25-25-1 tanh, float64, no tuning).
Skips finished runs, so you can stop (Ctrl+C) and restart. Results go to results/step45/.

Groups (run in this order; Step 4 needs the first three, Step 5 the last one)
  heat      Step 4c   raw (A) vs nondimensional (B), grid  n_osc in {1,2,4,8}  x  zeta in {0.05,0.2,1.0},  w0 = 1000,
                      1 seed, 30k iterations            -> 24 runs
  iso       Step 4    cause isolation on the paper circuit: A_in (rescale input only) and A_res (rescale residual only),
                      seeds 0-2, 30k iterations          -> 6 runs
  scale     Step 4c   raw (A) with the SAME dimensionless problem at w0 = 1, 10, 100, 1000, 10000 rad/s, seeds 0-2,
                      30k iterations                     -> 15 runs   (B is exactly invariant to w0: no need to run it)
  ablation  Step 5    B, C, D on the paper circuit, seeds 0-9, 100k iterations  -> 30 runs.  (A = the Step 3 forward runs)

Usage:  python src/run_step45.py --workers 4                 # everything
        python src/run_step45.py --workers 4 --groups heat iso scale
        python src/run_step45.py --workers 4 --groups ablation --iters 30000   # cheaper ablation
Expect about 4-9 ms per iteration per run on a laptop core, i.e. 30k iterations ~ 2-5 min, 100k ~ 7-15 min.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "step45")
PAPER_NOSC = 0.03 * 1000 / (2 * np.pi)


def job(a):
    import pinn2
    variant, w0, zeta, nosc, seed, iters, tag = a
    name = "p2_%s_%s_s%d_n%d.json" % (tag, variant, seed, iters)
    if os.path.exists(os.path.join(OUT, name)):
        return name + " (skipped)"
    R, L, C, T = pinn2.make_problem(w0, zeta, nosc)
    r = pinn2.train(variant, R, L, C, T, seed, iters, log_every=max(iters // 100, 1), threads=1, out_dir=OUT, tag=tag)
    f = r["final"]
    return "%s  relL2=%.4f  %.0fs" % (name, f["rel_l2"], f["sec"])


def tasks(groups, abl_iters):
    out = []
    for g in groups:
        if g == "heat":
            for nosc in (1, 2, 4, 8):
                for zeta in (0.05, 0.2, 1.0):
                    for v in ("A", "B"):
                        out.append((v, 1000.0, zeta, float(nosc), 0, 30000, "heat_N%g_z%g" % (nosc, zeta)))
        elif g == "iso":
            out += [(v, 1000.0, 0.2, PAPER_NOSC, s, 30000, "iso") for s in range(3) for v in ("A_in", "A_res")]
        elif g == "scale":
            out += [("A", w0, 0.2, PAPER_NOSC, s, 30000, "scale_w%g" % w0) for w0 in (1.0, 10.0, 100.0, 1000.0, 10000.0)
                    for s in range(3)]
        elif g == "ablation":
            out += [(v, 1000.0, 0.2, PAPER_NOSC, s, abl_iters, "abl") for s in range(10) for v in ("B", "C", "D")]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=["heat", "iso", "scale", "ablation"])
    ap.add_argument("--iters", type=int, default=100000, help="iterations for the ablation group")
    a = ap.parse_args()
    ts = tasks(a.groups, a.iters)
    print("%d runs, %d workers" % (len(ts), a.workers), flush=True)
    with Pool(a.workers) as p:
        for line in p.imap_unordered(job, ts):
            print(line, flush=True)
    print("ALL DONE", flush=True)
