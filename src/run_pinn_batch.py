"""Step 3c batch: vanilla PINN, 10 seeds. Two worker processes (one thread each). Skips finished runs.

forward : 10 seeds x 100k Adam iterations (the paper's budget)
inverse : 10 seeds x {case V, case VI} x 30k iterations, noise sigma = 1%
Run:  nohup python src/run_pinn_batch.py > logs/pinn_batch.log 2>&1 &
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "pinn")
SEEDS = range(10)


def job(args):
    mode, case, seed, iters, sigma = args
    import pinn
    name = "pinn_%s_%s_s%d_n%d%s.json" % (mode, case, seed, iters, "" if mode == "forward" else "_sig%g" % sigma)
    if os.path.exists(os.path.join(OUT, name)):
        return name + " (skipped)"
    r = pinn.train(seed, mode, case, sigma, iters, log_every=max(iters // 100, 1), threads=1, out_dir=OUT)
    f = r["final"]
    return "%s  relL2=%.3f  loss=%.3e  %.0fs" % (name, f["rel_l2"], f["loss"], f["sec"])


if __name__ == "__main__":
    tasks = [("inverse", c, s, 30000, 0.01) for c in ("V", "VI") for s in SEEDS]
    tasks += [("forward", "V", s, 100000, 0.0) for s in SEEDS]
    with Pool(2) as p:
        for line in p.imap_unordered(job, tasks):
            print(line, flush=True)
    print("ALL DONE", flush=True)
