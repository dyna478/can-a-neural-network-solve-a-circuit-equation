# RLC seminar: Steps 2-3 (simulator + baselines)

Parallel RLC circuit from arXiv 2511.00043: R=20000, L=8, C=0.125e-6, free decay v(0)=1, v'(0)=0, T=0.03 s
(initial conditions and time span are OUR assumptions, the paper does not state them).

## Install
    pip install numpy scipy matplotlib torch

## Run (from this folder)
    python src/check_sim.py          # Step 2: 11 checks on the simulator, all must PASS (seconds)
    python figures/fig_step2.py      # Step 2 figure -> figures/step2_simulator.png

    python src/run_step3.py          # Step 3a+3b: curve fit + SINDy, 10 seeds x noise {0,1%,5%} (~1 min)
                                     #   -> results/classical.json
    python src/pinn.py 3000          # Step 3c quick test: one forward PINN, 3000 iterations (~10 s)
    python src/run_pinn_batch.py     # Step 3c full batch (2 worker processes), 10 seeds:
                                     #   forward 100k iters + inverse 30k iters (cases V and VI, noise 1%)
                                     #   ~50 min on 2 cores. Finished runs are skipped, so you can stop and
                                     #   restart it. -> results/pinn/*.json
    python src/aggregate.py          # median + IQR table of everything found in results/

For a faster PINN batch edit the tasks list at the bottom of src/run_pinn_batch.py
(fewer seeds, or iters=20000 instead of 100000).

## Files
- src/sim.py          ground-truth simulator (DOP853 + closed form + dimensionless form + noise)
- src/data.py         one dataset generator shared by ALL methods (same seed = same data)
- src/fit.py          3a curve fit on log(R,L,C), random starts; case V (v only) and VI (v and iL)
- src/sindy_run.py    3b SINDy (own STLSQ), smoothed-derivative vs integral form, driven case, v-only variant
- src/pinn.py         3c vanilla PINN, raw SI units, 3x25 tanh, Adam 1e-4, forward + inverse
- src/run_step3.py, src/run_pinn_batch.py, src/aggregate.py   runners

## Steps 4-5 (added)
    python src/diagnose.py                                  # loss and gradient magnitudes at initialisation -> results/diagnose.json
    python src/run_step45.py --workers 4 --groups heat iso scale   # Step 4: heat maps, cause isolation, scale sweep (45 runs, 30k its each)
    python src/run_step45.py --workers 4 --groups ablation         # Step 5: B, C, D x 10 seeds x 100k its (30 runs)
    python figures/fig_step3.py ; python figures/fig_step4.py      # figures (panels fill in as results/step45/ appears)
Send back the contents of results/step45/ (the .json files). Runs are skipped if their file already exists.


## Extra experiments (stiffness and high dimension)

Run from the project root (needs numpy, scipy, torch, matplotlib; see requirements.txt).

    # 0. sanity test, about 1 minute each
    python src/stiff.py pinn --quick --seeds 0
    python src/ladder.py --quick

    # 1. stiffness: classical solvers (about 20 s). Result already in results/stiff/classical.json
    python src/stiff.py classical

    # 2. stiffness: PINN, zeta = 5, 50, 200, two initial conditions, three variants (U, L, LF)
    python src/stiff.py pinn --workers 2 --seeds 0 1            # 36 runs, about 1 h on 2 cores; use --workers 4 if you have 4 cores

    # 3. high dimension: N coupled RLC circuits, 2N unknowns (A raw units, B dimensionless, G + Fourier features)
    python src/ladder.py --N 1 2 5 10 --variants A B G --seeds 0 1 --workers 2     # 24 runs, about 1 h

    # 4. figure -> figures/step7_stiff_ladder.png
    python figures/fig_extra.py

Results are written to results/stiff and results/ladder (one JSON per run, the scripts print a summary table at the end).
N = 1 of the ladder is exactly the single parallel RLC circuit (checked against the closed form to 1e-14).
