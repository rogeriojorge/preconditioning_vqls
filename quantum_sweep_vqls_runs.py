#!/usr/bin/env python3
"""
sweep_vqls_runs.py
Run multiple experiments from quantum_vqls_run.py over (r, seed) grids and save
each result into an NPZ file that plot_vqls_results.py can consume.

Examples:
  # Single sweep (default settings)
  python sweep_vqls_runs.py --rs 12 16 24 32 --seeds 0 1 2

  # Custom VQLS hyperparameters + SPD on for CG + symmetrize K for quantum loss
  python sweep_vqls_runs.py --rs 12 24 36 --seeds 0 1 2 3 \
      --layers 4 --lr 0.08 --maxiter 500 --spd --symq

  # Skip VQLS (only classical baselines), different output dir
  python sweep_vqls_runs.py --rs 12 24 36 --seeds 0 1 --no-vqls --outdir runs_baseline
"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime

# Ensure we can import quantum_vqls_run from the same folder
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from quantum_vqls_run import run_experiment, vqls_train_jax

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", type=int, nargs="+", default=[12, 16, 24, 32],
                    help="list of problem sizes r to run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="list of RNG seeds per r")
    ap.add_argument("--outdir", type=str, default="runs_vqls",
                    help="output directory for NPZ files")
    ap.add_argument("--no-vqls", action="store_true",
                    help="skip VQLS (only direct and CG)")
    ap.add_argument("--spd", action="store_true",
                    help="enforce SPD construction of K for CG (recommended for CG)")
    ap.add_argument("--symq", action="store_true",
                    help="symmetrize K for quantum loss (optional stabilization)")

    # VQLS hyperparameters (passed via run_experiment defaults; we’ll record them)
    ap.add_argument("--layers", type=int, default=3, help="VQLS: number of ansatz layers")
    ap.add_argument("--lr", type=float, default=0.15, help="VQLS: learning rate")
    ap.add_argument("--maxiter", type=int, default=300, help="VQLS: max iterations")
    ap.add_argument("--shots", type=int, default=None, help="VQLS: shots (None for analytic)")
    ap.add_argument("--backprop", action="store_true",
                    help="use backprop diff (on default.qubit.jax); otherwise parameter-shift")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # We’ll call run_experiment() but we also want to record the hyperparams used
    # The run_experiment in your file currently uses internal defaults for VQLS.
    # To ensure those match CLI flags, we can monkey-patch vqls_train_jax wrapper here.
    # (Light touch: wrap the original with a closure carrying CLI hyperparams.)
    orig_vqls_train = vqls_train_jax

    def vqls_train_jax_wrapped(K_np, g_np, **_ignored):
        return vqls_train_jax(
            K_np=K_np, g_np=g_np,
            n_layers=args.layers, lr=args.lr, maxiter=args.maxiter,
            shots=args.shots, use_backprop=args.backprop
        )

    # Inject our wrapped version into the imported module’s namespace
    import quantum_vqls_run as qvr
    qvr.vqls_train_jax = vqls_train_jax_wrapped

    # Sweep
    results_index = []
    for r in args.rs:
        for seed in args.seeds:
            print(f"\n=== Running r={r}, seed={seed} ===")
            out = run_experiment(
                r=r, seed=seed, use_vqls=not args.no_vqls,
                enforce_spd_for_cg=args.spd,
                symmetrize_K_for_q=args.symq
            )

            # Inject metadata for plotting/traceability
            meta = {
                "r": r,
                "seed": seed,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "vqls_used": bool(not args.no_vqls),
                "vqls_layers": args.layers,
                "vqls_lr": args.lr,
                "vqls_maxiter": args.maxiter,
                "vqls_shots": args.shots if args.shots is not None else "analytic",
                "vqls_diff": "backprop" if args.backprop else "parameter-shift",
                "enforce_spd_for_cg": bool(args.spd),
                "symmetrize_K_for_q": bool(args.symq),
            }

            # Filename includes key knobs for easy filtering
            tag = f"r{r}_seed{seed}"
            tag += "_spd" if args.spd else ""
            tag += "_symq" if args.symq else ""
            tag += "_novqls" if args.no_vqls else ""
            outpath = os.path.join(args.outdir, f"vqls_{tag}.npz")

            # Save NPZ: keep original numeric arrays and add metadata fields
            # (plot_vqls_results.py ignores unknown fields, so this is safe)
            np.savez(
                outpath,
                **{k: v for k, v in out.items()
                   if isinstance(v, (np.ndarray, list, float, int))},
                meta=str(meta)
            )
            print(f"Saved {outpath}")
            results_index.append(outpath)

    # Also write an index file for convenience
    index_path = os.path.join(args.outdir, "index.txt")
    with open(index_path, "w") as f:
        for p in results_index:
            f.write(p + "\n")
    print(f"\nWrote index: {index_path}")

    print("\nNext: make publication figures with")
    print(f"  python quantum_plot_vqls_results.py --files \"{args.outdir}/*.npz\"")

if __name__ == "__main__":
    main()
