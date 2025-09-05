#!/usr/bin/env python3
"""
quantum_grid_sweep_vqls.py
Grid search over (r, seed, layers, lr, maxiter [, shots, diff]) for VQLS vs classical baselines.

Outputs one NPZ per run compatible with plot_vqls_results.py.

Examples:
  # Minimal: 2 sizes, 2 seeds, 2x2x2 hyperparam grid (8 configs x 4 runs = 32 files)
  python quantum_grid_sweep_vqls.py \
    --rs 12 24 --seeds 0 1 \
    --layers-grid 3 5 \
    --lr-grid 0.05 0.15 \
    --maxiter-grid 300 600 \
    --spd --symq

  # Include finite-shot and diff method variants
  python quantum_grid_sweep_vqls.py \
    --rs 12 --seeds 0 1 2 \
    --layers-grid 3 4 \
    --lr-grid 0.05 0.1 0.2 \
    --maxiter-grid 300 500 \
    --shots-grid analytic 512 2048 \
    --diff-grid backprop param-shift \
    --outdir runs_grid

  # Skip VQLS (baselines only) to pre-compute classical references
  python quantum_grid_sweep_vqls.py --rs 12 24 --seeds 0 1 --no-vqls
"""

import os
import sys
import argparse
import itertools as it
import numpy as np
from datetime import datetime

# Make sure we can import siblings
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from quantum_vqls_run import run_experiment
import quantum_vqls_run as qvr  # for monkey-patching vqls_train_jax

def parse_shots_grid(shots_tokens):
    """Parse shots-grid values: allow 'analytic' (-> None) or integers."""
    out = []
    for tok in shots_tokens:
        if isinstance(tok, str) and tok.lower() in ("analytic", "none"):
            out.append(None)
        else:
            try:
                out.append(int(tok))
            except Exception:
                raise ValueError(f"Invalid shots value: {tok}")
    return out

def main():
    ap = argparse.ArgumentParser()
    # Problem sets
    ap.add_argument("--rs", type=int, nargs="+", default=[12, 24, 36],
                    help="problem sizes r")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="random seeds")

    # Grid hyperparameters
    ap.add_argument("--layers-grid", type=int, nargs="+", default=[3, 5],
                    help="grid for VQLS layers")
    ap.add_argument("--lr-grid", type=float, nargs="+", default=[0.05, 0.15],
                    help="grid for VQLS learning rate")
    ap.add_argument("--maxiter-grid", type=int, nargs="+", default=[300, 600],
                    help="grid for VQLS max iterations")

    # Optional grids
    ap.add_argument("--shots-grid", nargs="*", default=["analytic"],
                    help="grid for shots: 'analytic' or integers, e.g. 512 2048")
    ap.add_argument("--diff-grid", nargs="*", default=["backprop"],
                    choices=["backprop", "param-shift"],
                    help="grid for differentiation method")

    # Global options
    ap.add_argument("--no-vqls", action="store_true",
                    help="skip VQLS (only direct and CG)")
    ap.add_argument("--spd", action="store_true",
                    help="enforce SPD for CG (recommended)")
    ap.add_argument("--symq", action="store_true",
                    help="symmetrize K for quantum loss")

    ap.add_argument("--outdir", type=str, default="runs_grid",
                    help="output directory")
    ap.add_argument("--tag", type=str, default="",
                    help="extra tag appended to filenames")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Parse shots grid
    shots_grid = parse_shots_grid(args.shots_grid)

    # Build full Cartesian product of configs
    configs = list(it.product(
        args.rs,
        args.seeds,
        args.layers_grid,
        args.lr_grid,
        args.maxiter_grid,
        shots_grid,
        args.diff_grid
    ))

    print(f"Total runs: {len(configs)} "
          f"(rs={len(args.rs)}, seeds={len(args.seeds)}, "
          f"layers={len(args.layers_grid)}, lr={len(args.lr_grid)}, "
          f"maxiter={len(args.maxiter_grid)}, shots={len(shots_grid)}, "
          f"diff={len(args.diff_grid)})")

    # Monkey-patch vqls_train_jax so run_experiment picks up the hyperparams per run
    orig_vqls_train = qvr.vqls_train_jax

    results_index = []
    for (r, seed, layers, lr, maxiter, shots, diff) in configs:
        print(f"\n=== r={r} seed={seed} | layers={layers} lr={lr} maxiter={maxiter} "
              f"| shots={'analytic' if shots is None else shots} diff={diff} ===")

        def vqls_train_jax_wrapped(K_np, g_np, **_ignored):
            return orig_vqls_train(
                K_np=K_np, g_np=g_np,
                n_layers=layers, lr=lr, maxiter=maxiter,
                shots=shots, use_backprop=(diff == "backprop")
            )

        qvr.vqls_train_jax = vqls_train_jax_wrapped  # patch for this run

        out = run_experiment(
            r=r, seed=seed,
            use_vqls=not args.no_vqls,
            enforce_spd_for_cg=args.spd,
            symmetrize_K_for_q=args.symq
        )

        # Metadata
        meta = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "r": r, "seed": seed,
            "vqls_used": bool(not args.no_vqls),
            "layers": layers, "lr": lr, "maxiter": maxiter,
            "shots": shots if shots is not None else "analytic",
            "diff": diff,
            "enforce_spd_for_cg": bool(args.spd),
            "symmetrize_K_for_q": bool(args.symq),
            "tag": args.tag,
        }

        # Filename
        name_bits = [
            f"r{r}", f"seed{seed}",
            f"L{layers}", f"lr{lr:g}", f"it{maxiter}",
            ("analytic" if shots is None else f"shots{shots}"),
            ("bp" if diff == "backprop" else "ps"),
        ]
        if args.spd:  name_bits.append("spd")
        if args.symq: name_bits.append("symq")
        if args.no_vqls: name_bits.append("novqls")
        if args.tag: name_bits.append(args.tag)
        fname = "vqls_" + "_".join(name_bits) + ".npz"
        outpath = os.path.join(args.outdir, fname)

        # Save
        np.savez(
            outpath,
            **{k: v for k, v in out.items()
               if isinstance(v, (np.ndarray, list, float, int))},
            meta=str(meta)
        )
        print(f"Saved {outpath}")
        results_index.append(outpath)

    # restore original
    qvr.vqls_train_jax = orig_vqls_train

    # Write an index file
    index_path = os.path.join(args.outdir, "index.txt")
    with open(index_path, "w") as f:
        for p in results_index:
            f.write(p + "\n")

    print(f"\nWrote index: {index_path}")
    print(f"Plot with:  python quantum_plot_vqls_results.py --files \"{args.outdir}/*.npz\"")

if __name__ == "__main__":
    main()
