#!/usr/bin/env python3
"""
tune_vqls_optuna.py
Hyperparameter tuning for PennyLane-JAX VQLS using Optuna.

- Optimizes VQLS hyperparameters for a given set of (r, seed) problems built via build_K
- Saves every trial's result as an NPZ file compatible with plot_vqls_results.py
- Supports single-objective ("residual") or multi-objective ("residual,time")
- Uses MedianPruner for efficient early stopping and TPE sampler

Examples:
  # Single-objective (minimize final residual) on r=12 for 30 trials
  python tune_vqls_optuna.py --rs 12 --seeds 0 1 2 --trials 30 --mode residual

  # Multi-objective (minimize residual and time) on r=12,16 with a SQLite study
  python tune_vqls_optuna.py --rs 12 16 --seeds 0 1 --trials 40 --mode residual,time \
      --storage sqlite:///optuna_vqls.db --study VQLS_MO --spd --symq

  # Use hardware-like sampling (finite shots) and parameter-shift
  python tune_vqls_optuna.py --rs 12 --seeds 0 --trials 20 --min-shots 256 --max-shots 4096 --force-ps

Outputs:
  - NPZ files under outdir/ containing:
      K, g, y_ref, res_ref, t_ref, y_cg, res_cg, it_cg, t_cg,
      x_vqls, res_vqls, t_vqls, vqls_residuals, vqls_rel_err,
      meta (string with hyperparameters & trial info)
  - If --storage is provided, results persisted in Optuna storage (e.g., SQLite)
"""

import os
import sys
import time
import argparse
import numpy as np
from datetime import datetime

# --- JAX: enable float64 before importing jax.numpy ---
from jax import config as jax_config
jax_config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp
import optuna

# Local imports
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from quantum_build_K import build_K
from quantum_vqls_run import (
    classical_solve_jax,
    cg_jax,
    vqls_train_jax,   # we'll call this with sampled hyperparams
)

def run_one_instance(r: int, seed: int, enforce_spd_for_cg: bool, symmetrize_K_for_q: bool,
                     n_layers: int, lr: float, maxiter: int, shots, use_backprop: bool):
    """
    Build one problem instance and run direct, CG, and VQLS with given hyperparams.
    Returns a dict with all fields needed by the plotting pipeline.
    """
    # Build K (float64); SPD option ensures CG well-posed
    K_np, U_np, V_np, D0_inv_np = build_K(
        N_f=128, r=r, seed=seed, growth=1.3, dtype=np.float64, spd=enforce_spd_for_cg
    )
    if symmetrize_K_for_q:
        K_np = 0.5 * (K_np + K_np.T)

    K = jnp.asarray(K_np, dtype=jnp.float64)
    g_np = np.random.default_rng(seed + 1).standard_normal(r).astype(np.float64)
    g = jnp.asarray(g_np)

    # Direct JAX solve
    y_ref, res_ref, t_ref = classical_solve_jax(K, g)

    # JAX CG (SPD assumed)
    y_cg, res_cg, it_cg, t_cg = cg_jax(K, g, tol=1e-12, maxiter=2000)

    # VQLS-JAX with sampled hyperparams
    t0 = time.time()
    x_vqls_np, res_vqls, t_vqls_q, resid_hist = vqls_train_jax(
        K_np=np.array(K), g_np=np.array(g),
        n_layers=n_layers, lr=lr, maxiter=maxiter,
        shots=shots, use_backprop=use_backprop
    )
    t_vqls = time.time() - t0  # wall-clock including python overhead (conservative)

    # Relative error vs direct solution
    denom = float(np.linalg.norm(np.array(y_ref)))
    rel_err = float(np.linalg.norm(x_vqls_np - np.array(y_ref)) / denom) if denom > 0 else np.nan

    out = {
        "K": np.array(K, dtype=np.float64),
        "g": np.array(g, dtype=np.float64),
        "y_ref": np.array(y_ref, dtype=np.float64),
        "res_ref": float(res_ref),
        "t_ref": float(t_ref),
        "y_cg": np.array(y_cg, dtype=np.float64),
        "res_cg": float(res_cg),
        "it_cg": int(it_cg),
        "t_cg": float(t_cg),
        "x_vqls": np.array(x_vqls_np, dtype=np.float64),
        "res_vqls": float(res_vqls),
        "t_vqls": float(t_vqls),
        "vqls_residuals": np.array(resid_hist, dtype=float),
        "vqls_rel_err": float(rel_err),
    }
    return out

def make_objective(args, r: int, seed: int):
    """
    Returns an Optuna objective callable sampling hyperparams and evaluating one instance.
    Supports single-objective (residual) or multi-objective (residual, time).
    """
    mode = args.mode.replace(" ", "")
    multi = (mode == "residual,time")

    def objective(trial: optuna.trial.Trial):
        # Sample hyperparameters
        n_layers = trial.suggest_int("n_layers", args.min_layers, args.max_layers)
        lr = trial.suggest_float("lr", args.min_lr, args.max_lr, log=True)
        maxiter = trial.suggest_int("maxiter", args.min_iter, args.max_iter, log=False)

        # shots: analytic (None) or finite shots (integer)
        if args.min_shots is None and args.max_shots is None:
            shots = None
        else:
            # allow sampling None as a categorical option if include_analytic is True
            choices = []
            if args.include_analytic:
                choices.append("analytic")
            if args.min_shots is not None and args.max_shots is not None:
                # Sample a power-of-two-like range via log scale
                shots = trial.suggest_int("shots", args.min_shots, args.max_shots, log=True)
                choices.append(shots)
            # If both present, choose
            if len(choices) == 0:
                shots = None
            elif len(choices) == 1:
                shots = None if choices[0] == "analytic" else int(choices[0])
            else:
                pick = trial.suggest_categorical("shots_choice", choices)
                shots = None if pick == "analytic" else int(pick)

        # differentiation method
        use_backprop = (not args.force_ps)

        # Run one instance
        out = run_one_instance(
            r=r, seed=seed,
            enforce_spd_for_cg=args.spd, symmetrize_K_for_q=args.symq,
            n_layers=n_layers, lr=lr, maxiter=maxiter,
            shots=shots, use_backprop=use_backprop
        )

        # Save trial NPZ so it's plot-ready
        tag = f"r{r}_seed{seed}_trial{trial.number}"
        tag += "_spd" if args.spd else ""
        tag += "_symq" if args.symq else ""
        tag += "_ps" if args.force_ps else "_bp"
        if shots is None:
            tag += "_analytic"
        else:
            tag += f"_shots{shots}"
        outpath = os.path.join(args.outdir, f"optuna_{tag}.npz")

        meta = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "trial_number": trial.number,
            "r": r, "seed": seed,
            "n_layers": n_layers, "lr": lr, "maxiter": maxiter,
            "shots": shots if shots is not None else "analytic",
            "diff": "parameter-shift" if args.force_ps else "backprop",
            "enforce_spd_for_cg": bool(args.spd),
            "symmetrize_K_for_q": bool(args.symq),
            "objective": mode,
        }
        np.savez(outpath, **out, meta=str(meta))

        # Report intermediate values to enable pruning
        trial.report(out["res_vqls"], step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()

        if multi:
            # Minimize both residual and time
            return out["res_vqls"], out["t_vqls"]
        else:
            # Single objective: minimize final residual
            return out["res_vqls"]

    return objective

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", type=int, nargs="+", default=[12], help="list of r values")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2], help="list of seeds")
    ap.add_argument("--outdir", type=str, default="runs_optuna", help="output directory")
    ap.add_argument("--trials", type=int, default=30, help="trials per (r,seed)")
    ap.add_argument("--mode", type=str, default="residual",
                    choices=["residual", "residual,time"],
                    help="optimize final residual or (residual,time) multi-objective")
    ap.add_argument("--storage", type=str, default=None,
                    help='Optuna storage URL (e.g., "sqlite:///optuna_vqls.db")')
    ap.add_argument("--study", type=str, default=None, help="study name")
    ap.add_argument("--sampler", type=str, default="tpe", choices=["tpe", "random"])
    ap.add_argument("--pruner", type=str, default="median", choices=["median", "nop"])

    # Problem options
    ap.add_argument("--spd", action="store_true", help="enforce SPD for CG (recommended)")
    ap.add_argument("--symq", action="store_true", help="symmetrize K for quantum loss")

    # Hyperparameter search spaces
    ap.add_argument("--min-layers", type=int, default=2)
    ap.add_argument("--max-layers", type=int, default=6)
    ap.add_argument("--min-lr", type=float, default=1e-3)
    ap.add_argument("--max-lr", type=float, default=3e-1)
    ap.add_argument("--min-iter", type=int, default=100)
    ap.add_argument("--max-iter", type=int, default=800)

    # Shots: None = analytic; if min/max given, sample integer shots; include_analytic allows picking None
    ap.add_argument("--min-shots", type=int, default=None)
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--include-analytic", action="store_true", help="allow analytic (shots=None) as a choice")

    # Differentiation mode
    ap.add_argument("--force-ps", action="store_true",
                    help="force parameter-shift (default is backprop on default.qubit.jax)")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Sampler & pruner
    if args.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, group=True)
    else:
        sampler = optuna.samplers.RandomSampler(seed=0)

    if args.pruner == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1)
    else:
        pruner = optuna.pruners.NopPruner()

    # Study directions
    if args.mode == "residual,time":
        directions = ["minimize", "minimize"]
    else:
        directions = ["minimize"]

    # Run loop over (r, seed)
    for r in args.rs:
        for seed in args.seeds:
            study_name = args.study or f"VQLS_r{r}_seed{seed}_{args.mode}"
            study = optuna.create_study(
                directions=directions,
                study_name=study_name,
                storage=args.storage,
                load_if_exists=True,
                sampler=sampler,
                pruner=pruner,
            )
            print(f"\n=== Study: {study_name} | r={r}, seed={seed} | trials={args.trials} ===")

            objective = make_objective(args, r=r, seed=seed)
            study.optimize(objective, n_trials=args.trials, show_progress_bar=True, gc_after_trial=True)

            # Print best results
            if args.mode == "residual,time":
                print("Best Pareto front (first 5):")
                for t in study.best_trials[:5]:
                    print(f"  values={t.values}, params={t.params}")
            else:
                best = study.best_trial
                print(f"Best trial: value={best.value:.3e}, params={best.params}")

    print(f"\nDone. NPZ files saved under: {args.outdir}")
    print(f"Plot with:  python quantum_plot_vqls_results.py --files \"{args.outdir}/*.npz\"")

if __name__ == "__main__":
    main()
