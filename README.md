# Quantum VQLS Experiments for Fusion Plasma Applications

This repository contains a reproducible workflow for benchmarking **Variational Quantum Linear Solvers (VQLS)** against classical dense and Krylov solvers, with application to **spectral plasma models** such as SPECTRAX.  
The experiments combine **JAX** for differentiable classical solvers and **PennyLane** for quantum circuit simulations.

---

## 📂 Repository Structure

- **`quantum_build_K.py`**  
  Constructs physically motivated test matrices  
  \[
    K = I + V^\top D_0^{-1} U,
  \]  
  using Hermite polynomial bases to emulate velocity-space stiffness. Returns `K`, `U`, `V`, and diagonal entries of \(D_0^{-1}\).  

- **`quantum_vqls_run.py`**  
  Runs a single experiment:  
  1. Direct JAX dense solve (`jnp.linalg.solve`).  
  2. JAX Conjugate Gradient (CG) baseline.  
  3. PennyLane–JAX VQLS training loop.  
  Saves results to `.npz` for later analysis.  

- **`quantum_sweep_vqls_runs.py`**  
  Automates **grid sweeps** over matrix size `r` and RNG seeds. Calls `quantum_vqls_run.py` repeatedly and stores results in timestamped files.  

- **`quantum_grid_sweep_vqls.py`**  
  Higher-level orchestration of parameter sweeps. Supports custom grids of problem sizes, hyperparameters, and preconditioning flags.  

- **`quantum_tune_vqls_optuna.py`**  
  Integrates [Optuna](https://optuna.org/) for hyperparameter optimization of VQLS runs (learning rate, number of layers, shots, etc.). Can target loss minimization or relative error reduction.  

- **`quantum_plot_vqls_results.py`**  
  Loads one or more `.npz` results files and generates publication-quality plots:  
  - Residual histories (CG vs VQLS).  
  - Relative errors and wall-clock timings.  
  - Aggregated bar charts from sweeps.  
  Also exports LaTeX tables for manuscripts.

---

## ⚙️ Dependencies

- [JAX](https://github.com/jax-ml/jax) (≥0.6) with `jaxlib`
- [PennyLane](https://pennylane.ai/) (≥0.42)
- [SciPy](https://scipy.org/)
- [Optuna](https://optuna.org/) (for tuning)
- [Matplotlib](https://matplotlib.org/) (for plots)

Make sure to enable **double precision** for stability:

```bash
export JAX_ENABLE_X64=True
````

---

## ▶️ Example Usage

### Run a single experiment

```bash
python quantum_vqls_run.py --r 12 --seed 0
```

This produces `vqls_experiment_results_jax.npz`.

### Run a sweep of sizes/seeds

```bash
python quantum_sweep_vqls_runs.py --sizes 8 12 16 --seeds 0 1 2
```

### Hyperparameter tuning with Optuna

```bash
python quantum_tune_vqls_optuna.py --r 12 --trials 50
```

### Plot results

```bash
python quantum_plot_vqls_results.py --files vqls_experiment_results_jax.npz
```

Generates high-resolution `.png` figures and a `.tex` snippet for LaTeX integration.

---

## 📊 Outputs

* `.npz` files with:

  * Direct, CG, and VQLS solutions
  * Residual norms and relative errors
  * VQLS training histories
* Publication-ready figures:

  * Residual decay curves
  * Relative error vs solver
  * Wall-clock performance
* LaTeX tables for manuscripts

---

## 📘 References

* Harrow, Hassidim, Lloyd. *Quantum Algorithm for Linear Systems of Equations*. PRL (2009).
* Bravo-Prieto et al. *Variational Quantum Linear Solver*. arXiv:1909.05820.
* Stokes et al. *Quantum Natural Gradient*. Quantum 4, 269 (2020).
* Jorge et al. *SPECTRAX: A Differentiable Vlasov–Maxwell Spectral Solver*. GitHub (2025).

---

## ✨ Notes

* The code is modular: you can swap in different ansätze or cost functions.
* Designed for **reproducibility**: random seeds are fixed, results logged in `.npz`.
* Differentiability is maintained throughout via JAX (classical) and PennyLane (quantum).

---
