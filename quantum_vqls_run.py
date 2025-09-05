# quantum_vqls_run.py (JAX-only, float64, fixed QNode output)
# Classical JAX solve vs JAX-CG vs PennyLane-JAX VQLS on K built from quantum_build_K.build_K
from jax import config as jax_config
jax_config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp

import time
import numpy as np
from quantum_build_K import build_K  # returns numpy arrays; converted to jax arrays below
import pennylane as qml

def _make_device(n_wires, shots=None):
    """Prefer JAX-backed device; fall back to default.qubit if unavailable."""
    try:
        return qml.device("default.qubit.jax", wires=n_wires, shots=shots)
    except Exception:
        return qml.device("default.qubit", wires=n_wires, shots=shots)

# -------------------------------
# JAX classical solves (differentiable, float64)
# -------------------------------
def classical_solve_jax(K, g):
    """Direct dense solve with JAX (differentiable)."""
    t0 = time.time()
    y = jnp.linalg.solve(K, g)
    t = time.time() - t0
    res = jnp.linalg.norm(K @ y - g)
    return y, res, t

def cg_jax(A, b, x0=None, tol=1e-10, maxiter=1000):
    """
    Conjugate Gradient in JAX (SPD assumption).
    A: (n,n) jnp array, b: (n,), x0 optional.
    Returns (x, resid_norm, iters, elapsed_time)
    """
    if x0 is None:
        x0 = jnp.zeros_like(b)

    def body_fun(state):
        x, r, p, k = state
        Ap = A @ p
        rr = jnp.vdot(r, r).real
        alpha = rr / jnp.vdot(p, Ap).real
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        beta = jnp.vdot(r_new, r_new).real / rr
        p_new = r_new + beta * p
        return (x_new, r_new, p_new, k + 1)

    def cond_fun(state):
        x, r, p, k = state
        return (jnp.linalg.norm(r) > tol) & (k < maxiter)

    r0 = b - A @ x0
    p0 = r0
    k0 = jnp.array(0, dtype=jnp.int32)
    t0 = time.time()
    x_fin, r_fin, p_fin, k_fin = jax.lax.while_loop(cond_fun, body_fun, (x0, r0, p0, k0))
    t = time.time() - t0
    resid_norm = jnp.linalg.norm(r_fin)
    return x_fin, resid_norm, k_fin, t

# -------------------------------
# PennyLane VQLS (JAX interface)
# -------------------------------
def vqls_train_jax(K_np, g_np, n_layers=3, lr=0.08, maxiter=500, shots=None, use_backprop=True):
    """VQLS with an affine head x = alpha*z(theta) + beta, trained end-to-end (JAX)."""
    K = jnp.asarray(K_np, dtype=jnp.float64)
    g = jnp.asarray(g_np, dtype=jnp.float64)
    r = K.shape[0]
    n_wires = int(np.ceil(np.log2(max(2, r))))

    dev = _make_device(n_wires, shots=shots)
    diff_method = "backprop" if use_backprop else "parameter-shift"

    def ansatz(params):
        params = params.reshape((n_layers, 2 * n_wires))
        for layer in range(n_layers):
            for i in range(n_wires):
                qml.RY(params[layer, i], wires=i)
            for i in range(n_wires - 1):
                qml.CNOT(wires=[i, i + 1])
            for i in range(n_wires):
                qml.RZ(params[layer, n_wires + i], wires=i)

    @qml.qnode(dev, interface="jax", diff_method=diff_method)
    def circuit(theta):
        ansatz(theta)
        # Return list of expvals; we coerce to a JAX array in loss_fn
        return [qml.expval(qml.PauliZ(i % n_wires)) for i in range(r)]

    # parameters: quantum theta (n_params,), alpha (r,), beta (r,)
    key = jax.random.PRNGKey(0)
    n_params = n_layers * 2 * n_wires
    theta0 = jax.random.normal(key, (n_params,), dtype=jnp.float64) * 0.1
    alpha0 = jnp.ones((r,), dtype=jnp.float64)          # start near identity scaling
    beta0  = jnp.zeros((r,), dtype=jnp.float64)         # zero shift

    # pack/unpack helpers
    def pack(theta, alpha, beta):
        return jnp.concatenate([theta, alpha, beta])
    def unpack(w):
        theta = w[:n_params]
        alpha = w[n_params:n_params+r]
        beta  = w[n_params+r:n_params+2*r]
        return theta, alpha, beta

    def model_x(theta, alpha, beta):
        z = jnp.asarray(circuit(theta))                 # [-1,1]^r, JAX array
        return alpha * z + beta                         # R^r

    def loss_fn(w):
        theta, alpha, beta = unpack(w)
        x = model_x(theta, alpha, beta)
        rvec = K @ x - g
        return jnp.vdot(rvec, rvec).real

    @jax.jit
    def step(w):
        grads = jax.grad(loss_fn)(w)
        return w - lr * grads

    w = pack(theta0, alpha0, beta0)

    residuals = []
    t0 = time.time()
    for it in range(maxiter):
        w = step(w)
        if it % 10 == 0 or it == maxiter - 1:
            curr = loss_fn(w)
            residuals.append(float(jnp.sqrt(curr)))
            print(f"VQLS-JAX iter {it:4d}  sqrt(loss)={float(jnp.sqrt(curr)):.3e}")
            if curr < 1e-16:
                break
    total_time = time.time() - t0

    theta, alpha, beta = unpack(w)
    x_vqls = model_x(theta, alpha, beta)
    final_res = float(jnp.linalg.norm(K @ x_vqls - g))
    return np.array(x_vqls), final_res, total_time, residuals

# -------------------------------
# Experiment driver
# -------------------------------
def run_experiment(r=12, seed=0, use_vqls=True, enforce_spd_for_cg=True, symmetrize_K_for_q=False):
    # Build K (numpy, float64)
    K_np, U_np, V_np, D0_inv_np = build_K(
        N_f=128, r=r, seed=seed, growth=1.3, dtype=np.float64, spd=enforce_spd_for_cg
    )
    # Optional symmetrization for the VQLS loss (not required, but sometimes stabilizes)
    if symmetrize_K_for_q:
        K_np = 0.5 * (K_np + K_np.T)

    K = jnp.asarray(K_np, dtype=jnp.float64)
    rng = np.random.default_rng(seed + 1)
    g_np = rng.standard_normal(r).astype(np.float64)
    g = jnp.asarray(g_np)

    # JAX direct solve
    y_ref, res_ref, t_ref = classical_solve_jax(K, g)
    print(f"Classical solve: res {float(res_ref):.3e} time {t_ref:.6f}s")

    # JAX CG (safe if enforce_spd_for_cg=True)
    y_cg, res_cg, it_cg, t_cg = cg_jax(K, g, tol=1e-12, maxiter=2000)
    print(f"CG (JAX):       res {float(res_cg):.3e} iters {int(it_cg)} time {t_cg:.6f}s")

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
    }

    if use_vqls:
        # use_backprop=True is faster on default.qubit.jax; set False to force parameter-shift
        x_vqls, res_vqls, t_vqls, resid_hist = vqls_train_jax(
            K_np=np.array(K), g_np=np.array(g), n_layers=3, lr=0.15, maxiter=300,
            shots=None, use_backprop=True
        )
        rel_err = float(np.linalg.norm(x_vqls - np.array(y_ref)) / np.linalg.norm(np.array(y_ref)))
        print(f"VQLS (JAX):     res {res_vqls:.3e} time {t_vqls:.3f}s rel_err {rel_err:.3e}")
        out.update({
            "x_vqls": x_vqls,
            "res_vqls": res_vqls,
            "t_vqls": t_vqls,
            "vqls_residuals": resid_hist,
            "vqls_rel_err": rel_err,
        })

    return out

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--r", type=int, default=12, help="dimension of K (r x r)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-vqls", action="store_true", help="skip VQLS")
    parser.add_argument("--no-spd", action="store_true", help="do not enforce SPD for CG")
    parser.add_argument("--symq", action="store_true", help="symmetrize K for quantum loss")
    args = parser.parse_args()

    out = run_experiment(
        r=args.r, seed=args.seed, use_vqls=not args.no_vqls,
        enforce_spd_for_cg=not args.no_spd, symmetrize_K_for_q=args.symq
    )

    np.savez("vqls_experiment_results_jax.npz", **{
        k: v for k, v in out.items()
        if isinstance(v, (np.ndarray, list, float, int))
    })
    print("Saved vqls_experiment_results_jax.npz")
