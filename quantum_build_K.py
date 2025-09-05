# quantum_build_K.py
# Build physically-motivated small dense matrix K = I + V^T D0^{-1} U
import numpy as np
from scipy.special import eval_hermite

def build_D0_diag(N_H, scale=1.0, growth=1.25, dtype=np.float64):
    modes = np.arange(1, N_H+1, dtype=dtype)
    diag = scale * (growth ** (modes - 1))
    return diag.astype(dtype)

def hermite_basis(x, M, dtype=np.float64):
    H = np.vstack([eval_hermite(n, x) for n in range(M)]).T
    return H.astype(dtype)

def build_UV(N_f, r, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, N_f, dtype=dtype)
    H = hermite_basis(x, r, dtype=dtype)              # N_f x r
    Q, _ = np.linalg.qr(H + 1e-6 * rng.standard_normal(H.shape).astype(dtype))
    U = Q * (dtype(0.01) * (1 + dtype(0.5) * rng.random(r, dtype=dtype)))
    V = Q * (dtype(0.01) * (1 + dtype(0.5) * rng.random(r, dtype=dtype)))
    return U.astype(dtype), V.astype(dtype)

def build_K(N_f=128, N_H=None, r=12, seed=0, growth=1.25, dtype=np.float64, spd=False):
    """
    Build K = I + V^T D0^{-1} U  (r x r).
    If spd=True, enforce SPD via K = I + (D0^{-1/2} U)^T (D0^{-1/2} U).
    Returns: K, U, V, D0_inv  (all dtype)
    """
    if N_H is None:
        N_H = N_f
    D0_diag = build_D0_diag(N_H, growth=growth, dtype=dtype)
    U, V = build_UV(N_f, r, seed=seed, dtype=dtype)
    D0_inv = (1.0 / D0_diag[:N_f]).astype(dtype)

    I = np.eye(r, dtype=dtype)

    if spd:
        # Make SPD small dense: K = I + (D0^{-1/2} U)^T (D0^{-1/2} U)
        D0_invsqrt = np.sqrt(D0_inv)
        W = (U.T * D0_invsqrt).T  # N_f x r
        K = I + W.T @ W
    else:
        # General (not guaranteed SPD)
        K = I + (V.T * D0_inv) @ U

    return K.astype(dtype), U.astype(dtype), V.astype(dtype), D0_inv.astype(dtype)
