"""MULTI-CCD FOCAL-PLANE GAUSSIAN PROCESS, FISHER SUFFICIENT STATISTICS, AND STAGE-2 SOLVER.

Unified, low-memory, zero-recompilation GP and Schur-complement pixel-Fisher
engine of ``rung2_nonaffine`` and of ``pipeline``'s exports:
- Focal-plane polynomial + per-CCD Legendre jumps + wind-anisotropic cross-CCD
  atmospheric GP kernels,
- Fast analytic-gradient Empirical Bayes hyperparameter & noise calibration
  (vectorized NumPy + in-place LAPACK on CPU, single-compile padded JAX on GPU),
- Fast coupled 3x3 Fisher GP solver with:
  * Exact ``q_k = C_0 p_k`` Block-Jacobi PCG (zero ``K_tr`` retention after
    factorization and zero ``K @ p`` matvecs inside PCG),
  * Exact rank-k Sherman-Morrison-Woodbury IRLS updates across passes (zero
    refactorization on passes 1+),
  * Structured/chunked ``K_te @ alpha`` prediction (zero ``K_te`` materialization),
  * Column-blocked Fortran-order LAPACK ``dpotrf``/``dtrtri`` on CPU (and
    mixed-precision local ``spotrf``/``strtri`` + exact float64 polynomial
    Woodbury + iterative refinement for large N > 3072 exposures),
- Exact 1D separable spectral differentiation for Schur-complement 3x3 pixel
  Fisher matrices (zero 2D FFT padding overhead).
"""

import math
import os
from typing import Optional

from tael import _runtime

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_runtime.configure_xla_gpu()

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import lapack
from scipy.optimize import minimize

from tael.render import (
    STAR_BUCKETS,
    next_bucket,
    on_cpu,
    spectral_diff_matrix_1d,
    stamp_lie_derivatives,
)
from tael import psfex_reg as R

jax.config.update("jax_enable_x64", True)

# Log-hyperparameters [log_c, log_l, log_q, log_amp, log_theta, a1, a2]. The rms over chips of a chip's own offset,
# slopes and curvatures (the first three) stays as it is here; each exposure fits the other four from these values.
# A chip's slope in ln(PSF area) is up to 0.03, much the same on every exposure.
STAR_FIELD_SHAPE_PARAMS = np.array(
    [np.log(0.0023), np.log(0.00093), np.log(0.0002), np.log(0.0095), np.log(30.0), 0.0, 0.0],
    dtype=np.float64,
)
STAR_FIELD_SIZE_PARAMS = np.array(
    [np.log(0.0215), np.log(0.0050), np.log(0.0028), np.log(0.0465), np.log(30.0), 0.0, 0.0],
    dtype=np.float64,
)

# Physical flux-linear brighter-fatter constants (normalized to per-mag slope at mag=20)
BF_MAG_REF: float = 20.0
BF_NORM: float = 0.4 * float(np.log(10.0))
BF_X_FAINT: float = 1.0 / BF_NORM  # exact zero-flux (F -> 0) asymptote (+1.0857)

# Threshold above which we factor C_loc = K_ccd + K_atm + R in float32 and restore
# K_poly = P P^T + iterative refinement in exact float64 (cuts RAM 2x and flops 2.5x).
_MIXED_PREC_N_THRESH = 3072
_WB_BUCKETS = (64, 128, 256, 512)


def flux_linear_bf_coord(mag: np.ndarray) -> np.ndarray:
    """Physical flux-linear brighter-fatter coordinate ``x_bf(mag)`` with exact ``F -> 0`` asymptote.

    @sc [decision:star_selection_psf.psf_brighter_fatter]
    """
    dm = np.clip(np.asarray(mag, dtype=np.float64) - BF_MAG_REF, -2.5, 10.0)
    return (1.0 - np.power(10.0, -0.4 * dm)) / BF_NORM


def huber_slope(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    huber_k: float = 2.5,
    n_iter: int = 5,
) -> float:
    """Huber-robust weighted linear regression slope ``dy/dx``."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if ok.sum() < 15:
        return 0.0
    x, y, w0 = x[ok], y[ok], w[ok]
    rw = np.ones_like(w0)
    slope = 0.0
    for _ in range(n_iter):
        wt = w0 * rw
        wsum = float(np.sum(wt))
        if wsum <= 1e-18:
            return 0.0
        xm = float(np.sum(wt * x) / wsum)
        ym = float(np.sum(wt * y) / wsum)
        dx = x - xm
        dy = y - ym
        den = float(np.sum(wt * dx * dx))
        if den <= 1e-18:
            return 0.0
        slope = float(np.sum(wt * dx * dy) / den)
        res = dy - slope * dx
        sig = 1.4826 * float(np.median(np.abs(res))) + 1e-8
        rw = np.minimum(1.0, huber_k * sig / np.maximum(np.abs(res), 1e-12))
    return slope


def huber_slopes_with_offset(
    x: np.ndarray,
    residuals_3: np.ndarray,
    weights_3: np.ndarray,
    huber_k: float = 2.5,
    n_iter: int = 5,
) -> np.ndarray:
    """Huber-robust slopes with ``x`` of each column of ``residuals_3``, beside a free
    offset, both under a wide Gaussian prior around zero."""
    slopes = np.zeros(residuals_3.shape[1], dtype=np.float64)
    prior = np.diag([1e-4, 1e-4])
    for i, (y, w) in enumerate(zip(residuals_3.T, weights_3.T)):
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
        if ok.sum() < 10:
            continue
        X, y, w = np.column_stack([np.ones(ok.sum()), x[ok]]), y[ok], w[ok]
        rw = np.ones_like(w)
        for _ in range(n_iter):
            Xw = X * (w * rw)[:, None]
            beta = np.linalg.solve(X.T @ Xw + prior, Xw.T @ y)
            res = y - X @ beta
            sig = 1.4826 * float(np.median(np.abs(res))) + 1e-8
            rw = np.minimum(1.0, huber_k * sig / np.maximum(np.abs(res), 1e-12))
        slopes[i] = beta[1]
    return slopes


def _fit_bf_size_slope(
    x_bf: np.ndarray,
    res_t: np.ndarray,
    w_t: np.ndarray,
    use_chrom: bool,
) -> np.ndarray:
    """Fit the per-exposure brighter-fatter size slope ``bf_T``, holding ``(bf_g1, bf_g2)`` at zero.

    @sc [decision:star_selection_psf.psf_brighter_fatter]
    """
    if use_chrom:
        bf_t = float(huber_slopes_with_offset(x_bf, res_t[:, None], w_t[:, None])[0])
    else:
        bf_t = float(huber_slope(x_bf, res_t, w_t))
    return np.array([0.0, 0.0, bf_t], dtype=np.float64)


def build_geometry_arrays(fx, fy, u_fp, v_fp, ccd, xa, ya) -> dict:
    """Precompute numpy design arrays for focal-plane GP covariance construction."""
    return dict(
        poly=(R.focal_plane_poly(fx, fy) * R.JOINT_FP_RMS).astype(np.float64),
        modes=R.ortho_design(u_fp, v_fp).astype(np.float64),
        xy=np.column_stack([xa, ya]).astype(np.float64),
        ccd=np.asarray(ccd, dtype=np.int32),
    )


def pad_geometry(geom: dict, n_pad: int) -> dict:
    """Pad geometry arrays to bucket length ``n_pad`` with explicit ``valid`` indicator."""
    n = len(geom["ccd"])
    out = {}
    for k, arr in geom.items():
        buf = np.zeros((n_pad,) + arr.shape[1:], dtype=arr.dtype)
        buf[:n] = arr
        out[k] = jnp.asarray(buf)
    val = np.zeros(n_pad, dtype=np.float64)
    val[:n] = 1.0
    out["valid"] = jnp.asarray(val)
    return out


def stratified_subsample_indices(ccd: np.ndarray, max_n: int) -> np.ndarray:
    """Deterministic CCD-stratified subsample of at most ``max_n`` indices preserving spatial coverage."""
    n = len(ccd)
    if max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int64)
    order = np.argsort(ccd, kind="mergesort")
    pick = np.linspace(0, n - 1, max_n, dtype=np.int64)
    return np.sort(order[pick])


def _aniso_metric_scalars(log_theta: float, a1: float, a2: float):
    """Return scaled anisotropic metric tensor ``(m00, m11, m01) * exp(-2*log_theta)``
    plus raw ``(f_rho, g_rho)`` for analytic derivatives."""
    rho = math.sqrt(a1 * a1 + a2 * a2 + 1e-16)
    ch = math.cosh(rho)
    f_rho = math.sinh(rho) / rho if rho > 1e-6 else (1.0 + rho * rho / 6.0)
    g_rho = (rho * ch - math.sinh(rho)) / (rho ** 3) if rho > 1e-3 else (1.0 / 3.0 + rho * rho / 30.0)
    inv_t2 = math.exp(-2.0 * log_theta)
    m00 = (ch + f_rho * a1) * inv_t2
    m11 = (ch - f_rho * a1) * inv_t2
    m01 = (f_rho * a2) * inv_t2
    return m00, m11, m01, f_rho, g_rho, inv_t2


def _aniso_distance(
    xy_a: jnp.ndarray,
    xy_b: jnp.ndarray,
    log_theta: jnp.ndarray,
    a1: jnp.ndarray,
    a2: jnp.ndarray,
) -> jnp.ndarray:
    """Smooth wind-anisotropic dimensionless separation ``r_aniso(x_a - x_b)``."""
    dx = xy_a[:, 0:1] - xy_b[None, :, 0]
    dy = xy_a[:, 1:2] - xy_b[None, :, 1]
    rho = jnp.sqrt(a1 * a1 + a2 * a2 + 1e-16)
    ch = jnp.cosh(rho)
    sh_over_rho = jnp.where(rho > 1e-6, jnp.sinh(rho) / rho, 1.0 + rho * rho / 6.0)
    m00 = ch + sh_over_rho * a1
    m11 = ch - sh_over_rho * a1
    m01 = sh_over_rho * a2
    q = m00 * dx * dx + 2.0 * m01 * dx * dy + m11 * dy * dy
    return jnp.sqrt(jnp.maximum(q, 0.0) + 1e-14) * jnp.exp(-log_theta)


def _atm_kernel(s: jnp.ndarray, amp: jnp.ndarray, kernel: str) -> jnp.ndarray:
    a2 = amp * amp
    k = kernel.replace("aniso_", "")
    if k == "exp":
        return a2 * jnp.exp(-s)
    raise ValueError(f"Unknown kernel {kernel!r}")


def _gp_cov_padded(
    poly_a, modes_a, xy_a, ccd_a, valid_a,
    poly_b, modes_b, xy_b, ccd_b, valid_b,
    params, kernel: str = "exp",
) -> jnp.ndarray:
    """Prior covariance ``K(a, b)`` with dummy padded slots strictly zeroed out."""
    c, l, q, amp = jnp.exp(params[0]), jnp.exp(params[1]), jnp.exp(params[2]), jnp.exp(params[3])
    rms2 = jnp.array([c * c, l * l, l * l, q * q, q * q, q * q])
    same = (ccd_a[:, None] == ccd_b[None, :]).astype(jnp.float64)
    K = same * ((modes_a * rms2[None, :]) @ modes_b.T) + poly_a @ poly_b.T
    s = _aniso_distance(xy_a, xy_b, params[4], params[5], params[6])
    return (K + _atm_kernel(s, amp, kernel)) * (valid_a[:, None] * valid_b[None, :])


def _jacobi_cholesky(C: jnp.ndarray, jitter: float = 1e-11):
    """Symmetric Jacobi-scaled Cholesky: ``C = D (L_sc L_sc^T) D`` with unit diagonal."""
    n = C.shape[0]
    C_sym = 0.5 * (C + C.T)
    d = jnp.sqrt(jnp.maximum(jnp.diag(C_sym), 1e-18))
    C_sc = (C_sym / d[:, None]) / d[None, :]
    C_sc = 0.5 * (C_sc + C_sc.T)
    idx = jnp.arange(n)
    C_sc = C_sc.at[idx, idx].add(jitter)
    L_sc = jnp.linalg.cholesky(C_sc)
    return L_sc, d


def safe_batch_inv(F: np.ndarray, min_eig: float = 1e-4):
    """Safely invert a batch of symmetric ``(N, M, M)`` matrices, returning ``(F_inv, spd_mask)``."""
    M = F.shape[-1]
    finite = np.all(np.isfinite(F), axis=(1, 2))
    eye = np.eye(M, dtype=np.float64)[None, :, :]
    F_clean = np.where(finite[:, None, None], 0.5 * (F + np.swapaxes(F, -1, -2)), eye)
    w, V = np.linalg.eigh(F_clean)
    spd = finite & (w[:, 0] > min_eig)
    F_inv = np.einsum("nij,nj,nkj->nik", V, 1.0 / np.maximum(w, min_eig), V)
    return F_inv, spd


# =============================================================================
# Column-Blocked Vectorized CPU Helpers (Zero Numba Compile Overhead)
# =============================================================================

def _build_cov_lower_blocked(
    xy, ccd, modes, poly, rms2, amp2, m00, m11, m01, eps_s,
    r0_diag, r1_diag=None, *, include_poly: bool, dtype, jitter: float,
):
    """Assemble Jacobi-scaled Fortran-order lower triangle(s) in contiguous column blocks."""
    N = xy.shape[0]
    a_diag = amp2 * math.exp(-math.sqrt(eps_s))
    k_ii = np.sum((modes * modes) * rms2[None, :], axis=1) + a_diag
    if include_poly:
        k_ii = k_ii + np.sum(poly * poly, axis=1)

    d0 = np.sqrt(np.maximum(k_ii + r0_diag, 1e-18))
    inv_d0 = 1.0 / d0
    C0 = np.empty((N, N), dtype=dtype, order="F")
    if r1_diag is not None:
        d1 = np.sqrt(np.maximum(k_ii + r1_diag, 1e-18))
        inv_d1 = 1.0 / d1
        C1 = np.empty((N, N), dtype=dtype, order="F")
    else:
        d1 = inv_d1 = C1 = None

    block = 256
    two_m01 = 2.0 * m01
    col_ranges = [(j0, min(j0 + block, N)) for j0 in range(0, N, block)]

    def _fill_col_block(rng):
        j0, j1 = rng
        dx = xy[j0:N, 0:1] - xy[None, j0:j1, 0]
        dy = xy[j0:N, 1:2] - xy[None, j0:j1, 1]
        q = m00 * (dx * dx) + two_m01 * (dx * dy) + m11 * (dy * dy)
        blk = amp2 * np.exp(-np.sqrt(np.maximum(q, 0.0) + eps_s))
        if include_poly:
            blk += poly[j0:N] @ poly[j0:j1].T
        C0[j0:N, j0:j1] = (blk * inv_d0[j0:N, None] * inv_d0[None, j0:j1]).astype(dtype, copy=False)
        if C1 is not None:
            C1[j0:N, j0:j1] = (blk * inv_d1[j0:N, None] * inv_d1[None, j0:j1]).astype(dtype, copy=False)

    _runtime.map_threads(_fill_col_block, col_ranges)

    # Add exact per-CCD Legendre blocks directly to the lower triangle via small BLAS matmuls
    for c_id in np.unique(ccd):
        idx = np.flatnonzero(ccd == c_id)
        m_c = modes[idx]
        kc = (m_c * rms2[None, :]) @ m_c.T
        si, sj = np.tril_indices(len(idx))
        ri = idx[si]
        rj = idx[sj]
        id0_c = inv_d0[idx]
        C0[ri, rj] += (kc[si, sj] * id0_c[si] * id0_c[sj]).astype(dtype, copy=False)
        if C1 is not None:
            id1_c = inv_d1[idx]
            C1[ri, rj] += (kc[si, sj] * id1_c[si] * id1_c[sj]).astype(dtype, copy=False)

    diag = np.arange(N)
    diag_val = dtype(1.0 + jitter)
    C0[diag, diag] = diag_val
    if C1 is not None:
        C1[diag, diag] = diag_val
        return C0, C1, d0, d1
    return C0, d0


def _lower_col_sum_sq(L: np.ndarray, inv_d: np.ndarray) -> np.ndarray:
    """Compute ``diag((D L L^T D)^{-1})`` from lower-triangular ``L^{-1}`` in contiguous column blocks."""
    N = L.shape[0]
    q = np.empty(N, dtype=np.float64)
    block = 256
    for j0 in range(0, N, block):
        j1 = min(j0 + block, N)
        b = j1 - j0
        blk = np.array(L[j0:N, j0:j1], dtype=np.float64, copy=True)
        blk[:b, :] = np.tril(blk[:b, :])
        q[j0:j1] = np.einsum("ij,ij->j", blk, blk) * (inv_d[j0:j1] ** 2)
    return q


def _atm_matvec_3_np(
    xy_a, xy_b, alpha,
    amp2_g, m00_g, m11_g, m01_g, eps_g,
    amp2_t, m00_t, m11_t, m01_t, eps_t,
    *, symmetric: bool = False,
):
    """Multi-threaded chunked matrix-free atmospheric kernel matvec."""
    Na = xy_a.shape[0]
    Nb = xy_b.shape[0]
    two_m01_g = 2.0 * m01_g
    two_m01_t = 2.0 * m01_t
    block = 256
    if symmetric:
        row_blocks = [(i0, min(i0 + block, Na)) for i0 in range(0, Na, block)]
        n_workers = min(_runtime.claimed(), len(row_blocks))
        # Interleave row blocks so every worker gets balanced triangle area
        worker_rows = [row_blocks[w::n_workers] for w in range(n_workers)]

        def _sym_worker(sub_rows):
            loc = np.zeros((Na, 3), dtype=np.float64)
            for i0, i1 in sub_rows:
                xi = xy_a[i0:i1, 0:1]
                yi = xy_a[i0:i1, 1:2]
                ai = alpha[i0:i1]
                for j0 in range(0, i0 + 1, block):
                    j1 = min(j0 + block, Nb)
                    dx = xi - xy_b[None, j0:j1, 0]
                    dy = yi - xy_b[None, j0:j1, 1]
                    dx2 = dx * dx
                    dy2 = dy * dy
                    dxy = dx * dy
                    Kg = amp2_g * np.exp(-np.sqrt(np.maximum(m00_g * dx2 + two_m01_g * dxy + m11_g * dy2, 0.0) + eps_g))
                    Kt = amp2_t * np.exp(-np.sqrt(np.maximum(m00_t * dx2 + two_m01_t * dxy + m11_t * dy2, 0.0) + eps_t))
                    aj = alpha[j0:j1]
                    loc[i0:i1, :2] += Kg @ aj[:, :2]
                    loc[i0:i1, 2] += Kt @ aj[:, 2]
                    if j0 < i0:
                        loc[j0:j1, :2] += Kg.T @ ai[:, :2]
                        loc[j0:j1, 2] += Kt.T @ ai[:, 2]
            return loc

        return sum(_runtime.map_threads(_sym_worker, worker_rows))

    out = np.empty((Na, 3), dtype=np.float64)
    ranges = [(i0, min(i0 + block, Na)) for i0 in range(0, Na, block)]

    def _nonsym_block(rng):
        i0, i1 = rng
        dx = xy_a[i0:i1, 0:1] - xy_b[None, :, 0]
        dy = xy_a[i0:i1, 1:2] - xy_b[None, :, 1]
        dx2 = dx * dx
        dy2 = dy * dy
        dxy = dx * dy
        Kg = amp2_g * np.exp(-np.sqrt(np.maximum(m00_g * dx2 + two_m01_g * dxy + m11_g * dy2, 0.0) + eps_g))
        Kt = amp2_t * np.exp(-np.sqrt(np.maximum(m00_t * dx2 + two_m01_t * dxy + m11_t * dy2, 0.0) + eps_t))
        out[i0:i1, :2] = Kg @ alpha[:, :2]
        out[i0:i1, 2] = Kt @ alpha[:, 2]

    _runtime.map_threads(_nonsym_block, ranges)
    return out


def _structured_K_matvec_cpu(geom_a, geom_b, alpha, p_shape, p_size):
    """Exact matrix-free ``[K_g(a,b) @ alpha[:, :2], K_t(a,b) @ alpha[:, 2]]`` (zero K materialization)."""
    poly_a, poly_b = geom_a["poly"], geom_b["poly"]
    modes_a, modes_b = geom_a["modes"], geom_b["modes"]
    ccd_a, ccd_b = geom_a["ccd"], geom_b["ccd"]

    # 1. Focal-plane polynomial part: O((Na + Nb) * P)
    out = poly_a @ (poly_b.T @ alpha)

    # 2. Per-CCD Legendre block part: O((Na + Nb) * 6)
    n_ccds = int(max(np.max(ccd_a, initial=0), np.max(ccd_b, initial=0))) + 1
    w_ccd = np.zeros((n_ccds, 6, 3), dtype=np.float64)
    for m in range(6):
        np.add.at(w_ccd[:, m, :], ccd_b, modes_b[:, m : m + 1] * alpha)
    cg, lg, qg = np.exp(p_shape[:3])
    ct, lt, qt = np.exp(p_size[:3])
    rms2_g = np.array([cg * cg, lg * lg, lg * lg, qg * qg, qg * qg, qg * qg])
    rms2_t = np.array([ct * ct, lt * lt, lt * lt, qt * qt, qt * qt, qt * qt])
    out[:, :2] += np.einsum("nm,nmc->nc", modes_a * rms2_g[None, :], w_ccd[ccd_a, :, :2])
    out[:, 2] += np.einsum("nm,nm->n", modes_a * rms2_t[None, :], w_ccd[ccd_a, :, 2])

    # 3. Wind-anisotropic exponential atmospheric kernel (chunked vectorized NumPy)
    m00_g, m11_g, m01_g, _, _, inv_t2_g = _aniso_metric_scalars(float(p_shape[4]), float(p_shape[5]), float(p_shape[6]))
    m00_t, m11_t, m01_t, _, _, inv_t2_t = _aniso_metric_scalars(float(p_size[4]), float(p_size[5]), float(p_size[6]))
    out += _atm_matvec_3_np(
        geom_a["xy"], geom_b["xy"], alpha,
        float(math.exp(2.0 * float(p_shape[3]))), m00_g, m11_g, m01_g, 1e-14 * inv_t2_g,
        float(math.exp(2.0 * float(p_size[3]))), m00_t, m11_t, m01_t, 1e-14 * inv_t2_t,
        symmetric=(geom_a is geom_b),
    )
    return out


def _build_k_sub_cpu(geom_sub, geom_tr, params):
    """Build small ``(n_cov, N_tr)`` cross-covariance matrix on CPU."""
    c, l, q, amp = np.exp(params[:4])
    rms2 = np.array([c * c, l * l, l * l, q * q, q * q, q * q], dtype=np.float64)
    K = geom_sub["poly"] @ geom_tr["poly"].T
    same = (geom_sub["ccd"][:, None] == geom_tr["ccd"][None, :])
    if np.any(same):
        K += same * ((geom_sub["modes"] * rms2[None, :]) @ geom_tr["modes"].T)
    m00, m11, m01, _, _, inv_t2 = _aniso_metric_scalars(float(params[4]), float(params[5]), float(params[6]))
    dx = geom_sub["xy"][:, 0:1] - geom_tr["xy"][None, :, 0]
    dy = geom_sub["xy"][:, 1:2] - geom_tr["xy"][None, :, 1]
    q_d = m00 * dx * dx + 2.0 * m01 * dx * dy + m11 * dy * dy
    K += (amp * amp) * np.exp(-np.sqrt(np.maximum(q_d, 0.0) + 1e-14 * inv_t2))
    return K


# =============================================================================
# Empirical-Bayes Hyperparameter Optimizer (Fast Analytic Gradient on CPU & GPU)
# =============================================================================

@_runtime.gpu_jit(static_argnums=(8,))
def _eb_nll_grad_fixed_k_gpu(
    vec: jnp.ndarray,
    p0: jnp.ndarray,
    prior_w: jnp.ndarray,
    K_fixed: jnp.ndarray,
    xy: jnp.ndarray,
    valid: jnp.ndarray,
    y_pad2: jnp.ndarray,       # always (N_pad, 2) so shape & size share one compile
    fvar_tr: jnp.ndarray,
    kernel: str,
    n_cols: jnp.ndarray,       # scalar 2.0 (shape) or 1.0 (size)
):
    """Analytic-gradient EB NLL on GPU (avoids reverse-AD through Cholesky and shares 1 compile)."""
    N = xy.shape[0]
    vv = valid[:, None] * valid[None, :]
    v3_c = jnp.clip(vec[3], -12.0, 0.0)
    v4_c = jnp.clip(vec[4], jnp.log(1.0), jnp.log(120.0))
    v5_c = jnp.clip(vec[5], -1.2, 1.2)
    v6_c = jnp.clip(vec[6], -1.2, 1.2)
    v7_c = jnp.clip(vec[7], jnp.log(0.25), jnp.log(6.0))
    v8_c = jnp.clip(vec[8], jnp.log(1e-4), jnp.log(0.15))

    amp = jnp.exp(v3_c)
    c_n = jnp.exp(v7_c)
    fl = jnp.exp(v8_c)
    fl2 = fl * fl
    raw_d = c_n * fvar_tr + fl2
    diag_add = jnp.where(valid > 0.5, jnp.maximum(raw_d, 1e-12), 1.0)

    dx = xy[:, 0:1] - xy[None, :, 0]
    dy = xy[:, 1:2] - xy[None, :, 1]
    rho = jnp.sqrt(v5_c * v5_c + v6_c * v6_c + 1e-16)
    ch = jnp.cosh(rho)
    f_rho = jnp.where(rho > 1e-6, jnp.sinh(rho) / rho, 1.0 + rho * rho / 6.0)
    g_rho = jnp.where(rho > 1e-3, (rho * ch - jnp.sinh(rho)) / (rho ** 3), 1.0 / 3.0 + rho * rho / 30.0)
    m00 = ch + f_rho * v5_c
    m11 = ch - f_rho * v5_c
    m01 = f_rho * v6_c
    q = m00 * dx * dx + 2.0 * m01 * dx * dy + m11 * dy * dy
    inv_t = jnp.exp(-v4_c)
    s = jnp.sqrt(jnp.maximum(q, 0.0) + 1e-14) * inv_t
    A = _atm_kernel(s, amp, kernel) * vv

    idx = jnp.arange(N)
    C = (K_fixed + A).at[idx, idx].add(diag_add)
    L_sc, d = _jacobi_cholesky(C)
    y_m = y_pad2 * valid[:, None]
    alpha = jax.scipy.linalg.cho_solve((L_sc, True), y_m / d[:, None]) / d[:, None]
    quad = 0.5 * jnp.sum(y_m * alpha)
    logdet = n_cols * (jnp.sum(jnp.log(jnp.diag(L_sc))) + jnp.sum(jnp.log(d)))
    loss = quad + logdet + 0.5 * jnp.sum(prior_w * (vec - p0) ** 2)

    # Exact analytic gradient via W = n_cols * C^{-1} - alpha @ alpha.T
    inv_d = 1.0 / d
    C_inv_sc = jax.scipy.linalg.cho_solve((L_sc, True), jnp.eye(N, dtype=jnp.float64))
    W = n_cols * (C_inv_sc * inv_d[:, None] * inv_d[None, :]) - alpha @ alpha.T

    wA = W * A
    g3 = jnp.sum(wA)
    g4 = 0.5 * jnp.sum(wA * s)
    fac = jnp.where(q > 0.0, -0.25 * wA * (inv_t * inv_t) / jnp.maximum(s, 1e-30), 0.0)
    S_xx = jnp.sum(fac * (dx * dx))
    S_yy = jnp.sum(fac * (dy * dy))
    S_xy = jnp.sum(fac * (2.0 * dx * dy))
    dm00_da1 = f_rho * v5_c + f_rho + g_rho * v5_c * v5_c
    dm11_da1 = f_rho * v5_c - f_rho - g_rho * v5_c * v5_c
    dm01_da1 = g_rho * v5_c * v6_c
    dm00_da2 = f_rho * v6_c + g_rho * v5_c * v6_c
    dm11_da2 = f_rho * v6_c - g_rho * v5_c * v6_c
    dm01_da2 = f_rho + g_rho * v6_c * v6_c
    g5 = S_xx * dm00_da1 + S_xy * dm01_da1 + S_yy * dm11_da1
    g6 = S_xx * dm00_da2 + S_xy * dm01_da2 + S_yy * dm11_da2

    act_d = (valid > 0.5) & (raw_d > 1e-12)
    w_diag = jnp.where(act_d, jnp.diag(W), 0.0)
    g7 = 0.5 * jnp.sum(w_diag * c_n * fvar_tr)
    g8 = jnp.sum(w_diag * fl2)

    g_data = jnp.array([
        0.0, 0.0, 0.0,
        jnp.where((vec[3] >= -12.0) & (vec[3] <= 0.0), g3, 0.0),
        jnp.where((vec[4] >= jnp.log(1.0)) & (vec[4] <= jnp.log(120.0)), g4, 0.0),
        jnp.where((vec[5] >= -1.2) & (vec[5] <= 1.2), g5, 0.0),
        jnp.where((vec[6] >= -1.2) & (vec[6] <= 1.2), g6, 0.0),
        jnp.where((vec[7] >= jnp.log(0.25)) & (vec[7] <= jnp.log(6.0)), g7, 0.0),
        jnp.where((vec[8] >= jnp.log(1e-4)) & (vec[8] <= jnp.log(0.15)), g8, 0.0),
    ], dtype=jnp.float64)
    return loss, g_data + prior_w * (vec - p0)


@_runtime.gpu_jit
def _build_k_fixed_padded(poly, modes, ccd, valid, init_params):
    c, l, q = jnp.exp(init_params[0]), jnp.exp(init_params[1]), jnp.exp(init_params[2])
    rms2 = jnp.array([c * c, l * l, l * l, q * q, q * q, q * q])
    same = (ccd[:, None] == ccd[None, :]).astype(jnp.float64)
    K = same * ((modes * rms2[None, :]) @ modes.T) + poly @ poly.T
    return K * (valid[:, None] * valid[None, :])


def _build_k_fixed_cpu(poly, modes, ccd, init_params):
    c, l, q = np.exp(init_params[:3])
    rms2 = np.array([c * c, l * l, l * l, q * q, q * q, q * q], dtype=np.float64)
    K = np.ascontiguousarray(poly @ poly.T, dtype=np.float64)
    for c_id in np.unique(ccd):
        idx = np.flatnonzero(ccd == c_id)
        m_c = modes[idx]
        K[np.ix_(idx, idx)] += (m_c * rms2[None, :]) @ m_c.T
    return K


def fit_eb_gp(
    geom_tr: dict,
    y_tr: np.ndarray,
    fvar_tr: np.ndarray,
    init_params: np.ndarray,
    *,
    init_c_noise: float = 1.0,
    init_floor: float = 0.0022,
    kernel: str = "aniso_exp",
    prior_sigma: float = 0.9,
    maxiter: int = 25,
    eb_max_stars: int = 1024,
) -> tuple[np.ndarray, float, float]:
    """Empirical-Bayes MAP optimizer using analytic gradients (in-place LAPACK on CPU,
    single-compile padded JAX on GPU)."""
    k_base = kernel.replace("aniso_", "")
    if k_base != "exp":
        raise ValueError(f"Unknown kernel {kernel!r}")
    aniso = kernel.startswith("aniso_")
    full0 = np.concatenate([
        init_params, [np.log(max(init_c_noise, 1e-3)), np.log(max(init_floor, 1e-5))]
    ]).astype(np.float64)
    free_idx_np = np.array([3, 4, 5, 6, 7, 8] if aniso else [3, 4, 7, 8], dtype=np.int64)

    g_np = {k: np.asarray(v) for k, v in geom_tr.items() if k != "valid"}
    y_np = np.asarray(y_tr, dtype=np.float64)
    fv_np = np.asarray(fvar_tr, dtype=np.float64)
    if "valid" in geom_tr:
        n_real = int(np.sum(np.asarray(geom_tr["valid"]) > 0.5))
        g_np = {k: v[:n_real] for k, v in g_np.items()}
        y_np, fv_np = y_np[:n_real], fv_np[:n_real]

    sub = stratified_subsample_indices(g_np["ccd"], eb_max_stars)
    n_sub = len(sub)
    prior_w_np = np.array([2.5, 2.5, 4.0, 0.5, 0.6, 1.5, 1.5, 0.5, 0.5], dtype=np.float64) / (prior_sigma**2)

    if on_cpu():
        poly_s = np.ascontiguousarray(g_np["poly"][sub], dtype=np.float64)
        modes_s = np.ascontiguousarray(g_np["modes"][sub], dtype=np.float64)
        xy_s = np.ascontiguousarray(g_np["xy"][sub], dtype=np.float64)
        ccd_s = np.ascontiguousarray(g_np["ccd"][sub], dtype=np.int32)
        y_s = np.ascontiguousarray(y_np[sub], dtype=np.float64)
        fv_s = np.ascontiguousarray(fv_np[sub], dtype=np.float64)
        n_cols = float(y_s.shape[1])
        K_fixed = _build_k_fixed_cpu(poly_s, modes_s, ccd_s, full0)

        dx = xy_s[:, 0:1] - xy_s[None, :, 0]
        dy = xy_s[:, 1:2] - xy_s[None, :, 1]
        dx2 = np.ascontiguousarray(dx * dx)
        dy2 = np.ascontiguousarray(dy * dy)
        dxy2 = np.ascontiguousarray(2.0 * dx * dy)
        del dx, dy
        diag_idx = np.arange(n_sub)
        iu = np.triu_indices(n_sub, k=1)

        lo_t, hi_t = math.log(1.0), math.log(120.0)
        lo_cn, hi_cn = math.log(0.25), math.log(6.0)
        lo_fl, hi_fl = math.log(1e-4), math.log(0.15)

        def _scipy_fn(v_free):
            vec = full0.copy()
            vec[free_idx_np] = v_free
            v3 = min(max(float(vec[3]), -12.0), 0.0)
            v4 = min(max(float(vec[4]), lo_t), hi_t)
            v5 = min(max(float(vec[5]), -1.2), 1.2)
            v6 = min(max(float(vec[6]), -1.2), 1.2)
            v7 = min(max(float(vec[7]), lo_cn), hi_cn)
            v8 = min(max(float(vec[8]), lo_fl), hi_fl)

            amp2 = math.exp(2.0 * v3)
            c_n = math.exp(v7)
            fl2 = math.exp(2.0 * v8)
            raw_d = c_n * fv_s + fl2
            diag_add = np.maximum(raw_d, 1e-12)
            m00, m11, m01, f_rho, g_rho, inv_t2 = _aniso_metric_scalars(v4, v5, v6)
            q = m00 * dx2 + m01 * dxy2 + m11 * dy2
            s = np.sqrt(np.maximum(q, 0.0) + 1e-14 * inv_t2)
            A = amp2 * np.exp(-s)

            C = K_fixed + A
            C[diag_idx, diag_idx] += diag_add
            d = np.sqrt(np.maximum(np.diag(C), 1e-18))
            inv_d = 1.0 / d
            C_sc = np.asfortranarray((C * inv_d[:, None]) * inv_d[None, :])
            C_sc[diag_idx, diag_idx] = 1.0 + 1e-11
            L_sc, info = lapack.dpotrf(C_sc, lower=1, overwrite_a=1)
            if info != 0:
                return 1e12, np.zeros_like(v_free)
            a_sc, info2 = lapack.dpotrs(L_sc, np.asfortranarray(y_s * inv_d[:, None]), lower=1, overwrite_b=1)
            if info2 != 0:
                return 1e12, np.zeros_like(v_free)
            alpha = a_sc * inv_d[:, None]
            quad = 0.5 * float(np.sum(y_s * alpha))
            logdet = n_cols * float(np.sum(np.log(np.diag(L_sc))) + np.sum(np.log(d)))
            loss = quad + logdet + 0.5 * float(np.sum(prior_w_np * (vec - full0) ** 2))
            C_inv_sc, info3 = lapack.dpotri(L_sc, lower=1, overwrite_c=1)
            if info3 != 0 or not np.isfinite(loss):
                return 1e12, np.zeros_like(v_free)
            C_inv_sc[iu] = C_inv_sc.T[iu]
            W = n_cols * ((C_inv_sc * inv_d[:, None]) * inv_d[None, :]) - alpha @ alpha.T
            wA = W * A
            g_amp = float(np.sum(wA))
            g_theta = 0.5 * float(np.sum(wA * s))
            fac = np.where(q > 0.0, -0.25 * wA * inv_t2 / np.maximum(s, 1e-30), 0.0)
            S_xx = float(np.sum(fac * dx2))
            S_yy = float(np.sum(fac * dy2))
            S_xy = float(np.sum(fac * dxy2))
            w_diag = np.where(raw_d > 1e-12, np.diag(W), 0.0)
            g_cn = 0.5 * float(np.sum(w_diag * c_n * fv_s))
            g_fl = float(np.sum(w_diag * fl2))

            dm00_da1 = f_rho * v5 + f_rho + g_rho * v5 * v5
            dm11_da1 = f_rho * v5 - f_rho - g_rho * v5 * v5
            dm01_da1 = g_rho * v5 * v6
            dm00_da2 = f_rho * v6 + g_rho * v5 * v6
            dm11_da2 = f_rho * v6 - g_rho * v5 * v6
            dm01_da2 = f_rho + g_rho * v6 * v6
            g_a1 = S_xx * dm00_da1 + S_xy * dm01_da1 + S_yy * dm11_da1
            g_a2 = S_xx * dm00_da2 + S_xy * dm01_da2 + S_yy * dm11_da2

            g_full = prior_w_np * (vec - full0)
            if -12.0 <= vec[3] <= 0.0:
                g_full[3] += g_amp
            if lo_t <= vec[4] <= hi_t:
                g_full[4] += g_theta
            if -1.2 <= vec[5] <= 1.2:
                g_full[5] += g_a1
            if -1.2 <= vec[6] <= 1.2:
                g_full[6] += g_a2
            if lo_cn <= vec[7] <= hi_cn:
                g_full[7] += g_cn
            if lo_fl <= vec[8] <= hi_fl:
                g_full[8] += g_fl
            gf = g_full[free_idx_np]
            return (loss, gf) if (np.isfinite(loss) and np.all(np.isfinite(gf))) else (1e12, np.zeros_like(v_free))
    else:
        n_pad = int(eb_max_stars) if (eb_max_stars > 0 and n_sub <= eb_max_stars) else next_bucket(n_sub, STAR_BUCKETS)
        gp_pad = {}
        for k, arr in g_np.items():
            buf = np.zeros((n_pad,) + arr.shape[1:], dtype=arr.dtype)
            buf[:n_sub] = arr[sub]
            gp_pad[k] = jnp.asarray(buf)
        val = np.zeros(n_pad, dtype=np.float64)
        val[:n_sub] = 1.0
        gp_pad["valid"] = jnp.asarray(val)

        # Always pad y to 2 columns so shape (2 cols) and size (1 col) share 1 XLA compile.
        n_cols_real = y_np.shape[1]
        y_pad2 = np.zeros((n_pad, max(2, n_cols_real)), dtype=np.float64)
        y_pad2[:n_sub, :n_cols_real] = y_np[sub]
        fv_pad = np.ones(n_pad, dtype=np.float64)
        fv_pad[:n_sub] = fv_np[sub]

        p0_j = jnp.asarray(full0, dtype=jnp.float64)
        prior_w_j = jnp.asarray(prior_w_np, dtype=jnp.float64)
        K_fixed = _build_k_fixed_padded(
            gp_pad["poly"], gp_pad["modes"], gp_pad["ccd"], gp_pad["valid"], p0_j
        )
        xy_j, val_j = gp_pad["xy"], gp_pad["valid"]
        y_pad2_j = jnp.asarray(y_pad2)
        fv_pad_j = jnp.asarray(fv_pad)
        n_cols_j = jnp.array(float(n_cols_real), dtype=jnp.float64)

        def _scipy_fn(v_free):
            vec = full0.copy()
            vec[free_idx_np] = v_free
            v_out, g_full = _eb_nll_grad_fixed_k_gpu(
                jnp.asarray(vec, dtype=jnp.float64), p0_j, prior_w_j,
                K_fixed, xy_j, val_j, y_pad2_j, fv_pad_j, k_base, n_cols_j,
            )
            vf, gf = float(v_out), np.asarray(g_full, dtype=np.float64)[free_idx_np]
            return (vf, gf) if (np.isfinite(vf) and np.all(np.isfinite(gf))) else (1e12, np.zeros_like(v_free))

    res = minimize(
        _scipy_fn, full0[free_idx_np], method="L-BFGS-B", jac=True,
        options=dict(maxiter=maxiter, ftol=1e-5),
    )
    out = full0.copy()
    out[free_idx_np] = res.x
    out[:4] = np.clip(out[:4], -12.0, 0.0)
    out[4] = np.clip(out[4], np.log(1.0), np.log(120.0))
    out[5:7] = np.clip(out[5:7], -1.2, 1.2)
    c_noise = float(np.exp(np.clip(out[7], np.log(0.25), np.log(6.0))))
    floor = float(np.exp(np.clip(out[8], np.log(1e-4), np.log(0.15))))
    return out[:7], c_noise, floor


# =============================================================================
# Fast Coupled 3x3 Fisher GP Solver (Exact CPU LAPACK + Woodbury & Low-VRAM GPU)
# =============================================================================

class _CPUFactorizedGP:
    """Factorized Pass-0 block-diagonal GP supporting exact rank-k Woodbury IRLS updates."""

    def __init__(self, geom_tr, p_shape, p_size, R_blocks_0, *, use_mixed: bool):
        self.geom_tr = {k: np.ascontiguousarray(v) for k, v in geom_tr.items()}
        self.N = len(self.geom_tr["ccd"])
        self.p_shape = np.asarray(p_shape, dtype=np.float64)
        self.p_size = np.asarray(p_size, dtype=np.float64)
        self.R_diag_0 = np.ascontiguousarray(np.diagonal(R_blocks_0, axis1=1, axis2=2), dtype=np.float64)
        self.use_mixed = bool(use_mixed)

        xy = self.geom_tr["xy"]
        ccd = self.geom_tr["ccd"].astype(np.int32)
        modes = self.geom_tr["modes"].astype(np.float64)
        poly = self.geom_tr["poly"].astype(np.float64)
        P = poly.shape[1]

        cg, lg, qg = np.exp(self.p_shape[:3])
        rms2_g = np.array([cg * cg, lg * lg, lg * lg, qg * qg, qg * qg, qg * qg], dtype=np.float64)
        amp2_g = math.exp(2.0 * float(self.p_shape[3]))
        m00_g, m11_g, m01_g, _, _, inv_t2_g = _aniso_metric_scalars(
            float(self.p_shape[4]), float(self.p_shape[5]), float(self.p_shape[6])
        )
        ct, lt, qt = np.exp(self.p_size[:3])
        rms2_t = np.array([ct * ct, lt * lt, lt * lt, qt * qt, qt * qt, qt * qt], dtype=np.float64)
        amp2_t = math.exp(2.0 * float(self.p_size[3]))
        m00_t, m11_t, m01_t, _, _, inv_t2_t = _aniso_metric_scalars(
            float(self.p_size[4]), float(self.p_size[5]), float(self.p_size[6])
        )
        eps_g = 1e-14 * inv_t2_g
        eps_t = 1e-14 * inv_t2_t

        self.L = [None, None, None]
        self.d = [None, None, None]
        self.V_P = [None, None, None]
        self.q0 = [None, None, None]

        if self.use_mixed:
            ok = self._factor_mixed_f32(
                xy, ccd, modes, poly, P,
                rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
                rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
            )
            if not ok:
                self.use_mixed = False
        if not self.use_mixed:
            self._factor_exact_f64(
                xy, ccd, modes, poly,
                rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
                rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
            )

    def _factor_exact_f64(
        self, xy, ccd, modes, poly,
        rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
        rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
    ):
        N = self.N
        C0, C1, d0, d1 = _build_cov_lower_blocked(
            xy, ccd, modes, poly, rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
            self.R_diag_0[:, 0], self.R_diag_0[:, 1],
            include_poly=True, dtype=np.float64, jitter=1e-11,
        )
        L0, _ = lapack.dpotrf(C0, lower=1, overwrite_a=1)
        L1, _ = lapack.dpotrf(C1, lower=1, overwrite_a=1)

        C2, d2 = _build_cov_lower_blocked(
            xy, ccd, modes, poly, rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
            self.R_diag_0[:, 2],
            include_poly=True, dtype=np.float64, jitter=1e-11,
        )
        L2, _ = lapack.dpotrf(C2, lower=1, overwrite_a=1)

        self.L = [L0, L1, L2]
        self.d = [d0, d1, d2]

        W = np.empty((N, N), dtype=np.float64, order="F")
        for m in range(3):
            np.copyto(W, self.L[m])
            W_inv, _ = lapack.dtrtri(W, lower=1, overwrite_c=1)
            self.q0[m] = _lower_col_sum_sq(W_inv, 1.0 / self.d[m])
        del W

    def _factor_mixed_f32(
        self, xy, ccd, modes, poly, P,
        rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
        rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
    ) -> bool:
        N = self.N
        C0, C1, d0, d1 = _build_cov_lower_blocked(
            xy, ccd, modes, poly, rms2_g, amp2_g, m00_g, m11_g, m01_g, eps_g,
            self.R_diag_0[:, 0], self.R_diag_0[:, 1],
            include_poly=False, dtype=np.float32, jitter=1e-6,
        )
        L0, info0 = lapack.spotrf(C0, lower=1, overwrite_a=1)
        if info0 != 0:
            return False
        L1, info1 = lapack.spotrf(C1, lower=1, overwrite_a=1)
        if info1 != 0:
            return False
        C2, d2 = _build_cov_lower_blocked(
            xy, ccd, modes, poly, rms2_t, amp2_t, m00_t, m11_t, m01_t, eps_t,
            self.R_diag_0[:, 2],
            include_poly=False, dtype=np.float32, jitter=1e-6,
        )
        L2, info2 = lapack.spotrf(C2, lower=1, overwrite_a=1)
        if info2 != 0:
            return False

        self.L = [L0, L1, L2]
        self.d = [d0, d1, d2]
        eye_P = np.eye(P, dtype=np.float64)
        W32 = np.empty((N, N), dtype=np.float32, order="F")
        for m in range(3):
            dm = self.d[m]
            inv_dm = 1.0 / dm
            P_sc = np.asfortranarray((poly * inv_dm[:, None]).astype(np.float32))
            Z32, _ = lapack.strtrs(self.L[m], P_sc, lower=1, overwrite_b=0)
            Z64 = Z32.astype(np.float64)
            W_P = eye_P + Z64.T @ Z64
            L_WP, info_w = lapack.dpotrf(W_P, lower=1, overwrite_a=1)
            if info_w != 0:
                return False
            U32, _ = lapack.strtrs(self.L[m], Z32, lower=1, trans=1, overwrite_b=0)
            U64 = U32.astype(np.float64) * inv_dm[:, None]
            V_Pm = lapack.dtrtrs(L_WP, np.asfortranarray(U64.T), lower=1, overwrite_b=0)[0].T
            self.V_P[m] = np.ascontiguousarray(V_Pm)

            np.copyto(W32, self.L[m])
            W_inv, info_t = lapack.strtri(W32, lower=1, overwrite_c=1)
            if info_t != 0:
                return False
            self.q0[m] = np.maximum(
                _lower_col_sum_sq(W_inv, inv_dm) - np.sum(self.V_P[m] ** 2, axis=1),
                1e-12,
            )
        del W32
        return True

    def apply_c0_inv_1(self, m: int, v: np.ndarray) -> np.ndarray:
        """Apply ``(C_m^{(0)})^{-1}`` to a 1D ``(N,)`` or 2D ``(N, K)`` array."""
        dm = self.d[m]
        is_1d = v.ndim == 1
        rhs = v[:, None] if is_1d else v
        if self.use_mixed:
            rhs_sc = np.asfortranarray((rhs / dm[:, None]).astype(np.float32))
            y_sc, _ = lapack.spotrs(self.L[m], rhs_sc, lower=1, overwrite_b=1)
            y = y_sc.astype(np.float64) / dm[:, None]
            VP = self.V_P[m]
            y -= VP @ (VP.T @ rhs)
        else:
            rhs_sc = np.asfortranarray(rhs / dm[:, None], dtype=np.float64)
            y_sc, _ = lapack.dpotrs(self.L[m], rhs_sc, lower=1, overwrite_b=1)
            y = y_sc / dm[:, None]
        return y[:, 0] if is_1d else y

    def build_woodbury_update(self, R_blocks_it: np.ndarray):
        """Exact rank-k Woodbury update for outlier stars whose diagonal R increased."""
        R_diag_it = np.diagonal(R_blocks_it, axis1=1, axis2=2)
        delta_all = R_diag_it - self.R_diag_0
        changed = np.flatnonzero(np.any(delta_all > 1e-12 * np.maximum(self.R_diag_0, 1e-12), axis=1))
        if len(changed) == 0:
            return [None, None, None], [q.copy() for q in self.q0]
        if len(changed) > min(768, self.N // 4) or np.any(delta_all[changed] < -1e-12):
            return None, None

        V_S = [None, None, None]
        q_it = [None, None, None]
        for m in range(3):
            dm = delta_all[changed, m]
            pos = dm > 1e-15 * np.maximum(self.R_diag_0[changed, m], 1e-12)
            idx_m = changed[pos]
            k = len(idx_m)
            if k == 0:
                V_S[m] = None
                q_it[m] = self.q0[m].copy()
                continue
            E_S = np.zeros((self.N, k), dtype=np.float64)
            E_S[idx_m, np.arange(k)] = 1.0
            U_m = self.apply_c0_inv_1(m, E_S)
            W_S = U_m[idx_m, :].copy()
            W_S = 0.5 * (W_S + W_S.T)
            W_S[np.arange(k), np.arange(k)] += 1.0 / dm[pos]
            L_WS, info = lapack.dpotrf(np.asfortranarray(W_S), lower=1, overwrite_a=1)
            if info != 0:
                return None, None
            V_Sm = lapack.dtrtrs(L_WS, np.asfortranarray(U_m.T), lower=1, overwrite_b=0)[0].T
            V_S[m] = np.ascontiguousarray(V_Sm)
            q_it[m] = np.maximum(self.q0[m] - np.sum(V_S[m] ** 2, axis=1), 1e-12)
        return V_S, q_it

    def solve_pass(
        self,
        theta_hat: np.ndarray,
        R_blocks: np.ndarray,
        V_S,
        q_it,
        *,
        geom_te=None,
        cov_idx=None,
        compute_cov: bool = False,
        compute_loo: bool = False,
    ):
        """Solve coupled 3x3 system via exact ``q_k = C_0 p_k`` PCG (+ FP64 refinement if mixed)."""
        N = self.N
        R_off = R_blocks.copy()
        R_off[:, 0, 0] = 0.0
        R_off[:, 1, 1] = 0.0
        R_off[:, 2, 2] = 0.0

        def _apply_c_inv(v3):
            out = np.empty_like(v3)
            for m in range(3):
                y = self.apply_c0_inv_1(m, v3[:, m])
                if V_S[m] is not None:
                    VS = V_S[m]
                    y -= VS @ (VS.T @ v3[:, m])
                out[:, m] = y
            return out

        def _coupled_pcg(rhs, max_steps=16, tol=1e-12):
            rhs_norm2 = float(np.sum(rhs * rhs))
            if rhs_norm2 <= 1e-30:
                return np.zeros_like(rhs)
            tol2 = (tol * tol) * rhs_norm2
            x = _apply_c_inv(rhs)
            r = -np.einsum("nij,nj->ni", R_off, x)
            if float(np.sum(r * r)) <= tol2:
                return x
            z = _apply_c_inv(r)
            p = z.copy()
            q_vec = r.copy()  # exact C_0 p_0 = r_0
            rz = float(np.sum(r * z))
            for _ in range(max_steps):
                Ap = q_vec + np.einsum("nij,nj->ni", R_off, p)
                pAp = float(np.sum(p * Ap))
                if pAp <= 1e-30:
                    break
                a = rz / pAp
                x += a * p
                r -= a * Ap
                if float(np.sum(r * r)) <= tol2:
                    break
                z = _apply_c_inv(r)
                rz_n = float(np.sum(r * z))
                b = rz_n / rz if rz > 1e-30 else 0.0
                p = z + b * p
                q_vec = r + b * q_vec
                rz = rz_n
            return x

        alpha = _coupled_pcg(theta_hat, max_steps=16, tol=1e-12)

        # Under mixed-precision local Cholesky, exact FP64 residual refinement restores
        # full 1e-11 FP64 accuracy on alpha (each step is a single symmetric matrix-free matvec).
        if self.use_mixed:
            th_norm = math.sqrt(max(float(np.sum(theta_hat * theta_hat)), 1e-30))
            for _ in range(2):
                Ax = _structured_K_matvec_cpu(
                    self.geom_tr, self.geom_tr, alpha, self.p_shape, self.p_size
                ) + np.einsum("nij,nj->ni", R_blocks, alpha)
                res = theta_hat - Ax
                if math.sqrt(float(np.sum(res * res))) <= 1e-10 * th_norm:
                    break
                alpha += _coupled_pcg(res, max_steps=10, tol=1e-10)

        if compute_cov and geom_te is not None:
            pred_mean = _structured_K_matvec_cpu(geom_te, self.geom_tr, alpha, self.p_shape, self.p_size)
            n_cov = len(cov_idx)
            if n_cov > 0:
                geom_sub = {k: np.ascontiguousarray(v[cov_idx]) for k, v in geom_te.items()}
                Kg_sub = _build_k_sub_cpu(geom_sub, self.geom_tr, self.p_shape)
                Kt_sub = _build_k_sub_cpu(geom_sub, self.geom_tr, self.p_size)

                def _diag_k(poly, modes, p):
                    c, l, q, amp = np.exp(p[:4])
                    rms2 = np.array([c * c, l * l, l * l, q * q, q * q, q * q])
                    return np.sum((modes * modes) * rms2[None, :], axis=1) + amp * amp + np.sum(poly * poly, axis=1)

                dk_g = _diag_k(geom_sub["poly"], geom_sub["modes"], self.p_shape)
                dk_t = _diag_k(geom_sub["poly"], geom_sub["modes"], self.p_size)
                K_subs = (Kg_sub, Kg_sub, Kt_sub)
                dks = (dk_g, dk_g, dk_t)
                pv = np.empty((n_cov, 3), dtype=np.float64)
                for m in range(3):
                    Ks = K_subs[m]
                    dm = self.d[m]
                    if self.use_mixed:
                        rhs_s = np.asfortranarray((Ks / dm[None, :]).T.astype(np.float32))
                        V0, _ = lapack.strtrs(self.L[m], rhs_s, lower=1, overwrite_b=1)
                        quad = np.sum(V0.astype(np.float64) ** 2, axis=0)
                        KV_p = Ks @ self.V_P[m]
                        quad -= np.sum(KV_p * KV_p, axis=1)
                    else:
                        rhs_s = np.asfortranarray((Ks / dm[None, :]).T, dtype=np.float64)
                        V0, _ = lapack.dtrtrs(self.L[m], rhs_s, lower=1, overwrite_b=1)
                        quad = np.sum(V0 * V0, axis=0)
                    if V_S[m] is not None:
                        KV_s = Ks @ V_S[m]
                        quad -= np.sum(KV_s * KV_s, axis=1)
                    pv[:, m] = np.maximum(dks[m] - quad, 0.0)
                pred_cov = np.zeros((n_cov, 3, 3), dtype=np.float64)
                pred_cov[:, 0, 0] = pv[:, 0]
                pred_cov[:, 1, 1] = pv[:, 1]
                pred_cov[:, 2, 2] = pv[:, 2]
            else:
                pred_cov = np.zeros((0, 3, 3), dtype=np.float64)
        else:
            n_te = len(geom_te["ccd"]) if geom_te is not None else 0
            pred_mean = np.zeros((n_te, 3), dtype=np.float64)
            pred_cov = np.zeros((len(cov_idx) if cov_idx is not None else 0, 3, 3), dtype=np.float64)

        if compute_loo:
            q_vec = np.column_stack(q_it)
            loo_var_diag = np.maximum(
                1.0 / np.maximum(q_vec, 1e-12) - np.diagonal(R_blocks, axis1=1, axis2=2), 0.0
            )
            loo_psf_cov = np.zeros((N, 3, 3), dtype=np.float64)
            loo_psf_cov[:, 0, 0] = loo_var_diag[:, 0]
            loo_psf_cov[:, 1, 1] = loo_var_diag[:, 1]
            loo_psf_cov[:, 2, 2] = loo_var_diag[:, 2]
            Q_inv = R_blocks + loo_psf_cov
            loo_resid = np.einsum("nij,nj->ni", Q_inv, alpha)
        else:
            loo_resid = np.zeros((N, 3), dtype=np.float64)
            loo_psf_cov = np.zeros((N, 3, 3), dtype=np.float64)

        return pred_mean, pred_cov, loo_resid, loo_psf_cov


# =============================================================================
# Modular Low-VRAM GPU JAX Kernels for Coupled 3x3 Fisher GP
# =============================================================================

@_runtime.gpu_jit(static_argnums=(6,))
def _gpu_factor_component(poly, modes, xy, ccd, valid, params, kernel: str, r_diag):
    """Build K + diag(r) and Jacobi-Cholesky factor for one component (shared compile)."""
    N = modes.shape[0]
    K = _gp_cov_padded(poly, modes, xy, ccd, valid, poly, modes, xy, ccd, valid, params, kernel=kernel)
    idx = jnp.arange(N)
    C = K.at[idx, idx].add(r_diag)
    return _jacobi_cholesky(C)


@_runtime.gpu_jit
def _gpu_diag_inv_chunked(L: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """Compute ``diag((D L L^T D)^{-1})`` in 256-column chunks (23 MB vs 1+ GB VRAM)."""
    N = L.shape[0]
    chunk = 256 if (N >= 256 and N % 256 == 0) else N
    if chunk == N:
        I_n = jnp.eye(N, dtype=jnp.float64)
        V = jax.scipy.linalg.solve_triangular(L, I_n, lower=True)
        return jnp.sum(V * V, axis=0) / (d * d)

    n_chunks = N // chunk
    rows = jnp.arange(N, dtype=jnp.int32)[:, None]
    cols_base = jnp.arange(chunk, dtype=jnp.int32)[None, :]
    q_init = jnp.zeros(N, dtype=jnp.float64)

    def _body(ci, q_acc):
        s = ci * chunk
        rhs = (rows == (s + cols_base)).astype(jnp.float64)
        V = jax.scipy.linalg.solve_triangular(L, rhs, lower=True)
        blk_q = jnp.sum(V * V, axis=0)
        return jax.lax.dynamic_update_slice(q_acc, blk_q, (s,))

    return jax.lax.fori_loop(0, n_chunks, _body, q_init) / (d * d)


@_runtime.gpu_jit
def _gpu_coupled_pcg_no_k(L0, d0, L1, d1, L2, d2, R_off, theta_hat):
    """Exact ``q_k = C_0 p_k`` Block-Jacobi PCG on GPU (zero K_tr needed, early stopping)."""
    def _apply_c0_inv(v):
        return jnp.stack([
            jax.scipy.linalg.cho_solve((L0, True), v[:, 0] / d0) / d0,
            jax.scipy.linalg.cho_solve((L1, True), v[:, 1] / d1) / d1,
            jax.scipy.linalg.cho_solve((L2, True), v[:, 2] / d2) / d2,
        ], axis=1)

    th_norm2 = jnp.maximum(jnp.sum(theta_hat * theta_hat), 1e-30)
    tol2 = (1e-12 * 1e-12) * th_norm2
    x0 = _apply_c0_inv(theta_hat)
    r0 = -jnp.einsum("nij,nj->ni", R_off, x0)
    z0 = _apply_c0_inv(r0)
    rz0 = jnp.sum(r0 * z0)

    def _cond(state):
        i, _, r, _, _, _, _ = state
        return (i < 16) & (jnp.sum(r * r) > tol2)

    def _body(state):
        i, x, r, z, p, q_vec, rz = state
        Ap = q_vec + jnp.einsum("nij,nj->ni", R_off, p)
        pAp = jnp.sum(p * Ap)
        a = jnp.where(pAp > 1e-30, rz / jnp.maximum(pAp, 1e-30), 0.0)
        xn = x + a * p
        rn = r - a * Ap
        zn = _apply_c0_inv(rn)
        rzn = jnp.sum(rn * zn)
        b = jnp.where(rz > 1e-30, rzn / jnp.maximum(rz, 1e-30), 0.0)
        return (i + 1, xn, rn, zn, zn + b * p, rn + b * q_vec, rzn)

    _, alpha, _, _, _, _, _ = jax.lax.while_loop(_cond, _body, (0, x0, r0, z0, z0, r0, rz0))
    return alpha


@_runtime.gpu_jit
def _gpu_woodbury_factor_and_pcg(
    L0, d0, L1, d1, L2, d2, q0_vec, R_off, theta_hat, idx_pad, inv_dm_pad
):
    """Bucket-padded JIT Woodbury update + exact ``q_k = C_0 p_k`` coupled PCG on GPU."""
    N_tr = L0.shape[0]
    k_pad = idx_pad.shape[0]
    E_S = jnp.zeros((N_tr, k_pad), dtype=jnp.float64).at[idx_pad, jnp.arange(k_pad)].set(1.0)

    def _factor_one(Lm, dm, inv_dm_col):
        U_m = jax.scipy.linalg.cho_solve((Lm, True), E_S / dm[:, None]) / dm[:, None]
        W_S = 0.5 * (U_m[idx_pad, :] + U_m[idx_pad, :].T) + jnp.diag(inv_dm_col)
        L_WS = jnp.linalg.cholesky(W_S)
        return jax.scipy.linalg.solve_triangular(L_WS, U_m.T, lower=True).T

    V0 = _factor_one(L0, d0, inv_dm_pad[:, 0])
    V1 = _factor_one(L1, d1, inv_dm_pad[:, 1])
    V2 = _factor_one(L2, d2, inv_dm_pad[:, 2])
    q_it = jnp.maximum(
        q0_vec - jnp.stack([jnp.sum(V0 * V0, axis=1), jnp.sum(V1 * V1, axis=1), jnp.sum(V2 * V2, axis=1)], axis=1),
        1e-12,
    )

    def _apply_c_inv(v):
        y0 = jax.scipy.linalg.cho_solve((L0, True), v[:, 0] / d0) / d0 - V0 @ (V0.T @ v[:, 0])
        y1 = jax.scipy.linalg.cho_solve((L1, True), v[:, 1] / d1) / d1 - V1 @ (V1.T @ v[:, 1])
        y2 = jax.scipy.linalg.cho_solve((L2, True), v[:, 2] / d2) / d2 - V2 @ (V2.T @ v[:, 2])
        return jnp.stack([y0, y1, y2], axis=1)

    th_norm2 = jnp.maximum(jnp.sum(theta_hat * theta_hat), 1e-30)
    tol2 = (1e-12 * 1e-12) * th_norm2
    x0 = _apply_c_inv(theta_hat)
    r0 = -jnp.einsum("nij,nj->ni", R_off, x0)
    z0 = _apply_c_inv(r0)
    rz0 = jnp.sum(r0 * z0)

    def _cond(state):
        i, _, r, _, _, _, _ = state
        return (i < 16) & (jnp.sum(r * r) > tol2)

    def _body(state):
        i, x, r, z, p, q_vec, rz = state
        Ap = q_vec + jnp.einsum("nij,nj->ni", R_off, p)
        pAp = jnp.sum(p * Ap)
        a = jnp.where(pAp > 1e-30, rz / jnp.maximum(pAp, 1e-30), 0.0)
        xn = x + a * p
        rn = r - a * Ap
        zn = _apply_c_inv(rn)
        rzn = jnp.sum(rn * zn)
        b = jnp.where(rz > 1e-30, rzn / jnp.maximum(rz, 1e-30), 0.0)
        return (i + 1, xn, rn, zn, zn + b * p, rn + b * q_vec, rzn)

    _, alpha, _, _, _, _, _ = jax.lax.while_loop(_cond, _body, (0, x0, r0, z0, z0, r0, rz0))
    return alpha, V0, V1, V2, q_it


@_runtime.gpu_jit(static_argnums=(12,))
def _gpu_pred_mean_chunked(
    poly_te, modes_te, xy_te, ccd_te, valid_te,
    poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr,
    p_shape, p_size, kernel: str, alpha,
):
    """Structured + chunked ``K_te @ alpha`` on GPU (zero full K_te materialization)."""
    N_te = modes_te.shape[0]
    a_v = alpha * valid_tr[:, None]

    # 1. Polynomial part
    out = poly_te @ (poly_tr.T @ a_v)

    # 2. Per-CCD part (supports up to 128 CCDs cleanly)
    n_ccds_buf = 128
    w_ccd = jnp.zeros((n_ccds_buf, 6, 3), dtype=jnp.float64)
    w_ccd = w_ccd.at[ccd_tr].add(modes_tr[:, :, None] * a_v[:, None, :])
    cg, lg, qg, amp_g = jnp.exp(p_shape[:4])
    ct, lt, qt, amp_t = jnp.exp(p_size[:4])
    rms2_g = jnp.array([cg * cg, lg * lg, lg * lg, qg * qg, qg * qg, qg * qg])
    rms2_t = jnp.array([ct * ct, lt * lt, lt * lt, qt * qt, qt * qt, qt * qt])
    out = out.at[:, :2].add(jnp.einsum("nm,nmc->nc", modes_te * rms2_g[None, :], w_ccd[ccd_te, :, :2]))
    out = out.at[:, 2].add(jnp.einsum("nm,nm->n", modes_te * rms2_t[None, :], w_ccd[ccd_te, :, 2]))

    # 3. Chunked atmospheric matvec
    chunk = 512 if (N_te >= 512 and N_te % 512 == 0) else (256 if (N_te >= 256 and N_te % 256 == 0) else N_te)
    if chunk == N_te:
        sg = _aniso_distance(xy_te, xy_tr, p_shape[4], p_shape[5], p_shape[6])
        st = _aniso_distance(xy_te, xy_tr, p_size[4], p_size[5], p_size[6])
        Kg_a = _atm_kernel(sg, amp_g, kernel)
        Kt_a = _atm_kernel(st, amp_t, kernel)
        atm = jnp.concatenate([Kg_a @ a_v[:, :2], (Kt_a @ a_v[:, 2])[:, None]], axis=1)
        return (out + atm) * valid_te[:, None]

    n_chunks = N_te // chunk

    def _body(ci, acc):
        s = ci * chunk
        xy_b = jax.lax.dynamic_slice(xy_te, (s, 0), (chunk, 2))
        sg = _aniso_distance(xy_b, xy_tr, p_shape[4], p_shape[5], p_shape[6])
        st = _aniso_distance(xy_b, xy_tr, p_size[4], p_size[5], p_size[6])
        Kg_a = _atm_kernel(sg, amp_g, kernel)
        Kt_a = _atm_kernel(st, amp_t, kernel)
        atm_b = jnp.concatenate([Kg_a @ a_v[:, :2], (Kt_a @ a_v[:, 2])[:, None]], axis=1)
        return jax.lax.dynamic_update_slice(acc, atm_b, (s, 0))

    atm = jax.lax.fori_loop(0, n_chunks, _body, jnp.zeros((N_te, 3), dtype=jnp.float64))
    return (out + atm) * valid_te[:, None]


@_runtime.gpu_jit(static_argnums=(12,))
def _gpu_pred_cov_sub(
    poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
    poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr,
    p_shape, p_size, kernel: str,
    L0, d0, L1, d1, L2, d2,
):
    """Compute diagonal predictive variance only on the ``n_cov`` rows ``cov_idx``."""
    Kg_sub = _gp_cov_padded(
        poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
        poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr, p_shape, kernel=kernel,
    )
    Kt_sub = _gp_cov_padded(
        poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
        poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr, p_size, kernel=kernel,
    )
    V0 = jax.scipy.linalg.solve_triangular(L0, (Kg_sub / d0[None, :]).T, lower=True)
    V1 = jax.scipy.linalg.solve_triangular(L1, (Kg_sub / d1[None, :]).T, lower=True)
    V2 = jax.scipy.linalg.solve_triangular(L2, (Kt_sub / d2[None, :]).T, lower=True)

    def _diag_k(poly, modes, p):
        c, l, q, amp = jnp.exp(p[:4])
        rms2 = jnp.array([c * c, l * l, l * l, q * q, q * q, q * q])
        return jnp.sum((modes * modes) * rms2[None, :], axis=1) + amp * amp + jnp.sum(poly * poly, axis=1)

    dg = _diag_k(poly_sub, modes_sub, p_shape)
    dt = _diag_k(poly_sub, modes_sub, p_size)
    pv = jnp.stack([
        jnp.maximum(dg - jnp.sum(V0 * V0, axis=0), 0.0),
        jnp.maximum(dg - jnp.sum(V1 * V1, axis=0), 0.0),
        jnp.maximum(dt - jnp.sum(V2 * V2, axis=0), 0.0),
    ], axis=1)
    return jnp.einsum("tm,mn->tmn", pv, jnp.eye(3, dtype=jnp.float64))


@_runtime.gpu_jit(static_argnums=(12,))
def _gpu_pred_cov_sub_wb(
    poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
    poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr,
    p_shape, p_size, kernel: str,
    L0, d0, L1, d1, L2, d2, V0_wb, V1_wb, V2_wb,
):
    """Exact diagonal predictive variance with Woodbury update ``C^{-1} = C_0^{-1} - V V^T``."""
    Kg_sub = _gp_cov_padded(
        poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
        poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr, p_shape, kernel=kernel,
    )
    Kt_sub = _gp_cov_padded(
        poly_sub, modes_sub, xy_sub, ccd_sub, valid_sub,
        poly_tr, modes_tr, xy_tr, ccd_tr, valid_tr, p_size, kernel=kernel,
    )
    Z0 = jax.scipy.linalg.solve_triangular(L0, (Kg_sub / d0[None, :]).T, lower=True)
    Z1 = jax.scipy.linalg.solve_triangular(L1, (Kg_sub / d1[None, :]).T, lower=True)
    Z2 = jax.scipy.linalg.solve_triangular(L2, (Kt_sub / d2[None, :]).T, lower=True)

    def _diag_k(poly, modes, p):
        c, l, q, amp = jnp.exp(p[:4])
        rms2 = jnp.array([c * c, l * l, l * l, q * q, q * q, q * q])
        return jnp.sum((modes * modes) * rms2[None, :], axis=1) + amp * amp + jnp.sum(poly * poly, axis=1)

    dg = _diag_k(poly_sub, modes_sub, p_shape)
    dt = _diag_k(poly_sub, modes_sub, p_size)
    # Since C^{-1} = C_0^{-1} - V V^T, k^T C^{-1} k = ||Z||^2 - ||K V||^2, so var = dk - ||Z||^2 + ||K V||^2.
    q0 = jnp.sum(Z0 * Z0, axis=0) - jnp.sum((Kg_sub @ V0_wb) ** 2, axis=1)
    q1 = jnp.sum(Z1 * Z1, axis=0) - jnp.sum((Kg_sub @ V1_wb) ** 2, axis=1)
    q2 = jnp.sum(Z2 * Z2, axis=0) - jnp.sum((Kt_sub @ V2_wb) ** 2, axis=1)
    pv = jnp.stack([
        jnp.maximum(dg - q0, 0.0),
        jnp.maximum(dg - q1, 0.0),
        jnp.maximum(dt - q2, 0.0),
    ], axis=1)
    return jnp.einsum("tm,mn->tmn", pv, jnp.eye(3, dtype=jnp.float64))


@_runtime.gpu_jit
def _gpu_prepare_fisher_blocks(F_tr, h_tr, offset_tr, floor_3, rob_w, c_noise_3, valid_tr):
    eye_3 = jnp.eye(3, dtype=jnp.float64)
    c_sqrt = jnp.sqrt(jnp.maximum(c_noise_3, 1e-6))
    F_sym = 0.5 * (F_tr + jnp.swapaxes(F_tr, -1, -2))
    w_f, V_f = jnp.linalg.eigh(F_sym)
    F_inv_raw = jnp.einsum("nij,nj,nkj->nik", V_f, 1.0 / jnp.maximum(w_f, 1e-4), V_f)
    theta_hat = (jnp.einsum("nij,nj->ni", F_inv_raw, h_tr) + offset_tr) * valid_tr[:, None]
    F_inv = F_inv_raw * (c_sqrt[None, :, None] * c_sqrt[None, None, :])
    R_real = (F_inv + jnp.diag(floor_3)[None, :, :]) / jnp.maximum(rob_w, 1e-4)[:, None, None]
    R_blocks = jnp.where(valid_tr[:, None, None] > 0.5, R_real, eye_3[None, :, :])
    return theta_hat, R_blocks


def _gpu_solve_coupled_woodbury(
    L0, d0, L1, d1, L2, d2, q0_vec, R_diag_0,
    geom_tr_pad, geom_te_pad, p_shape_j, p_size_j, kernel,
    theta_hat, R_blocks, cov_idx_j,
    *, compute_cov: bool, compute_loo: bool,
):
    """Bucket-padded JIT rank-k Woodbury update on GPU when Pass-0 factors already exist."""
    R_diag_it = jnp.diagonal(R_blocks, axis1=1, axis2=2)
    delta_np = np.asarray(R_diag_it - R_diag_0, dtype=np.float64)
    r0_np = np.asarray(R_diag_0, dtype=np.float64)
    changed = np.flatnonzero(np.any(delta_np > 1e-12 * np.maximum(r0_np, 1e-12), axis=1))
    N_tr = int(L0.shape[0])
    if len(changed) > min(512, N_tr // 4) or (len(changed) > 0 and np.any(delta_np[changed] < -1e-12)):
        return None  # signal full refactor

    R_off = R_blocks.at[:, jnp.arange(3), jnp.arange(3)].set(0.0)
    if len(changed) == 0:
        alpha = _gpu_coupled_pcg_no_k(L0, d0, L1, d1, L2, d2, R_off, theta_hat)
        if compute_cov:
            pred_mean = _gpu_pred_mean_chunked(
                geom_te_pad["poly"], geom_te_pad["modes"], geom_te_pad["xy"], geom_te_pad["ccd"], geom_te_pad["valid"],
                geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"], geom_tr_pad["ccd"], geom_tr_pad["valid"],
                p_shape_j, p_size_j, kernel, alpha,
            )
            pred_cov = _gpu_pred_cov_sub(
                geom_te_pad["poly"][cov_idx_j], geom_te_pad["modes"][cov_idx_j], geom_te_pad["xy"][cov_idx_j],
                geom_te_pad["ccd"][cov_idx_j], geom_te_pad["valid"][cov_idx_j],
                geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"], geom_tr_pad["ccd"], geom_tr_pad["valid"],
                p_shape_j, p_size_j, kernel, L0, d0, L1, d1, L2, d2,
            )
        else:
            pred_mean = jnp.zeros((geom_te_pad["modes"].shape[0], 3), dtype=jnp.float64)
            pred_cov = jnp.zeros((cov_idx_j.shape[0], 3, 3), dtype=jnp.float64)
        if compute_loo:
            loo_var_diag = jnp.maximum(
                1.0 / jnp.maximum(q0_vec, 1e-12) - jnp.diagonal(R_blocks, axis1=1, axis2=2), 0.0
            )
            loo_psf_cov = jnp.einsum("nm,mj->nmj", loo_var_diag, jnp.eye(3, dtype=jnp.float64))
            loo_resid = jnp.einsum("nij,nj->ni", R_blocks + loo_psf_cov, alpha)
        else:
            loo_resid = jnp.zeros((N_tr, 3), dtype=jnp.float64)
            loo_psf_cov = jnp.zeros((N_tr, 3, 3), dtype=jnp.float64)
        return pred_mean, pred_cov, loo_resid, loo_psf_cov

    k = len(changed)
    k_pad = next_bucket(k, _WB_BUCKETS)
    idx_pad = np.zeros(k_pad, dtype=np.int32)
    idx_pad[:k] = changed
    inv_dm_pad = np.full((k_pad, 3), 1e30, dtype=np.float64)
    dm = delta_np[changed]
    inv_dm_pad[:k] = np.where(dm > 1e-15, 1.0 / np.maximum(dm, 1e-30), 1e30)

    alpha, V0, V1, V2, q_it = _gpu_woodbury_factor_and_pcg(
        L0, d0, L1, d1, L2, d2, q0_vec, R_off, theta_hat,
        jnp.asarray(idx_pad), jnp.asarray(inv_dm_pad),
    )

    if compute_cov:
        pred_mean = _gpu_pred_mean_chunked(
            geom_te_pad["poly"], geom_te_pad["modes"], geom_te_pad["xy"], geom_te_pad["ccd"], geom_te_pad["valid"],
            geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"], geom_tr_pad["ccd"], geom_tr_pad["valid"],
            p_shape_j, p_size_j, kernel, alpha,
        )
        pred_cov = _gpu_pred_cov_sub_wb(
            geom_te_pad["poly"][cov_idx_j], geom_te_pad["modes"][cov_idx_j], geom_te_pad["xy"][cov_idx_j],
            geom_te_pad["ccd"][cov_idx_j], geom_te_pad["valid"][cov_idx_j],
            geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"], geom_tr_pad["ccd"], geom_tr_pad["valid"],
            p_shape_j, p_size_j, kernel, L0, d0, L1, d1, L2, d2, V0, V1, V2,
        )
    else:
        pred_mean = jnp.zeros((geom_te_pad["modes"].shape[0], 3), dtype=jnp.float64)
        pred_cov = jnp.zeros((cov_idx_j.shape[0], 3, 3), dtype=jnp.float64)

    if compute_loo:
        loo_var_diag = jnp.maximum(
            1.0 / jnp.maximum(q_it, 1e-12) - jnp.diagonal(R_blocks, axis1=1, axis2=2), 0.0
        )
        loo_psf_cov = jnp.einsum("nm,mj->nmj", loo_var_diag, jnp.eye(3, dtype=jnp.float64))
        loo_resid = jnp.einsum("nij,nj->ni", R_blocks + loo_psf_cov, alpha)
    else:
        loo_resid = jnp.zeros((N_tr, 3), dtype=jnp.float64)
        loo_psf_cov = jnp.zeros((N_tr, 3, 3), dtype=jnp.float64)

    return pred_mean, pred_cov, loo_resid, loo_psf_cov


def solve_coupled_fisher_gp_padded(
    geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid,
    geom_te_poly, geom_te_modes, geom_te_xy, geom_te_ccd, geom_te_valid,
    p_shape, p_size,
    kernel: str,
    F_tr, h_tr, offset_tr, floor_3, rob_w, c_noise_3,
    cov_idx_pad,
    compute_cov: bool = True,
    compute_loo: bool = True,
):
    """Fast exact 3x3 coupled Fisher GP solve using three N x N Jacobi-Cholesky factors
    plus exact ``q_k = C_0 p_k`` Block-Jacobi PCG (zero ``K_tr`` or ``K_te`` retention).

    Dispatches to in-place LAPACK on CPU and modular chunked low-VRAM JAX on GPU.
    """
    N_tr = int(geom_tr_modes.shape[0])
    N_te = int(geom_te_modes.shape[0])
    if on_cpu(geom_tr_modes):
        val_tr = np.asarray(geom_tr_valid, dtype=np.float64) > 0.5
        val_te = np.asarray(geom_te_valid, dtype=np.float64) > 0.5
        n_tr = int(np.sum(val_tr))
        n_te = int(np.sum(val_te))
        tr_idx = np.flatnonzero(val_tr)
        te_idx = np.flatnonzero(val_te)

        F_np = np.asarray(F_tr, dtype=np.float64)
        h_np = np.asarray(h_tr, dtype=np.float64)
        off_np = np.asarray(offset_tr, dtype=np.float64)
        fl_np = np.asarray(floor_3, dtype=np.float64)
        rw_np = np.asarray(rob_w, dtype=np.float64)
        cn_np = np.asarray(c_noise_3, dtype=np.float64)

        F_inv_all, _ = safe_batch_inv(F_np, min_eig=1e-4)
        c_sqrt = np.sqrt(np.maximum(cn_np, 1e-6))
        theta_all = np.einsum("nij,nj->ni", F_inv_all, h_np) + off_np
        theta_all = np.where(val_tr[:, None], theta_all, 0.0)
        R_real = (F_inv_all * (c_sqrt[None, :, None] * c_sqrt[None, None, :]) + np.diag(fl_np)[None]) / np.maximum(rw_np, 1e-4)[:, None, None]
        R_blocks_all = np.where(val_tr[:, None, None], R_real, np.eye(3)[None])

        if n_tr == 0:
            return (
                jnp.zeros((N_te, 3), dtype=jnp.float64),
                jnp.zeros((len(cov_idx_pad), 3, 3), dtype=jnp.float64),
                jnp.zeros((N_tr, 3), dtype=jnp.float64),
                jnp.zeros((N_tr, 3, 3), dtype=jnp.float64),
                jnp.asarray(R_blocks_all),
            )

        geom_tr_raw = dict(
            poly=np.asarray(geom_tr_poly, dtype=np.float64)[tr_idx],
            modes=np.asarray(geom_tr_modes, dtype=np.float64)[tr_idx],
            xy=np.asarray(geom_tr_xy, dtype=np.float64)[tr_idx],
            ccd=np.asarray(geom_tr_ccd, dtype=np.int32)[tr_idx],
        )
        geom_te_raw = dict(
            poly=np.asarray(geom_te_poly, dtype=np.float64)[te_idx],
            modes=np.asarray(geom_te_modes, dtype=np.float64)[te_idx],
            xy=np.asarray(geom_te_xy, dtype=np.float64)[te_idx],
            ccd=np.asarray(geom_te_ccd, dtype=np.int32)[te_idx],
        )
        solver = _CPUFactorizedGP(
            geom_tr_raw, np.asarray(p_shape), np.asarray(p_size), R_blocks_all[tr_idx],
            use_mixed=(n_tr > _MIXED_PREC_N_THRESH),
        )
        cov_raw = np.asarray(cov_idx_pad, dtype=np.int64)
        te_pos = np.full(N_te, -1, dtype=np.int64)
        te_pos[te_idx] = np.arange(n_te, dtype=np.int64)
        cov_mapped = te_pos[np.clip(cov_raw, 0, max(N_te - 1, 0))]
        valid_cov = (cov_raw >= 0) & (cov_raw < N_te) & (cov_mapped >= 0)
        cov_compact = cov_mapped[valid_cov]

        pm_c, pc_c, lr_c, lc_c = solver.solve_pass(
            theta_all[tr_idx], R_blocks_all[tr_idx], [None, None, None], solver.q0,
            geom_te=geom_te_raw if n_te > 0 else None,
            cov_idx=cov_compact,
            compute_cov=compute_cov and (n_te > 0),
            compute_loo=compute_loo,
        )
        pred_mean_pad = np.zeros((N_te, 3), dtype=np.float64)
        if compute_cov and n_te > 0:
            pred_mean_pad[te_idx] = pm_c
        pred_cov_pad = np.zeros((len(cov_raw), 3, 3), dtype=np.float64)
        if compute_cov and np.any(valid_cov):
            pred_cov_pad[valid_cov] = pc_c
        loo_res_pad = np.zeros((N_tr, 3), dtype=np.float64)
        loo_cov_pad = np.zeros((N_tr, 3, 3), dtype=np.float64)
        if compute_loo:
            loo_res_pad[tr_idx] = lr_c
            loo_cov_pad[tr_idx] = lc_c
        return (
            jnp.asarray(pred_mean_pad),
            jnp.asarray(pred_cov_pad),
            jnp.asarray(loo_res_pad),
            jnp.asarray(loo_cov_pad),
            jnp.asarray(R_blocks_all),
        )

    # Modular low-VRAM GPU path
    theta_hat, R_blocks = _gpu_prepare_fisher_blocks(
        F_tr, h_tr, offset_tr, floor_3, rob_w, c_noise_3, geom_tr_valid
    )
    L0, d0 = _gpu_factor_component(
        geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid, p_shape, kernel, R_blocks[:, 0, 0]
    )
    L1, d1 = _gpu_factor_component(
        geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid, p_shape, kernel, R_blocks[:, 1, 1]
    )
    L2, d2 = _gpu_factor_component(
        geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid, p_size, kernel, R_blocks[:, 2, 2]
    )
    R_off = R_blocks.at[:, jnp.arange(3), jnp.arange(3)].set(0.0)
    alpha = _gpu_coupled_pcg_no_k(L0, d0, L1, d1, L2, d2, R_off, theta_hat)

    if compute_cov:
        pred_mean = _gpu_pred_mean_chunked(
            geom_te_poly, geom_te_modes, geom_te_xy, geom_te_ccd, geom_te_valid,
            geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid,
            p_shape, p_size, kernel, alpha,
        )
        pred_cov = _gpu_pred_cov_sub(
            geom_te_poly[cov_idx_pad], geom_te_modes[cov_idx_pad], geom_te_xy[cov_idx_pad],
            geom_te_ccd[cov_idx_pad], geom_te_valid[cov_idx_pad],
            geom_tr_poly, geom_tr_modes, geom_tr_xy, geom_tr_ccd, geom_tr_valid,
            p_shape, p_size, kernel, L0, d0, L1, d1, L2, d2,
        )
    else:
        pred_mean = jnp.zeros((N_te, 3), dtype=jnp.float64)
        pred_cov = jnp.zeros((cov_idx_pad.shape[0], 3, 3), dtype=jnp.float64)

    if compute_loo:
        q0 = _gpu_diag_inv_chunked(L0, d0)
        q1 = _gpu_diag_inv_chunked(L1, d1)
        q2 = _gpu_diag_inv_chunked(L2, d2)
        q_vec = jnp.stack([q0, q1, q2], axis=1)
        loo_var_diag = jnp.maximum(
            1.0 / jnp.maximum(q_vec, 1e-12) - jnp.diagonal(R_blocks, axis1=1, axis2=2), 0.0
        )
        loo_psf_cov = jnp.einsum("nm,mj->nmj", loo_var_diag, jnp.eye(3, dtype=jnp.float64))
        loo_resid = jnp.einsum("nij,nj->ni", R_blocks + loo_psf_cov, alpha)
    else:
        loo_resid = jnp.zeros((N_tr, 3), dtype=jnp.float64)
        loo_psf_cov = jnp.zeros((N_tr, 3, 3), dtype=jnp.float64)

    return pred_mean, pred_cov, loo_resid, loo_psf_cov, R_blocks


# =============================================================================
# Shared Per-Star Flux, Variance, Schur Fisher, and Unified Stage-2 GP Solver
# =============================================================================

def _flux_and_smooth_var_cpu(vignets, masks, s0, sky_var, inv_gain, r_ap_flux):
    """Chunked vectorized 2-step optimal flux, smooth-Poisson variance, and core chi2."""
    vig_np = np.asarray(vignets, dtype=np.float64)
    msk_np = np.asarray(masks, dtype=np.bool_)
    s0_np = np.asarray(s0, dtype=np.float64)
    sv_np = np.asarray(sky_var, dtype=np.float64)
    ig_np = np.asarray(inv_gain, dtype=np.float64)

    N, H, W = vig_np.shape
    yy, xx = np.mgrid[:H, :W]
    r2 = (xx - W // 2) ** 2 + (yy - H // 2) ** 2
    ap = r2 <= (r_ap_flux * r_ap_flux)
    core = r2 < 36.0

    f_hat = np.empty(N, dtype=np.float64)
    var = np.empty((N, H, W), dtype=np.float64)
    chi2_core = np.empty(N, dtype=np.float64)
    chunk = 512
    ranges = [(i0, min(i0 + chunk, N)) for i0 in range(0, N, chunk)]

    def _chunk(rng):
        i0, i1 = rng
        vb = vig_np[i0:i1]
        mb = msk_np[i0:i1]
        sb = s0_np[i0:i1]
        svb = sv_np[i0:i1, None, None]
        igb = ig_np[i0:i1, None, None]
        m_ap = mb & ap[None]
        s_ap = np.where(m_ap, sb, 0.0)
        f0 = np.maximum(
            np.sum(vb * s_ap, axis=(1, 2)) / np.maximum(np.sum(s_ap * s_ap, axis=(1, 2)), 1e-12),
            1.0,
        )
        v0 = svb + np.maximum(f0[:, None, None] * sb, 0.0) * igb
        w = np.where(m_ap, 1.0 / v0, 0.0)
        fh = np.maximum(
            np.sum(w * vb * sb, axis=(1, 2)) / np.maximum(np.sum(w * sb * sb, axis=(1, 2)), 1e-12),
            1.0,
        )
        f_hat[i0:i1] = fh
        fs = fh[:, None, None] * sb
        vv = svb + np.maximum(fs, 0.0) * igb
        var[i0:i1] = vv
        cm = mb & core[None]
        r2_b = np.where(cm, ((vb - fs) ** 2) / vv, 0.0)
        chi2_core[i0:i1] = np.sum(r2_b, axis=(1, 2)) / np.maximum(np.sum(cm, axis=(1, 2)), 1.0)

    _runtime.map_threads(_chunk, ranges)
    return jnp.asarray(f_hat), jnp.asarray(var), jnp.asarray(chi2_core)


@_runtime.gpu_jit(static_argnums=(5,))
def _flux_and_smooth_var_jax_impl(
    vignets: jnp.ndarray,
    masks: jnp.ndarray,
    s0: jnp.ndarray,
    sky_var: jnp.ndarray,
    inv_gain: jnp.ndarray,
    r_ap_flux: float = 16.0,
):
    n_nat = vignets.shape[-1]
    yy, xx = jnp.mgrid[:n_nat, :n_nat]
    ap = (jnp.hypot(xx - n_nat // 2, yy - n_nat // 2) <= r_ap_flux).astype(jnp.float64)
    m_ap = masks.astype(jnp.float64) * ap[None, :, :]

    f0 = jnp.maximum(
        jnp.sum(m_ap * vignets * s0, axis=(1, 2))
        / jnp.maximum(jnp.sum(m_ap * s0 * s0, axis=(1, 2)), 1e-12),
        1.0,
    )
    var0 = sky_var[:, None, None] + jnp.maximum(f0[:, None, None] * s0, 0.0) * inv_gain[:, None, None]
    w = m_ap / var0
    f_hat = jnp.maximum(
        jnp.sum(w * vignets * s0, axis=(1, 2))
        / jnp.maximum(jnp.sum(w * s0 * s0, axis=(1, 2)), 1e-12),
        1.0,
    )
    var = sky_var[:, None, None] + jnp.maximum(f_hat[:, None, None] * s0, 0.0) * inv_gain[:, None, None]

    core = (jnp.hypot(xx - n_nat // 2, yy - n_nat // 2) < 6.0).astype(jnp.float64)[None, :, :] * masks.astype(jnp.float64)
    r2 = ((vignets - f_hat[:, None, None] * s0) ** 2) / var
    chi2_core = jnp.sum(r2 * core, axis=(1, 2)) / jnp.maximum(jnp.sum(core, axis=(1, 2)), 1.0)
    return f_hat, var, chi2_core


def flux_and_smooth_var_jax(
    vignets: jnp.ndarray,
    masks: jnp.ndarray,
    s0: jnp.ndarray,
    sky_var: jnp.ndarray,
    inv_gain: jnp.ndarray,
    r_ap_flux: float = 16.0,
):
    """Exact 2-step optimal flux, smooth/model-predicted Poisson pixel variance, and core chi2."""
    if on_cpu(vignets) and on_cpu(s0):
        return _flux_and_smooth_var_cpu(vignets, masks, s0, sky_var, inv_gain, float(r_ap_flux))
    return _flux_and_smooth_var_jax_impl(vignets, masks, s0, sky_var, inv_gain, r_ap_flux)


def _schur_fisher_core3_cpu(
    vignets, masks, s0, f_hat, var, offsets, aperture_radius, r_box: int = 12
):
    """Chunked exact 1D-spectral-matrix Schur-complement 3x3 Fisher on CPU."""
    vig_np = np.asarray(vignets, dtype=np.float64)
    msk_np = np.asarray(masks, dtype=np.bool_)
    s0_np = np.asarray(s0, dtype=np.float64)
    f_np = np.asarray(f_hat, dtype=np.float64)
    var_np = np.asarray(var, dtype=np.float64)
    off_np = np.asarray(offsets, dtype=np.float64)

    N, H, W = vig_np.shape
    rb = min(int(r_box), H // 2)
    c0, c1 = H // 2 - rb, H // 2 + rb + 1
    sl = slice(c0, c1)
    n_b = c1 - c0
    n_pix = n_b * n_b
    D_box_y = np.ascontiguousarray(spectral_diff_matrix_1d(H, pad=16)[c0:c1, :])
    D_box_xT = np.ascontiguousarray(spectral_diff_matrix_1d(W, pad=16)[c0:c1, :].T)

    yy = (np.arange(c0, c1, dtype=np.float64) - (H // 2))[:, None]
    xx = (np.arange(c0, c1, dtype=np.float64) - (W // 2))[None, :]
    ap = (np.hypot(xx, yy) <= float(aperture_radius)).astype(np.float64)
    eye3 = 1e-12 * np.eye(3, dtype=np.float64)[None, :, :]

    F_out = np.empty((N, 3, 3), dtype=np.float64)
    h_out = np.empty((N, 3), dtype=np.float64)
    chunk = 512
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        k = i1 - i0
        s0_b = s0_np[i0:i1]
        dS_dx = np.matmul(s0_b[:, sl, :], D_box_xT)
        dS_dy = np.matmul(D_box_y, s0_b[:, :, sl])
        s0_c = s0_b[:, sl, sl]
        dx = off_np[i0:i1, 0][:, None, None]
        dy = off_np[i0:i1, 1][:, None, None]
        x = xx[None, :, :] - dx
        y = yy[None, :, :] - dy

        dg1 = -x * dS_dx + y * dS_dy
        dg2 = -y * dS_dx - x * dS_dy
        dlnT = -s0_c - 0.5 * (x * dS_dx + y * dS_dy)

        fk = f_np[i0:i1]
        w_pix = (msk_np[i0:i1, sl, sl] * ap[None]) * ((fk * fk)[:, None, None] / var_np[i0:i1, sl, sl])
        r = (vig_np[i0:i1, sl, sl] - fk[:, None, None] * s0_c) / np.maximum(fk, 1.0)[:, None, None]

        U = np.stack([s0_c, -dS_dx, -dS_dy], axis=-1).reshape(k, n_pix, 3)
        J = np.stack([dg1, dg2, dlnT], axis=-1).reshape(k, n_pix, 3)
        wf = w_pix.reshape(k, n_pix)
        rf = r.reshape(k, n_pix)
        Jw = J * wf[:, :, None]
        Uw = U * wf[:, :, None]

        F_JJ = np.einsum("npi,npj->nij", J, Jw)
        F_JU = np.einsum("npi,npk->nik", J, Uw)
        F_UU = np.einsum("npk,npl->nkl", U, Uw) + eye3
        h_J = np.einsum("npi,np->ni", Jw, rf)
        h_U = np.einsum("npk,np->nk", Uw, rf)

        X = np.linalg.solve(F_UU, np.swapaxes(F_JU, -1, -2))
        u = np.linalg.solve(F_UU, h_U[..., None])[..., 0]
        Fs = F_JJ - np.einsum("nik,nkj->nij", F_JU, X)
        F_out[i0:i1] = 0.5 * (Fs + np.swapaxes(Fs, -1, -2))
        h_out[i0:i1] = h_J - np.einsum("nik,nk->ni", F_JU, u)
    return jnp.asarray(F_out), jnp.asarray(h_out)


@_runtime.gpu_jit(static_argnums=(7,))
def _schur_fisher_core3_gpu(
    vignets: jnp.ndarray,
    masks: jnp.ndarray,
    s0: jnp.ndarray,
    f_hat: jnp.ndarray,
    var: jnp.ndarray,
    offsets: jnp.ndarray,
    aperture_radius: float,
    r_box: int = 12,
):
    """Exact 1D-spectral-matrix chunked Schur-complement 3x3 Fisher on GPU."""
    N, H, W = vignets.shape
    rb = min(r_box, H // 2)
    c0, c1 = H // 2 - rb, H // 2 + rb + 1
    n_b = c1 - c0
    n_pix = n_b * n_b
    D_box_y = jnp.asarray(spectral_diff_matrix_1d(H, pad=16)[c0:c1, :])
    D_box_xT = jnp.asarray(spectral_diff_matrix_1d(W, pad=16)[c0:c1, :].T)
    yy = (jnp.arange(c0, c1, dtype=jnp.float64) - (H // 2))[:, None]
    xx = (jnp.arange(c0, c1, dtype=jnp.float64) - (W // 2))[None, :]
    ap = (jnp.hypot(xx, yy) <= aperture_radius).astype(jnp.float64)
    eye3 = 1e-12 * jnp.eye(3, dtype=jnp.float64)[None, :, :]

    def _chunk_fn(vig_b, msk_b, s0_b, f_b, var_b, off_b):
        k = vig_b.shape[0]
        dS_dx = jnp.matmul(s0_b[:, c0:c1, :], D_box_xT)
        dS_dy = jnp.matmul(D_box_y, s0_b[:, :, c0:c1])
        s0_c = s0_b[:, c0:c1, c0:c1]
        x = xx[None, :, :] - off_b[:, 0][:, None, None]
        y = yy[None, :, :] - off_b[:, 1][:, None, None]
        dg1 = -x * dS_dx + y * dS_dy
        dg2 = -y * dS_dx - x * dS_dy
        dlnT = -s0_c - 0.5 * (x * dS_dx + y * dS_dy)

        w_pix = (msk_b[:, c0:c1, c0:c1].astype(jnp.float64) * ap[None]) * (f_b[:, None, None] ** 2) / var_b[:, c0:c1, c0:c1]
        r = (vig_b[:, c0:c1, c0:c1] - f_b[:, None, None] * s0_c) / jnp.maximum(f_b[:, None, None], 1.0)
        U = jnp.stack([s0_c, -dS_dx, -dS_dy], axis=-1).reshape(k, n_pix, 3)
        J = jnp.stack([dg1, dg2, dlnT], axis=-1).reshape(k, n_pix, 3)
        wf = w_pix.reshape(k, n_pix)
        rf = r.reshape(k, n_pix)
        Jw = J * wf[:, :, None]
        Uw = U * wf[:, :, None]

        F_JJ = jnp.einsum("npi,npj->nij", J, Jw)
        F_JU = jnp.einsum("npi,npk->nik", J, Uw)
        F_UU = jnp.einsum("npk,npl->nkl", U, Uw) + eye3
        h_J = jnp.einsum("npi,np->ni", Jw, rf)
        h_U = jnp.einsum("npk,np->nk", Uw, rf)
        X = jnp.linalg.solve(F_UU, jnp.swapaxes(F_JU, -1, -2))
        u = jnp.linalg.solve(F_UU, h_U[..., None])[..., 0]
        Fs = F_JJ - jnp.einsum("nik,nkj->nij", F_JU, X)
        return 0.5 * (Fs + jnp.swapaxes(Fs, -1, -2)), h_J - jnp.einsum("nik,nk->ni", F_JU, u)

    chunk = 256
    if N % chunk != 0 or N <= chunk:
        return _chunk_fn(vignets, masks, s0, f_hat, var, offsets)

    n_chunks = N // chunk
    F_out = jnp.empty((N, 3, 3), dtype=jnp.float64)
    h_out = jnp.empty((N, 3), dtype=jnp.float64)

    def _body(ci, carry):
        Fa, ha = carry
        s = ci * chunk
        Fb, hb = _chunk_fn(
            jax.lax.dynamic_slice(vignets, (s, 0, 0), (chunk, H, W)),
            jax.lax.dynamic_slice(masks, (s, 0, 0), (chunk, H, W)),
            jax.lax.dynamic_slice(s0, (s, 0, 0), (chunk, H, W)),
            jax.lax.dynamic_slice(f_hat, (s,), (chunk,)),
            jax.lax.dynamic_slice(var, (s, 0, 0), (chunk, H, W)),
            jax.lax.dynamic_slice(offsets, (s, 0), (chunk, 2)),
        )
        return (
            jax.lax.dynamic_update_slice(Fa, Fb, (s, 0, 0)),
            jax.lax.dynamic_update_slice(ha, hb, (s, 0)),
        )

    return jax.lax.fori_loop(0, n_chunks, _body, (F_out, h_out))


def schur_fisher_core3_padded(
    vignets: jnp.ndarray,
    masks: jnp.ndarray,
    s0: jnp.ndarray,
    f_hat: jnp.ndarray,
    var: jnp.ndarray,
    offsets: jnp.ndarray,
    aperture_radius: float,
    r_box: int = 12,
):
    """Exact 3x3 Schur-complement Fisher ``(F3, h3)`` for ``(g1, g2, ln T)``.

    Uses exact 1D separable spectral differentiation on the active ``(2*r_box+1)^2``
    aperture bounding box (bit-equivalent to ``pad=16`` 2D FFT without padding overhead).
    """
    if on_cpu(vignets) and on_cpu(s0):
        return _schur_fisher_core3_cpu(vignets, masks, s0, f_hat, var, offsets, aperture_radius, r_box)
    return _schur_fisher_core3_gpu(vignets, masks, s0, f_hat, var, offsets, aperture_radius, r_box)


def solve_stage2_fisher_gp(
    *,
    geom_tr_raw: dict,
    geom_te_raw: dict,
    F3_tr: np.ndarray,
    h3_tr: np.ndarray,
    base_theta_tr: np.ndarray,
    chi2_tr: np.ndarray,
    mag_tr: np.ndarray,
    cov_idx: np.ndarray,
    kernel: str = "aniso_exp",
    shape_floor: float = 0.0022,
    size_floor: float = 0.0115,
    n_irls: int = 2,
    huber_z: float = 3.5,
    use_brighter_fatter: bool = True,
    chrom_shift_tr: Optional[np.ndarray] = None,
    eb_max_stars: int = 1024,
    pre_hyper: Optional[dict] = None,
    return_loo: bool = True,
    single_tr: Optional[np.ndarray] = None,
    added_size_offset_bins: Optional[tuple] = None,
) -> dict:
    """Unified Stage-2 Fisher GP solver (EB + IRLS with Woodbury reuse + flux-linear BF).

    ``chrom_shift_tr`` is the change of each star's PSF with its colour, None for a model
    without a colour term. ``single_tr`` marks the stars that set the size's brighter-fatter slope and
    hyperparameters, all of them by default.
    """
    n_tr = len(F3_tr)
    n_te = len(geom_te_raw["ccd"])
    k_base = kernel.replace("aniso_", "")
    use_chrom = chrom_shift_tr is not None

    F3_inv_tr, _ = safe_batch_inv(F3_tr, min_eig=1e-4)
    F3_inv_diag = np.diagonal(F3_inv_tr, axis1=1, axis2=2)
    theta3_mle = np.einsum("nij,nj->ni", F3_inv_tr, h3_tr)
    fv_g_tr = 0.5 * (F3_inv_diag[:, 0] + F3_inv_diag[:, 1])
    fv_t_tr = F3_inv_diag[:, 2]

    x_bf_tr = flux_linear_bf_coord(mag_tr)
    single = np.ones(n_tr, dtype=bool) if single_tr is None else single_tr
    bf_fit_mask = single & (mag_tr > 18.3) & (mag_tr < 22.3)

    bf_slopes_3 = np.zeros(3, dtype=np.float64)

    if use_brighter_fatter:
        res_t = theta3_mle[:, 2] - chrom_shift_tr[:, 2] if use_chrom else theta3_mle[:, 2]
        w_t = np.where(bf_fit_mask, 1.0 / (fv_t_tr + size_floor**2), 0.0)
        bf_slopes_3 = _fit_bf_size_slope(x_bf_tr, res_t, w_t, use_chrom)

    if pre_hyper is not None:
        p_shape = np.asarray(pre_hyper["p_shape"], dtype=np.float64)
        p_size = np.asarray(pre_hyper["p_size"], dtype=np.float64)
        c_noise_g = float(pre_hyper["c_noise_g"])
        floor_g = float(pre_hyper["floor_g"])
        c_noise_t = float(pre_hyper["c_noise_t"])
        floor_t = float(pre_hyper["floor_t"])
    else:
        p_shape = STAR_FIELD_SHAPE_PARAMS.copy()
        p_size = STAR_FIELD_SIZE_PARAMS.copy()

        y3_nobf = theta3_mle + base_theta_tr
        if use_brighter_fatter:
            y3_nobf = y3_nobf - x_bf_tr[:, None] * bf_slopes_3[None, :]
        if use_chrom:
            y3_nobf = y3_nobf - chrom_shift_tr
        p_shape, c_noise_g, floor_g = fit_eb_gp(
            geom_tr_raw, y3_nobf[:, :2], fv_g_tr, p_shape,
            init_c_noise=1.0, init_floor=shape_floor, kernel=kernel,
            eb_max_stars=eb_max_stars,
        )
        p_size, c_noise_t, floor_t = fit_eb_gp(
            {k: v[single] for k, v in geom_tr_raw.items()},
            y3_nobf[single, 2:3] - float(np.mean(y3_nobf[single, 2:3])), fv_t_tr[single], p_size,
            init_c_noise=1.0, init_floor=size_floor, kernel=kernel,
            eb_max_stars=eb_max_stars,
        )

    use_added_off = (
        added_size_offset_bins is not None and np.any(~single) and np.any(single)
    )
    if use_added_off:
        off_edges = np.asarray(added_size_offset_bins, dtype=np.float64)
        n_off_bins = len(off_edges) - 1
        off_bin_id = np.clip(np.digitize(mag_tr, off_edges) - 1, 0, n_off_bins - 1)
        delta_bin = np.zeros(n_off_bins, dtype=np.float64)
        y_t0 = theta3_mle[:, 2] + base_theta_tr[:, 2]
        if use_brighter_fatter:
            y_t0 = y_t0 - x_bf_tr * bf_slopes_3[2]
        if use_chrom:
            y_t0 = y_t0 - chrom_shift_tr[:, 2]
        w_t0 = 1.0 / (c_noise_t * fv_t_tr + floor_t**2)
        g_mean_all = float(
            np.sum(w_t0[single] * y_t0[single]) / np.maximum(np.sum(w_t0[single]), 1e-12)
        )
        ccd_tr = geom_tr_raw["ccd"]
        n_ccds_g = max(int(np.max(ccd_tr)) + 1, 40) if len(ccd_tr) else 40
        ccd_gmean = np.full(n_ccds_g, g_mean_all, dtype=np.float64)
        for c_id in range(n_ccds_g):
            mc = single & (ccd_tr == c_id)
            if np.sum(mc) >= 2:
                ccd_gmean[c_id] = float(np.sum(w_t0[mc] * y_t0[mc]) / np.sum(w_t0[mc]))
        prior_lam = 1.0 / (0.05**2)
        for b_id in range(n_off_bins):
            mb = (~single) & (off_bin_id == b_id)
            if np.sum(mb) >= 3:
                wb = float(np.sum(w_t0[mb]))
                delta_bin[b_id] = float(
                    np.sum(w_t0[mb] * (y_t0[mb] - ccd_gmean[ccd_tr[mb]]))
                ) / (wb + prior_lam)
    else:
        off_bin_id = None
        delta_bin = np.zeros(0, dtype=np.float64)

    n_passes = max(3 if use_added_off else 1, int(n_irls))
    chi2_w_tr = np.minimum(1.0, 3.0 / np.maximum(chi2_tr, 1.0))
    rob_w_tr = chi2_w_tr.copy()
    floor_3_np = np.array([floor_g**2, floor_g**2, floor_t**2], dtype=np.float64)
    c_noise_3_np = np.array([c_noise_g, c_noise_g, c_noise_t], dtype=np.float64)
    c_sqrt = np.sqrt(np.maximum(c_noise_3_np, 1e-6))
    F_inv_scaled = F3_inv_tr * (c_sqrt[None, :, None] * c_sqrt[None, None, :]) + np.diag(floor_3_np)[None, :, :]

    loo_res = np.zeros((n_tr, 3), dtype=np.float64)
    loo_cov_tr = np.zeros((n_tr, 3, 3), dtype=np.float64)
    pred_mean_out = np.zeros((n_te, 3), dtype=np.float64)
    pred_cov_out = np.zeros((len(cov_idx), 3, 3), dtype=np.float64)
    R_blk_tr = None
    h_adj_tr = h3_tr

    if on_cpu():
        cpu_solver: Optional[_CPUFactorizedGP] = None
        for it in range(n_passes):
            is_last = it == (n_passes - 1)
            total_shift_np = np.zeros((n_tr, 3), dtype=np.float64)
            if use_brighter_fatter:
                total_shift_np = total_shift_np + x_bf_tr[:, None] * bf_slopes_3[None, :]
            if use_chrom:
                total_shift_np = total_shift_np + chrom_shift_tr
            if use_added_off:
                total_shift_np[:, 2] = total_shift_np[:, 2] + np.where(
                    single, 0.0, delta_bin[off_bin_id]
                )
            if use_brighter_fatter or use_chrom or use_added_off:
                h_adj_tr = h3_tr - np.einsum("nij,nj->ni", F3_tr, total_shift_np)
                theta_hat = theta3_mle - total_shift_np + base_theta_tr
            else:
                h_adj_tr = h3_tr
                theta_hat = theta3_mle + base_theta_tr

            R_blk_tr = F_inv_scaled / np.maximum(rob_w_tr, 1e-4)[:, None, None]
            need_loo = (not is_last) or bool(return_loo)

            if cpu_solver is None:
                cpu_solver = _CPUFactorizedGP(
                    geom_tr_raw, p_shape, p_size, R_blk_tr,
                    use_mixed=(n_tr > _MIXED_PREC_N_THRESH),
                )
                V_S = [None, None, None]
                q_it = cpu_solver.q0
            else:
                V_S, q_it = cpu_solver.build_woodbury_update(R_blk_tr)
                if V_S is None:
                    cpu_solver = _CPUFactorizedGP(
                        geom_tr_raw, p_shape, p_size, R_blk_tr,
                        use_mixed=(n_tr > _MIXED_PREC_N_THRESH),
                    )
                    V_S = [None, None, None]
                    q_it = cpu_solver.q0

            pred_mean_out, pred_cov_out, loo_res_it, loo_cov_it = cpu_solver.solve_pass(
                theta_hat, R_blk_tr, V_S, q_it,
                geom_te=geom_te_raw,
                cov_idx=np.asarray(cov_idx, dtype=np.int64),
                compute_cov=is_last,
                compute_loo=need_loo,
            )
            if need_loo:
                loo_res = loo_res_it
                loo_cov_tr = loo_cov_it
            if not is_last:
                loo_var_tot = loo_cov_tr + R_blk_tr
                loo_tot_inv, _ = safe_batch_inv(loo_var_tot, min_eig=1e-12)
                z2 = np.einsum("ni,nij,nj->n", loo_res, loo_tot_inv, loo_res)
                rob_w_tr = np.minimum(1.0, huber_z / np.sqrt(np.maximum(z2 / 3.0, 1e-12))) * chi2_w_tr

                if use_brighter_fatter:
                    res_t = loo_res[:, 2] + x_bf_tr * bf_slopes_3[2]
                    w_t = np.where(bf_fit_mask, rob_w_tr / (c_noise_t * fv_t_tr + floor_t**2), 0.0)
                    bf_slopes_3 = _fit_bf_size_slope(x_bf_tr, res_t, w_t, use_chrom)
                if use_added_off:
                    w_t_all = rob_w_tr / (c_noise_t * fv_t_tr + floor_t**2)
                    r_gold = float(
                        np.sum(w_t_all[single] * loo_res[single, 2])
                        / np.maximum(np.sum(w_t_all[single]), 1e-12)
                    )
                    prior_lam = 1.0 / (0.05**2)
                    for b_id in range(len(delta_bin)):
                        mb = (~single) & (off_bin_id == b_id)
                        if np.sum(mb) >= 3:
                            wb = float(np.sum(w_t_all[mb]))
                            rb = float(
                                np.sum(w_t_all[mb] * loo_res[mb, 2]) / np.maximum(wb, 1e-12)
                            )
                            delta_bin[b_id] = (
                                wb * (delta_bin[b_id] + rb - r_gold)
                            ) / (wb + prior_lam)
        del cpu_solver
    else:
        n_tr_pad = next_bucket(n_tr, STAR_BUCKETS)
        n_te_pad = next_bucket(max(n_te, 1), STAR_BUCKETS)
        geom_tr_pad = pad_geometry(geom_tr_raw, n_tr_pad)
        geom_te_pad = pad_geometry(geom_te_raw, n_te_pad)

        F_tr_pad = np.broadcast_to(np.eye(3, dtype=np.float64), (n_tr_pad, 3, 3)).copy()
        h_tr_pad = np.zeros((n_tr_pad, 3), dtype=np.float64)
        off_tr_pad = np.zeros((n_tr_pad, 3), dtype=np.float64)
        chi2_w_pad = np.ones(n_tr_pad, dtype=np.float64)
        F_tr_pad[:n_tr] = F3_tr
        off_tr_pad[:n_tr] = base_theta_tr
        chi2_w_pad[:n_tr] = chi2_w_tr
        rob_w_pad = chi2_w_pad.copy()

        n_cov = len(cov_idx)
        cov_buckets = (64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192)
        n_cov_pad = next_bucket(max(n_cov, 1), cov_buckets)
        cov_idx_pad = np.zeros(n_cov_pad, dtype=np.int32)
        if n_cov > 0:
            cov_idx_pad[:n_cov] = cov_idx

        F_tr_j = jnp.asarray(F_tr_pad)
        off_tr_j = jnp.asarray(off_tr_pad)
        floor_3_j = jnp.asarray(floor_3_np)
        c_noise_3_j = jnp.asarray(c_noise_3_np)
        p_shape_j = jnp.asarray(p_shape, dtype=jnp.float64)
        p_size_j = jnp.asarray(p_size, dtype=jnp.float64)
        cov_idx_j = jnp.asarray(cov_idx_pad)

        cached_gpu = None
        pred_mean_pad = pred_cov_pad = loo_res_pad = loo_cov_pad = R_blk_pad = None

        for it in range(n_passes):
            is_last = it == (n_passes - 1)
            total_shift_np = np.zeros((n_tr, 3), dtype=np.float64)
            if use_brighter_fatter:
                total_shift_np = total_shift_np + x_bf_tr[:, None] * bf_slopes_3[None, :]
            if use_chrom:
                total_shift_np = total_shift_np + chrom_shift_tr
            if use_added_off:
                total_shift_np[:, 2] = total_shift_np[:, 2] + np.where(
                    single, 0.0, delta_bin[off_bin_id]
                )
            if use_brighter_fatter or use_chrom or use_added_off:
                h_adj_tr = h3_tr - np.einsum("nij,nj->ni", F3_tr, total_shift_np)
            else:
                h_adj_tr = h3_tr
            h_tr_pad[:n_tr] = h_adj_tr

            need_loo = (not is_last) or bool(return_loo)
            theta_hat_j, R_blk_pad = _gpu_prepare_fisher_blocks(
                F_tr_j, jnp.asarray(h_tr_pad), off_tr_j, floor_3_j,
                jnp.asarray(rob_w_pad), c_noise_3_j, geom_tr_pad["valid"],
            )
            wb_res = None
            if cached_gpu is not None:
                L0, d0, L1, d1, L2, d2, q0_vec, R_diag_0 = cached_gpu
                wb_res = _gpu_solve_coupled_woodbury(
                    L0, d0, L1, d1, L2, d2, q0_vec, R_diag_0,
                    geom_tr_pad, geom_te_pad, p_shape_j, p_size_j, k_base,
                    theta_hat_j, R_blk_pad, cov_idx_j,
                    compute_cov=is_last, compute_loo=need_loo,
                )
            if wb_res is not None:
                pred_mean_pad, pred_cov_pad, loo_res_pad, loo_cov_pad = wb_res
            else:
                L0, d0 = _gpu_factor_component(
                    geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"],
                    geom_tr_pad["ccd"], geom_tr_pad["valid"], p_shape_j, k_base, R_blk_pad[:, 0, 0],
                )
                L1, d1 = _gpu_factor_component(
                    geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"],
                    geom_tr_pad["ccd"], geom_tr_pad["valid"], p_shape_j, k_base, R_blk_pad[:, 1, 1],
                )
                L2, d2 = _gpu_factor_component(
                    geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"],
                    geom_tr_pad["ccd"], geom_tr_pad["valid"], p_size_j, k_base, R_blk_pad[:, 2, 2],
                )
                R_off = R_blk_pad.at[:, jnp.arange(3), jnp.arange(3)].set(0.0)
                alpha = _gpu_coupled_pcg_no_k(L0, d0, L1, d1, L2, d2, R_off, theta_hat_j)
                if is_last:
                    pred_mean_pad = _gpu_pred_mean_chunked(
                        geom_te_pad["poly"], geom_te_pad["modes"], geom_te_pad["xy"],
                        geom_te_pad["ccd"], geom_te_pad["valid"],
                        geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"],
                        geom_tr_pad["ccd"], geom_tr_pad["valid"],
                        p_shape_j, p_size_j, k_base, alpha,
                    )
                    pred_cov_pad = _gpu_pred_cov_sub(
                        geom_te_pad["poly"][cov_idx_j], geom_te_pad["modes"][cov_idx_j],
                        geom_te_pad["xy"][cov_idx_j], geom_te_pad["ccd"][cov_idx_j],
                        geom_te_pad["valid"][cov_idx_j],
                        geom_tr_pad["poly"], geom_tr_pad["modes"], geom_tr_pad["xy"],
                        geom_tr_pad["ccd"], geom_tr_pad["valid"],
                        p_shape_j, p_size_j, k_base, L0, d0, L1, d1, L2, d2,
                    )
                else:
                    pred_mean_pad = jnp.zeros((n_te_pad, 3), dtype=jnp.float64)
                    pred_cov_pad = jnp.zeros((n_cov_pad, 3, 3), dtype=jnp.float64)
                if need_loo:
                    q0_vec = jnp.stack([
                        _gpu_diag_inv_chunked(L0, d0),
                        _gpu_diag_inv_chunked(L1, d1),
                        _gpu_diag_inv_chunked(L2, d2),
                    ], axis=1)
                    loo_var_diag = jnp.maximum(
                        1.0 / jnp.maximum(q0_vec, 1e-12) - jnp.diagonal(R_blk_pad, axis1=1, axis2=2), 0.0
                    )
                    loo_cov_pad = jnp.einsum("nm,mj->nmj", loo_var_diag, jnp.eye(3, dtype=jnp.float64))
                    loo_res_pad = jnp.einsum("nij,nj->ni", R_blk_pad + loo_cov_pad, alpha)
                    if not is_last:
                        cached_gpu = (L0, d0, L1, d1, L2, d2, q0_vec, jnp.diagonal(R_blk_pad, axis1=1, axis2=2))
                else:
                    loo_res_pad = jnp.zeros((n_tr_pad, 3), dtype=jnp.float64)
                    loo_cov_pad = jnp.zeros((n_tr_pad, 3, 3), dtype=jnp.float64)

            if need_loo:
                loo_res = np.asarray(loo_res_pad)[:n_tr]
            if not is_last:
                loo_var_tot = np.asarray(loo_cov_pad)[:n_tr] + np.asarray(R_blk_pad)[:n_tr]
                loo_tot_inv, _ = safe_batch_inv(loo_var_tot, min_eig=1e-12)
                z2 = np.einsum("ni,nij,nj->n", loo_res, loo_tot_inv, loo_res)
                rob_w_tr = np.minimum(1.0, huber_z / np.sqrt(np.maximum(z2 / 3.0, 1e-12))) * chi2_w_tr
                rob_w_pad[:n_tr] = rob_w_tr

                if use_brighter_fatter:
                    res_t = loo_res[:, 2] + x_bf_tr * bf_slopes_3[2]
                    w_t = np.where(bf_fit_mask, rob_w_tr / (c_noise_t * fv_t_tr + floor_t**2), 0.0)
                    bf_slopes_3 = _fit_bf_size_slope(x_bf_tr, res_t, w_t, use_chrom)
                if use_added_off:
                    w_t_all = rob_w_tr / (c_noise_t * fv_t_tr + floor_t**2)
                    r_gold = float(
                        np.sum(w_t_all[single] * loo_res[single, 2])
                        / np.maximum(np.sum(w_t_all[single]), 1e-12)
                    )
                    prior_lam = 1.0 / (0.05**2)
                    for b_id in range(len(delta_bin)):
                        mb = (~single) & (off_bin_id == b_id)
                        if np.sum(mb) >= 3:
                            wb = float(np.sum(w_t_all[mb]))
                            rb = float(
                                np.sum(w_t_all[mb] * loo_res[mb, 2]) / np.maximum(wb, 1e-12)
                            )
                            delta_bin[b_id] = (
                                wb * (delta_bin[b_id] + rb - r_gold)
                            ) / (wb + prior_lam)

        pred_mean_out = np.asarray(pred_mean_pad)[:n_te]
        pred_cov_out = np.asarray(pred_cov_pad)[:n_cov]
        R_blk_tr = np.asarray(R_blk_pad)[:n_tr]
        loo_cov_tr = np.asarray(loo_cov_pad)[:n_tr]

    y_tr_final = np.einsum("nij,nj->ni", F3_inv_tr, h_adj_tr) + base_theta_tr
    if return_loo:
        Q_inv = R_blk_tr + loo_cov_tr
        alpha_tr = np.linalg.solve(Q_inv, loo_res[..., None])[..., 0]
        loo_shift = -np.einsum("nij,nj->ni", loo_cov_tr, alpha_tr)
    else:
        loo_shift = np.zeros((n_tr, 3), dtype=np.float64)

    return dict(
        pred_mean=pred_mean_out,
        pred_cov=pred_cov_out,
        loo_resid=loo_res,
        loo_psf_cov=loo_cov_tr,
        loo_shift=loo_shift,
        y_tr=y_tr_final,
        R_blocks=R_blk_tr,
        rob_w_tr=rob_w_tr,
        bf_slopes_3=bf_slopes_3,
        added_size_offsets=delta_bin.copy(),
        eb_noise=dict(c_noise_g=c_noise_g, floor_g=floor_g, c_noise_t=c_noise_t, floor_t=floor_t),
        hyper=dict(
            shape=p_shape.tolist(),
            size=p_size.tolist(),
            p_shape=p_shape,
            p_size=p_size,
            c_noise_g=c_noise_g,
            floor_g=floor_g,
            c_noise_t=c_noise_t,
            floor_t=floor_t,
        ),
    )
