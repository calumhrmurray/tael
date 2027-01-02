"""DIFFERENTIABLE JAX PSF RENDERING, LIE DERIVATIVES, AND ADAPTIVE MOMENTS.

Provides bucket-padded, GPU/CPU-vectorized PSF rendering and moment primitives:
- Boundary-safe separable Lanczos-a native-pixel resampling (dense JAX on GPU
  and banded Numba on CPU),
- Precomputed per-exposure 1D Lanczos operators reused across passes,
- Exact 1D separable spectral differentiation for Lie derivatives
  ``dS/d(dx, dy, g1, g2, ln T)`` (zero 2D FFT padding overhead),
- Vectorized Hirata-Seljak adaptive moments with convergence early-exit and
  peak-outward Gaussian recurrence on CPU,
- Jacobi-preconditioned matrix-free Conjugate Gradient oversampled image solver,
- Strict QR orthogonalization against the 6 affine/centroid/flux base modes.
"""

from dataclasses import dataclass
import functools
import math
import os
from typing import Optional

from tael import _runtime

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_runtime.configure_xla_gpu()

import jax
import jax.numpy as jnp
import numpy as np
from numba import njit, prange

jax.config.update("jax_enable_x64", True)

N_CCDS_FULL = 40
STAR_BUCKETS = (512, 1024, 1536, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 4096, 5120, 6144, 8192)
CCD_STAR_BUCKETS = (48, 80, 112, 160, 224, 320)
_GPU_STAR_CHUNK = 256


def on_cpu(x=None) -> bool:
    """Return True when executing concretely on CPU (never True under JAX tracing)."""
    if x is not None:
        if isinstance(x, jax.core.Tracer):
            return False
        if hasattr(x, "devices"):
            devs = x.devices()
            if devs:
                return next(iter(devs)).platform == "cpu"
    return next(iter(jnp.empty(0).devices())).platform == "cpu"


def next_bucket(n: int, buckets: tuple = STAR_BUCKETS) -> int:
    """Return the smallest shape bucket >= ``n`` to eliminate per-exposure XLA recompiles."""
    for b in buckets:
        if n <= b:
            return b
    return int(((n + 255) // 256) * 256)


@dataclass(frozen=True)
class BandedLanczos1D:
    """Compact banded 1D Lanczos-a operator storing only the <= 2*a active taps per row."""

    w: np.ndarray     # (N, n_native, bw) float64
    i0: np.ndarray    # (N, n_native) int32
    n_model: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.w.shape[0]), int(self.w.shape[1]), int(self.n_model))


def _lanczos_kernel(x: jnp.ndarray, a: int) -> jnp.ndarray:
    """Lanczos-a kernel with support |x| < a."""
    return jnp.where(jnp.abs(x) < a, jnp.sinc(x) * jnp.sinc(x / a), 0.0)


def _resample_matrix_1d(
    n_model: int,
    n_native: int,
    sampling: float,
    offset: jnp.ndarray,
    a: int = 3,
) -> jnp.ndarray:
    """1D separable Lanczos-a resampling matrix ``(n_native, n_model)``.

    Guards normalization against negative out-of-bounds side-lobe sums when a
    native coordinate falls outside ``[0, n_model - 1]``.
    """
    native = jnp.arange(n_native, dtype=jnp.float64) - (n_native // 2) - offset
    model_pos = (n_model // 2) + native / sampling
    idx = jnp.arange(n_model, dtype=jnp.float64)
    w = _lanczos_kernel(model_pos[:, None] - idx[None, :], a=a)
    s = jnp.sum(w, axis=1, keepdims=True)
    return jnp.where(s > 0.5, w / jnp.maximum(s, 0.5), w)


def precompute_lanczos_1d_banded(
    offsets: np.ndarray,
    n_model: int,
    n_native: int,
    sampling: float,
    a: int = 3,
) -> tuple[BandedLanczos1D, BandedLanczos1D]:
    """Precompute compact banded 1D Lanczos-a operators via chunked vectorized NumPy."""
    off = np.ascontiguousarray(offsets, dtype=np.float64)
    N = off.shape[0]
    n_mod = int(n_model)
    n_nat = int(n_native)
    a_i = int(a)
    bw = min(2 * a_i, n_mod)
    inv_s = 1.0 / float(sampling)
    half_m = n_mod // 2
    half_n = n_nat // 2
    j_rel = np.arange(n_nat, dtype=np.float64) - half_n
    taps = np.arange(bw, dtype=np.float64)
    max_m0 = max(n_mod - bw, 0)

    def _build_axis(off_1d):
        w_out = np.empty((N, n_nat, bw), dtype=np.float64)
        i0_out = np.empty((N, n_nat), dtype=np.int32)
        chunk = 1024
        for s0 in range(0, N, chunk):
            s1 = min(s0 + chunk, N)
            pos = half_m + (j_rel[None, :] - off_1d[s0:s1, None]) * inv_s
            m0 = np.clip(np.floor(pos - a_i).astype(np.int32) + 1, 0, max_m0)
            x = pos[:, :, None] - (m0[:, :, None] + taps[None, None, :])
            w = np.where(np.abs(x) < a_i, np.sinc(x) * np.sinc(x / a_i), 0.0)
            s = np.sum(w, axis=2, keepdims=True)
            w_out[s0:s1] = np.where(s > 0.5, w / np.maximum(s, 0.5), w)
            i0_out[s0:s1] = m0
        return BandedLanczos1D(w_out, i0_out, n_mod)

    return _build_axis(off[:, 0]), _build_axis(off[:, 1])


@_runtime.gpu_jit(static_argnums=(1, 2, 3, 4))
def precompute_lanczos_1d(
    offsets: jnp.ndarray,
    n_model: int,
    n_native: int,
    sampling: float,
    a: int = 3,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Precompute separable 1D Lanczos-a matrices ``(kx, ky)`` for ``(N, 2)`` offsets."""
    kx = jax.vmap(lambda dx: _resample_matrix_1d(n_model, n_native, sampling, dx, a=a))(offsets[:, 0])
    ky = jax.vmap(lambda dy: _resample_matrix_1d(n_model, n_native, sampling, dy, a=a))(offsets[:, 1])
    return kx, ky


@_runtime.gpu_jit(static_argnums=(2, 3, 4))
def render_lanczos_batch(
    psfs: jnp.ndarray,
    offsets: jnp.ndarray,
    sampling: float,
    n_native: int,
    a: int = 3,
) -> jnp.ndarray:
    """Resample ``(N, n_model, n_model)`` model stamps to native ``(N, n_native, n_native)``.

    With ``a=3`` and ``n_native = int(n_model * sampling) | 1``, matches
    :func:`tael.evaluate.native_psf_stamps`
    to machine precision.
    """
    n_model = psfs.shape[-1]

    def _one(psf, off):
        kx = _resample_matrix_1d(n_model, n_native, sampling, off[0], a=a)
        ky = _resample_matrix_1d(n_model, n_native, sampling, off[1], a=a)
        return ky @ psf @ kx.T

    return jax.vmap(_one)(psfs, offsets)


def precompute_lanczos_1d_dense_cpu(
    offsets: np.ndarray,
    n_model: int,
    n_native: int,
    sampling: float,
    a: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute dense ``(N, n_native, n_model)`` 1D Lanczos-a matrices on CPU in parallel,
    evaluating ``sinc`` only on the <= 2*a active taps."""
    off = np.ascontiguousarray(offsets, dtype=np.float64)
    N = off.shape[0]
    n_mod = int(n_model)
    n_nat = int(n_native)
    a_i = int(a)
    bw = min(2 * a_i, n_mod)
    inv_s = 1.0 / float(sampling)
    half_m = n_mod // 2
    half_n = n_nat // 2
    j_rel = np.arange(n_nat, dtype=np.float64) - half_n
    taps = np.arange(bw, dtype=np.int32)
    max_m0 = max(n_mod - bw, 0)

    kx = np.zeros((N, n_nat, n_mod), dtype=np.float64)
    ky = np.zeros((N, n_nat, n_mod), dtype=np.float64)
    chunk = 512
    ranges = [(s0, min(s0 + chunk, N)) for s0 in range(0, N, chunk)]

    def _fill(rng):
        s0, s1 = rng
        for axis, dst in ((0, kx), (1, ky)):
            pos = half_m + (j_rel[None, :] - off[s0:s1, axis : axis + 1]) * inv_s
            m0 = np.clip(np.floor(pos - a_i).astype(np.int32) + 1, 0, max_m0)
            cols = m0[:, :, None] + taps[None, None, :]
            x = pos[:, :, None] - cols
            w = np.where(np.abs(x) < a_i, np.sinc(x) * np.sinc(x / a_i), 0.0)
            s = np.sum(w, axis=2, keepdims=True)
            w = np.where(s > 0.5, w / np.maximum(s, 0.5), w)
            np.put_along_axis(dst[s0:s1], cols, w, axis=2)

    _runtime.map_threads(_fill, ranges)
    return kx, ky


def _expand_banded_slice(b: BandedLanczos1D, idx, row_slice=None) -> np.ndarray:
    """Expand a subset of a ``BandedLanczos1D`` into a dense ``(K, n_nat, n_mod)`` array."""
    w = b.w[idx] if row_slice is None else b.w[idx, row_slice, :]
    i0 = b.i0[idx] if row_slice is None else b.i0[idx, row_slice]
    K, n_nat, bw = w.shape
    out = np.zeros((K, n_nat, b.n_model), dtype=np.float64)
    cols = i0[:, :, None] + np.arange(bw, dtype=np.int32)[None, None, :]
    np.put_along_axis(out, cols, w, axis=2)
    return out


def _dense_slice(k, idx, row_slice=None) -> np.ndarray:
    if isinstance(k, BandedLanczos1D):
        return _expand_banded_slice(k, idx, row_slice)
    arr = np.asarray(k, dtype=np.float64)
    return arr[idx] if row_slice is None else arr[idx, row_slice, :]


def _render_cpu_chunked(mode: int, kx, ky, *, stamp_mod=None, L_glob=None, d3_glob=None, ccd=None, psi=None, delta3=None):
    """Multi-threaded chunked OpenBLAS separable Lanczos-a renderer (zero Numba compile)."""
    N, n_nat, _ = kx.shape
    out = np.empty((N, n_nat, n_nat), dtype=np.float64)
    chunk = 256
    ranges = [(s0, min(s0 + chunk, N)) for s0 in range(0, N, chunk)]
    if mode == 0:
        st = np.ascontiguousarray(stamp_mod, dtype=np.float64)

        def _do0(rng):
            s0, s1 = rng
            sl = slice(s0, s1)
            kxb = _dense_slice(kx, sl)
            kyb = _dense_slice(ky, sl)
            out[sl] = np.matmul(np.matmul(kyb, st), kxb.swapaxes(-1, -2))

        _runtime.map_threads(_do0, ranges)
        return out

    L_flat = np.ascontiguousarray(L_glob, dtype=np.float64).reshape(L_glob.shape[0], 6, -1)
    n_mod = L_glob.shape[2]
    d3_flat = (
        np.ascontiguousarray(d3_glob, dtype=np.float64).reshape(d3_glob.shape[0], 3, -1)
        if mode == 2
        else None
    )

    def _do12(rng):
        s0, s1 = rng
        sl = slice(s0, s1)
        kxb = _dense_slice(kx, sl)
        kyb = _dense_slice(ky, sl)
        cb = ccd[sl]
        pb = psi[sl]
        M = np.einsum("km,kmp->kp", pb, L_flat[cb])
        if mode == 2:
            M = M + np.einsum("kj,kjp->kp", delta3[sl], d3_flat[cb])
        M = M.reshape(s1 - s0, n_mod, n_mod)
        out[sl] = np.matmul(np.matmul(kyb, M), kxb.swapaxes(-1, -2))

    _runtime.map_threads(_do12, ranges)
    return out


@_runtime.gpu_jit
def _render_single_stamp_jax(
    stamp_mod: jnp.ndarray,
    kx: jnp.ndarray,
    ky: jnp.ndarray,
) -> jnp.ndarray:
    N = kx.shape[0]
    n_nat, n_mod = kx.shape[1], kx.shape[2]
    if N == 1:
        return (ky[0] @ stamp_mod @ kx[0].T)[None]
    t1 = (ky.reshape(N * n_nat, n_mod) @ stamp_mod).reshape(N, n_nat, n_mod)
    return jnp.matmul(t1, jnp.swapaxes(kx, -2, -1))


def render_single_stamp_with_mats(
    stamp_mod: jnp.ndarray,
    kx,
    ky,
) -> jnp.ndarray:
    """Render one ``(n_mod, n_mod)`` model stamp at all N precomputed ``(kx, ky)`` offsets."""
    if isinstance(kx, (BandedLanczos1D, np.ndarray)) or (on_cpu(stamp_mod) and on_cpu(kx)):
        return jnp.asarray(_render_cpu_chunked(0, kx, ky, stamp_mod=np.asarray(stamp_mod, dtype=np.float64)))
    if kx.shape[0] == 1 and not isinstance(stamp_mod, jax.core.Tracer):
        st = np.asarray(stamp_mod, dtype=np.float64)
        kx0 = np.asarray(kx[0], dtype=np.float64)
        ky0 = np.asarray(ky[0], dtype=np.float64)
        return jnp.asarray((ky0 @ st @ kx0.T)[None])
    return _render_single_stamp_jax(stamp_mod, kx, ky)


def centered_real_dft_matrix(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthonormal centered real DFT matrix ``Q`` (n x n) for odd ``n``.

    For any real 2D symmetric Fourier multiplier ``M(ky, kx) = M(-ky, kx) = M(ky, -kx)``,
    ``Q.T @ ((Q @ X @ Q.T) * M_real) @ Q`` equals ``irfft2(rfft2(X) * M)`` to machine
    precision, and 90-degree rotation parity is given by ``par`` (+1 even, -1 odd).
    """
    m = (n - 1) // 2
    j = np.arange(n, dtype=np.float64) - m
    Q = np.empty((n, n), dtype=np.float64)
    freq = np.empty(n, dtype=np.int64)
    par = np.ones(n, dtype=np.float64)
    Q[0, :] = 1.0 / math.sqrt(n)
    freq[0] = 0
    scale = math.sqrt(2.0 / n)
    for k in range(1, m + 1):
        ang = 2.0 * math.pi * k * j / n
        Q[2 * k - 1, :] = scale * np.cos(ang)
        Q[2 * k, :] = scale * np.sin(ang)
        freq[2 * k - 1] = k
        freq[2 * k] = k
        par[2 * k] = -1.0
    return Q, freq, par


@_runtime.gpu_jit
def _resample_basis_zero_offset_jax(
    L_glob_40: jnp.ndarray,
    kx_zero: jnp.ndarray,
    ky_zero: jnp.ndarray,
) -> jnp.ndarray:
    return jnp.einsum("ij,cmjk,lk->cmil", ky_zero[0], L_glob_40, kx_zero[0])


def resample_basis_zero_offset(
    L_glob_40: jnp.ndarray,
    kx_zero: jnp.ndarray,
    ky_zero: jnp.ndarray,
) -> jnp.ndarray:
    """Resample the (N_ccd, 6, n_mod, n_mod) model basis stamps once at zero offset."""
    if not isinstance(L_glob_40, jax.core.Tracer) and on_cpu(L_glob_40):
        L_np = np.asarray(L_glob_40, dtype=np.float64)
        ky0 = np.asarray(ky_zero[0], dtype=np.float64)
        kx0T = np.asarray(kx_zero[0], dtype=np.float64).T
        return jnp.asarray(np.matmul(np.matmul(ky0, L_np), kx0T))
    return _resample_basis_zero_offset_jax(L_glob_40, kx_zero, ky_zero)


@_runtime.gpu_jit
def _render_ccd_basis_jax(
    L_glob_40: jnp.ndarray,
    ccd_idx: jnp.ndarray,
    psi: jnp.ndarray,
    kx: jnp.ndarray,
    ky: jnp.ndarray,
) -> jnp.ndarray:
    N = ccd_idx.shape[0]
    n_nat, n_mod = kx.shape[1], kx.shape[2]
    chunk = _GPU_STAR_CHUNK
    if N % chunk != 0 or N <= chunk:
        def _one(c, p, kxi, kyi):
            stamp_mod = jnp.einsum("m,mij->ij", p, L_glob_40[c])
            return kyi @ stamp_mod @ kxi.T
        return jax.vmap(_one)(ccd_idx, psi, kx, ky)

    n_chunks = N // chunk
    out0 = jnp.empty((N, n_nat, n_nat), dtype=jnp.float64)

    def _body(ci, acc):
        s = ci * chunk
        c_b = jax.lax.dynamic_slice(ccd_idx, (s,), (chunk,))
        p_b = jax.lax.dynamic_slice(psi, (s, 0), (chunk, 6))
        kx_b = jax.lax.dynamic_slice(kx, (s, 0, 0), (chunk, n_nat, n_mod))
        ky_b = jax.lax.dynamic_slice(ky, (s, 0, 0), (chunk, n_nat, n_mod))
        M = jnp.einsum("km,kmij->kij", p_b, L_glob_40[c_b])
        st = jnp.matmul(jnp.matmul(ky_b, M), jnp.swapaxes(kx_b, -2, -1))
        return jax.lax.dynamic_update_slice(acc, st, (s, 0, 0))

    return jax.lax.fori_loop(0, n_chunks, _body, out0)


def render_ccd_basis_with_mats(
    L_glob_40: jnp.ndarray,
    ccd_idx: jnp.ndarray,
    psi: jnp.ndarray,
    kx,
    ky,
) -> jnp.ndarray:
    """Render multi-CCD Legendre basis ``(n_ccds, 6, n_mod, n_mod)`` using precomputed ``(kx, ky)``."""
    if isinstance(kx, (BandedLanczos1D, np.ndarray)) or (on_cpu(L_glob_40) and on_cpu(kx)):
        return jnp.asarray(
            _render_cpu_chunked(
                1, kx, ky,
                L_glob=np.asarray(L_glob_40, dtype=np.float64),
                ccd=np.asarray(ccd_idx, dtype=np.int32),
                psi=np.asarray(psi, dtype=np.float64),
            )
        )
    return _render_ccd_basis_jax(L_glob_40, ccd_idx, psi, kx, ky)


@_runtime.gpu_jit
def _render_stage2_jax(
    L_glob_40: jnp.ndarray,
    d3_40: jnp.ndarray,
    ccd_idx: jnp.ndarray,
    psi: jnp.ndarray,
    delta3: jnp.ndarray,
    kx: jnp.ndarray,
    ky: jnp.ndarray,
) -> jnp.ndarray:
    N = ccd_idx.shape[0]
    n_nat, n_mod = kx.shape[1], kx.shape[2]
    chunk = _GPU_STAR_CHUNK
    if N % chunk != 0 or N <= chunk:
        def _one(c, p, d3, kxi, kyi):
            stamp_mod = jnp.einsum("m,mij->ij", p, L_glob_40[c]) + jnp.einsum("k,kij->ij", d3, d3_40[c])
            return kyi @ stamp_mod @ kxi.T
        return jax.vmap(_one)(ccd_idx, psi, delta3, kx, ky)

    n_chunks = N // chunk
    out0 = jnp.empty((N, n_nat, n_nat), dtype=jnp.float64)

    def _body(ci, acc):
        s = ci * chunk
        c_b = jax.lax.dynamic_slice(ccd_idx, (s,), (chunk,))
        p_b = jax.lax.dynamic_slice(psi, (s, 0), (chunk, 6))
        d_b = jax.lax.dynamic_slice(delta3, (s, 0), (chunk, 3))
        kx_b = jax.lax.dynamic_slice(kx, (s, 0, 0), (chunk, n_nat, n_mod))
        ky_b = jax.lax.dynamic_slice(ky, (s, 0, 0), (chunk, n_nat, n_mod))
        M = jnp.einsum("km,kmij->kij", p_b, L_glob_40[c_b]) + jnp.einsum("kj,kjmn->kmn", d_b, d3_40[c_b])
        st = jnp.matmul(jnp.matmul(ky_b, M), jnp.swapaxes(kx_b, -2, -1))
        return jax.lax.dynamic_update_slice(acc, st, (s, 0, 0))

    return jax.lax.fori_loop(0, n_chunks, _body, out0)


def render_stage2_with_mats(
    L_glob_40: jnp.ndarray,
    d3_40: jnp.ndarray,
    ccd_idx: jnp.ndarray,
    psi: jnp.ndarray,
    delta3: jnp.ndarray,
    kx,
    ky,
) -> jnp.ndarray:
    """Render Stage-1 multi-CCD basis plus Stage-2 ``delta3`` Lie perturbation via precomputed ``(kx, ky)``."""
    if isinstance(kx, (BandedLanczos1D, np.ndarray)) or (on_cpu(L_glob_40) and on_cpu(kx)):
        return jnp.asarray(
            _render_cpu_chunked(
                2, kx, ky,
                L_glob=np.asarray(L_glob_40, dtype=np.float64),
                d3_glob=np.asarray(d3_40, dtype=np.float64),
                ccd=np.asarray(ccd_idx, dtype=np.int32),
                psi=np.asarray(psi, dtype=np.float64),
                delta3=np.asarray(delta3, dtype=np.float64),
            )
        )
    return _render_stage2_jax(L_glob_40, d3_40, ccd_idx, psi, delta3, kx, ky)


@_runtime.gpu_jit(static_argnums=(1,))
def fourier_shift_2d(stamps: jnp.ndarray, pad: int = 16, offsets: jnp.ndarray = None) -> jnp.ndarray:
    """Shift ``(..., H, W)`` stamps by ``offsets`` ``(..., 2)`` = ``(dx, dy)`` via zero-padded FFT."""
    H, W = stamps.shape[-2], stamps.shape[-1]
    Hp, Wp = H + 2 * pad, W + 2 * pad
    padded = jnp.pad(
        stamps,
        [(0, 0)] * (stamps.ndim - 2) + [(pad, pad), (pad, pad)],
    )
    F = jnp.fft.rfft2(padded, axes=(-2, -1))
    ky = jnp.fft.fftfreq(Hp)[:, None]
    kx = jnp.fft.rfftfreq(Wp)[None, :]
    dx = offsets[..., 0][..., None, None]
    dy = offsets[..., 1][..., None, None]
    phase = jnp.exp(-2j * jnp.pi * (kx * dx + ky * dy))
    shifted = jnp.fft.irfft2(F * phase, s=(Hp, Wp), axes=(-2, -1))
    return shifted[..., pad : pad + H, pad : pad + W]


@functools.lru_cache(maxsize=64)
def spectral_diff_matrix_1d(n: int, pad: int = 16) -> np.ndarray:
    """Exact 1D spectral differentiation matrix matching zero-padded ``rfft``/``irfft``."""
    n_pad = int(n) + 2 * int(pad)
    eye = np.zeros((n, n_pad), dtype=np.float64)
    idx = np.arange(n)
    eye[idx, pad + idx] = 1.0
    k = np.fft.rfftfreq(n_pad)
    F = np.fft.rfft(eye, axis=-1)
    D = np.fft.irfft(2j * np.pi * k[None, :] * F, n=n_pad, axis=-1)[:, pad : pad + n]
    return np.ascontiguousarray(D.T)


@_runtime.gpu_jit(static_argnums=(2,))
def _stamp_lie_derivatives_jax(
    stamps: jnp.ndarray,
    offsets: jnp.ndarray,
    pad: int = 16,
):
    H, W = stamps.shape[-2], stamps.shape[-1]
    DxT = jnp.asarray(spectral_diff_matrix_1d(W, pad).T)
    Dy = jnp.asarray(spectral_diff_matrix_1d(H, pad))
    dS_dx = jnp.matmul(stamps, DxT)
    dS_dy = jnp.matmul(Dy, stamps)

    yy = jnp.arange(H, dtype=jnp.float64) - (H // 2)
    xx = jnp.arange(W, dtype=jnp.float64) - (W // 2)
    dx = offsets[..., 0][..., None, None]
    dy = offsets[..., 1][..., None, None]
    x = xx[None, :] - dx
    y = yy[:, None] - dy

    dS_ddx = -dS_dx
    dS_ddy = -dS_dy
    dS_dg1 = -x * dS_dx + y * dS_dy
    dS_dg2 = -y * dS_dx - x * dS_dy
    dS_dlnT = -stamps - 0.5 * (x * dS_dx + y * dS_dy)
    return dS_ddx, dS_ddy, dS_dg1, dS_dg2, dS_dlnT


def stamp_lie_derivatives(
    stamps: jnp.ndarray,
    offsets: jnp.ndarray,
    pad: int = 16,
):
    """Exact Lie derivatives ``(dS/ddx, dS/ddy, dS/dg1, dS/dg2, dS/dlnT)`` of stamps
    centred at ``(W//2 + dx, H//2 + dy)``, matching GalSim reduced shear ``(g1, g2)``
    and flux-preserving dilation ``T -> T * exp(dlnT)``.
    """
    if not isinstance(stamps, jax.core.Tracer) and not isinstance(offsets, jax.core.Tracer) and on_cpu(stamps):
        st_np = np.asarray(stamps, dtype=np.float64)
        off_np = np.asarray(offsets, dtype=np.float64)
        H, W = st_np.shape[-2], st_np.shape[-1]
        DxT = np.ascontiguousarray(spectral_diff_matrix_1d(W, int(pad)).T)
        Dy = spectral_diff_matrix_1d(H, int(pad))
        dS_dx = np.matmul(st_np, DxT)
        dS_dy = np.matmul(Dy, st_np)
        yy = np.arange(H, dtype=np.float64) - (H // 2)
        xx = np.arange(W, dtype=np.float64) - (W // 2)
        dx = off_np[..., 0][..., None, None]
        dy = off_np[..., 1][..., None, None]
        x = xx[None, :] - dx
        y = yy[:, None] - dy
        return (
            jnp.asarray(-dS_dx),
            jnp.asarray(-dS_dy),
            jnp.asarray(-x * dS_dx + y * dS_dy),
            jnp.asarray(-y * dS_dx - x * dS_dy),
            jnp.asarray(-st_np - 0.5 * (x * dS_dx + y * dS_dy)),
        )
    return _stamp_lie_derivatives_jax(stamps, offsets, int(pad))


def model_basis_derivatives(stamp_model: jnp.ndarray, pad: int = 16) -> jnp.ndarray:
    """Return ``(..., 3, n, n)`` derivatives ``(dS/dg1, dS/dg2, dS/d(ln T))`` of centred model stamp(s)."""
    _, _, dg1, dg2, dlnT = stamp_lie_derivatives(
        stamp_model, jnp.zeros((2,), dtype=jnp.float64), pad=pad
    )
    return jnp.stack([dg1, dg2, dlnT], axis=-3)


@njit(cache=True)
def _moments_one_stamp_nb(st, n_iter):
    """Exact Hirata-Seljak adaptive moments for one 2D stamp using bounding-box
    peak-outward Gaussian recurrence (zero inner-loop exp calls, exact to < 1e-14)."""
    H, W = st.shape
    hy = H // 2
    hx = W // 2
    a0 = 0.0
    sx0 = 0.0
    sy0 = 0.0
    iy0_lo = hy - 5 if hy - 5 > 0 else 0
    iy0_hi = hy + 5 if hy + 5 < H - 1 else H - 1
    ix0_lo = hx - 5 if hx - 5 > 0 else 0
    ix0_hi = hx + 5 if hx + 5 < W - 1 else W - 1
    for iy in range(iy0_lo, iy0_hi + 1):
        y = iy - hy
        y2 = y * y
        for ix in range(ix0_lo, ix0_hi + 1):
            x = ix - hx
            if x * x + y2 < 36.0:
                v = st[iy, ix]
                if v > 0.0:
                    a0 += v
                    sx0 += v * x
                    sy0 += v * y
    if a0 < 1e-12:
        a0 = 1e-12
    mx = sx0 / a0
    my = sy0 / a0
    s2 = 0.0
    for iy in range(iy0_lo, iy0_hi + 1):
        y = iy - hy
        y2 = y * y
        dy0 = y - my
        dy02 = dy0 * dy0
        for ix in range(ix0_lo, ix0_hi + 1):
            x = ix - hx
            if x * x + y2 < 36.0:
                v = st[iy, ix]
                if v > 0.0:
                    dx0 = x - mx
                    s2 += v * (dx0 * dx0 + dy02)
    sig2 = 0.5 * s2 / a0
    if sig2 < 0.5:
        sig2 = 0.5
    elif sig2 > 25.0:
        sig2 = 25.0
    mxx = sig2
    myy = sig2
    mxy = 0.0
    q_cut = 72.0

    for _ in range(n_iter):
        det = mxx * myy - mxy * mxy
        if det < 0.04:
            det = 0.04
        inv_det = 1.0 / det
        ixx = myy * inv_det
        iyy = mxx * inv_det
        ixy = -mxy * inv_det
        inv_ixx = 1.0 / ixx
        q_min_coef = iyy - ixy * ixy * inv_ixx
        if q_min_coef < 1e-12:
            q_min_coef = 1e-12
        dy_max = math.sqrt(q_cut / q_min_coef)
        iy_lo = int(math.ceil(hy + my - dy_max))
        if iy_lo < 0:
            iy_lo = 0
        iy_hi = int(math.floor(hy + my + dy_max))
        if iy_hi > H - 1:
            iy_hi = H - 1

        step2 = math.exp(-ixx)
        A = 0.0
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        for iy in range(iy_lo, iy_hi + 1):
            y = iy - hy
            dy = y - my
            q_min = q_min_coef * dy * dy
            if q_min >= q_cut:
                continue
            dx_peak = -ixy * inv_ixx * dy
            x_peak = mx + dx_peak
            dx_half = math.sqrt((q_cut - q_min) * inv_ixx)
            ix_lo = int(math.ceil(hx + x_peak - dx_half))
            if ix_lo < 0:
                ix_lo = 0
            ix_hi = int(math.floor(hx + x_peak + dx_half))
            if ix_hi > W - 1:
                ix_hi = W - 1
            if ix_lo > ix_hi:
                continue

            ix_mid = int(math.floor(hx + x_peak + 0.5))
            if ix_mid < ix_lo:
                ix_mid = ix_lo
            elif ix_mid > ix_hi:
                ix_mid = ix_hi

            dx_m = (ix_mid - hx) - mx
            q_m = ixx * dx_m * dx_m + 2.0 * ixy * dx_m * dy + iyy * dy * dy
            w_m = math.exp(-0.5 * (q_m if q_m < 80.0 else 80.0))

            xm = ix_mid - hx
            iw = st[iy, ix_mid] * w_m
            row_A = iw
            row_sx = iw * xm
            row_sxx = iw * xm * xm

            if ix_mid < ix_hi:
                u = math.exp(-ixx * (dx_m + 0.5) - ixy * dy)
                w = w_m
                for ix in range(ix_mid + 1, ix_hi + 1):
                    w *= u
                    u *= step2
                    x = ix - hx
                    iw = st[iy, ix] * w
                    row_A += iw
                    row_sx += iw * x
                    row_sxx += iw * x * x
            if ix_mid > ix_lo:
                u = math.exp(ixx * (dx_m - 0.5) + ixy * dy)
                w = w_m
                for ix in range(ix_mid - 1, ix_lo - 1, -1):
                    w *= u
                    u *= step2
                    x = ix - hx
                    iw = st[iy, ix] * w
                    row_A += iw
                    row_sx += iw * x
                    row_sxx += iw * x * x

            A += row_A
            sx += row_sx
            sy += row_A * y
            sxx += row_sxx
            syy += row_A * y * y
            sxy += row_sx * y

        if A < 1e-12:
            A = 1e-12
        inv_A = 1.0 / A
        mx_n = sx * inv_A
        if mx_n < -4.0:
            mx_n = -4.0
        elif mx_n > 4.0:
            mx_n = 4.0
        my_n = sy * inv_A
        if my_n < -4.0:
            my_n = -4.0
        elif my_n > 4.0:
            my_n = 4.0
        mxx_n = 2.0 * (sxx - 2.0 * mx_n * sx + mx_n * mx_n * A) * inv_A
        if mxx_n < 0.15:
            mxx_n = 0.15
        elif mxx_n > 100.0:
            mxx_n = 100.0
        myy_n = 2.0 * (syy - 2.0 * my_n * sy + my_n * my_n * A) * inv_A
        if myy_n < 0.15:
            myy_n = 0.15
        elif myy_n > 100.0:
            myy_n = 100.0
        mxy_raw = 2.0 * (sxy - mx_n * sy - my_n * sx + mx_n * my_n * A) * inv_A
        max_mxy = 0.95 * math.sqrt(mxx_n * myy_n)
        if mxy_raw < -max_mxy:
            mxy_n = -max_mxy
        elif mxy_raw > max_mxy:
            mxy_n = max_mxy
        else:
            mxy_n = mxy_raw
        diff = max(
            max(abs(mx_n - mx), abs(my_n - my)),
            max(abs(mxx_n - mxx), max(abs(myy_n - myy), abs(mxy_n - mxy))),
        )
        mx, my, mxx, myy, mxy = mx_n, my_n, mxx_n, myy_n, mxy_n
        if diff <= 1e-11:
            break

    det = mxx * myy - mxy * mxy
    if det < 1e-6:
        det = 1e-6
    T = 2.0 * math.sqrt(det)
    denom = mxx + myy + T
    if denom < 1e-12:
        denom = 1e-12
    return (mxx - myy) / denom, (2.0 * mxy) / denom, T


@njit(parallel=True, cache=True)
def _moments_batch_nb(stamps, L_nat, ccd, psi, use_basis, n_iter):
    """Unified parallel Hirata-Seljak adaptive moments for direct stamps or basis combinations."""
    N = ccd.shape[0] if use_basis else stamps.shape[0]
    g1_out = np.empty(N, dtype=np.float64)
    g2_out = np.empty(N, dtype=np.float64)
    T_out = np.empty(N, dtype=np.float64)
    if N == 0:
        return g1_out, g2_out, T_out
    n_blocks = 32 if N >= 32 else N
    if not use_basis:
        for blk in prange(n_blocks):
            s0 = (blk * N) // n_blocks
            s1 = ((blk + 1) * N) // n_blocks
            for n in range(s0, s1):
                g1, g2, T = _moments_one_stamp_nb(stamps[n], n_iter)
                g1_out[n] = g1
                g2_out[n] = g2
                T_out[n] = T
        return g1_out, g2_out, T_out

    H, W = L_nat.shape[2], L_nat.shape[3]
    for blk in prange(n_blocks):
        s0 = (blk * N) // n_blocks
        s1 = ((blk + 1) * N) // n_blocks
        st = np.empty((H, W), dtype=np.float64)
        for n in range(s0, s1):
            c = ccd[n]
            p0 = psi[n, 0]; p1 = psi[n, 1]; p2 = psi[n, 2]
            p3 = psi[n, 3]; p4 = psi[n, 4]; p5 = psi[n, 5]
            for iy in range(H):
                for ix in range(W):
                    st[iy, ix] = (
                        p0 * L_nat[c, 0, iy, ix] + p1 * L_nat[c, 1, iy, ix] + p2 * L_nat[c, 2, iy, ix]
                        + p3 * L_nat[c, 3, iy, ix] + p4 * L_nat[c, 4, iy, ix] + p5 * L_nat[c, 5, iy, ix]
                    )
            g1, g2, T = _moments_one_stamp_nb(st, n_iter)
            g1_out[n] = g1
            g2_out[n] = g2
            T_out[n] = T
    return g1_out, g2_out, T_out


_DUMMY_3D = np.empty((1, 1, 1), dtype=np.float64)
_DUMMY_4D = np.empty((1, 1, 1, 1), dtype=np.float64)
_DUMMY_I32 = np.empty(1, dtype=np.int32)
_DUMMY_PSI = np.empty((1, 6), dtype=np.float64)


def _writable_c(arr, dtype) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype)
    if a.flags.c_contiguous and a.flags.writeable:
        return a
    return np.array(a, dtype=dtype, order="C", copy=True)


def adaptive_moments_nb(stamps, n_iter=32):
    """Exact Numba Hirata-Seljak adaptive moments with convergence early-exit."""
    st = _writable_c(stamps, np.float64)
    return _moments_batch_nb(st, _DUMMY_4D, _DUMMY_I32, _DUMMY_PSI, False, int(n_iter))


def basis_moments_nb(L_nat, ccd, psi, n_iter=32):
    """Fused L1-cache-resident adaptive moments for linear combinations of ``L_nat``."""
    return _moments_batch_nb(
        _DUMMY_3D,
        _writable_c(L_nat, np.float64),
        _writable_c(ccd, np.int32),
        _writable_c(psi, np.float64),
        True,
        int(n_iter),
    )


@_runtime.gpu_jit
def _jax_adaptive_moments_impl(stamps: jnp.ndarray, n_iter: int):
    _, H, W = stamps.shape
    yy = jnp.arange(H, dtype=jnp.float64) - (H // 2)
    xx = jnp.arange(W, dtype=jnp.float64) - (W // 2)

    r2_mask = (xx[None, :] ** 2 + yy[:, None] ** 2) < 36.0
    w0 = jnp.maximum(stamps, 0.0) * r2_mask[None]
    cs0 = jnp.sum(w0, axis=1)
    rs0 = jnp.sum(w0, axis=2)
    a0 = jnp.maximum(jnp.sum(cs0, axis=1), 1e-12)
    mx0 = (cs0 @ xx) / a0
    my0 = (rs0 @ yy) / a0
    dx0 = xx[None, :] - mx0[:, None]
    dy0 = yy[None, :] - my0[:, None]
    sig2_0 = jnp.clip(
        0.5 * (jnp.sum(cs0 * dx0 * dx0, axis=1) + jnp.sum(rs0 * dy0 * dy0, axis=1)) / a0,
        0.5, 25.0,
    )
    init = (jnp.int32(0), mx0, my0, sig2_0, sig2_0, jnp.zeros_like(sig2_0), jnp.array(1.0))

    def _cond(state):
        return (state[0] < n_iter) & (state[6] > 1e-10)

    def _body(state):
        it, mx, my, mxx, myy, mxy, _ = state
        det = jnp.maximum(mxx * myy - mxy * mxy, 0.04)
        ixx = myy / det
        iyy = mxx / det
        ixy = -mxy / det
        dx = xx[None, :] - mx[:, None]
        dy = yy[None, :] - my[:, None]
        q = (
            (ixx[:, None] * dx * dx)[:, None, :]
            + (iyy[:, None] * dy * dy)[:, :, None]
            + (2.0 * ixy)[:, None, None] * dy[:, :, None] * dx[:, None, :]
        )
        IW = stamps * jnp.exp(-0.5 * jnp.minimum(q, 80.0))
        cs = jnp.sum(IW, axis=1)
        rs = jnp.sum(IW, axis=2)
        A = jnp.maximum(jnp.sum(cs, axis=1), 1e-12)
        mx_n = jnp.clip((cs @ xx) / A, -4.0, 4.0)
        my_n = jnp.clip((rs @ yy) / A, -4.0, 4.0)
        dx_n = xx[None, :] - mx_n[:, None]
        dy_n = yy[None, :] - my_n[:, None]
        mxx_n = jnp.clip(2.0 * jnp.sum(cs * dx_n * dx_n, axis=1) / A, 0.15, 100.0)
        myy_n = jnp.clip(2.0 * jnp.sum(rs * dy_n * dy_n, axis=1) / A, 0.15, 100.0)
        mxy_raw = 2.0 * jnp.einsum("nij,ni,nj->n", IW, dy_n, dx_n) / A
        max_mxy = 0.95 * jnp.sqrt(mxx_n * myy_n)
        mxy_n = jnp.clip(mxy_raw, -max_mxy, max_mxy)
        diff = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(mx_n - mx)), jnp.max(jnp.abs(my_n - my))),
            jnp.maximum(
                jnp.max(jnp.abs(mxx_n - mxx)),
                jnp.maximum(jnp.max(jnp.abs(myy_n - myy)), jnp.max(jnp.abs(mxy_n - mxy))),
            ),
        )
        return (it + 1, mx_n, my_n, mxx_n, myy_n, mxy_n, diff)

    _, _, _, mxx, myy, mxy, _ = jax.lax.while_loop(_cond, _body, init)
    det = jnp.maximum(mxx * myy - mxy * mxy, 1e-6)
    T = 2.0 * jnp.sqrt(det)
    denom = jnp.maximum(mxx + myy + T, 1e-12)
    g1 = (mxx - myy) / denom
    g2 = (2.0 * mxy) / denom
    return g1, g2, T


def jax_adaptive_moments(stamps: jnp.ndarray, n_iter: int = 32):
    """Vectorized Hirata-Seljak adaptive moments with convergence early-exit.

    Returns ``(g1, g2, T)`` where ``T = 2 * sigma_HSM^2`` in pixel^2 units and
    ``(g1, g2)`` is reduced shear, matching ``galsim.hsm.FindAdaptiveMom`` to
    < 1e-5 with zero failures.
    """
    if not isinstance(stamps, jax.core.Tracer) and (on_cpu(stamps) or stamps.shape[0] <= 128):
        st_np = np.ascontiguousarray(np.asarray(stamps, dtype=np.float64))
        g1, g2, T = adaptive_moments_nb(st_np, int(n_iter))
        return jnp.asarray(g1), jnp.asarray(g2), jnp.asarray(T)
    return _jax_adaptive_moments_impl(stamps, int(n_iter))


def biharmonic_edge_bc(x: jnp.ndarray) -> jnp.ndarray:
    """Biharmonic smoothness operator using edge-padded 2D Laplacian."""
    def _lap(P):
        up = jnp.pad(P[:-1, :], ((1, 0), (0, 0)), mode="edge")
        dn = jnp.pad(P[1:, :], ((0, 1), (0, 0)), mode="edge")
        lf = jnp.pad(P[:, :-1], ((0, 0), (1, 0)), mode="edge")
        rt = jnp.pad(P[:, 1:], ((0, 0), (0, 1)), mode="edge")
        return 4.0 * P - up - dn - lf - rt

    return _lap(_lap(x))


def _biharmonic_edge_bc_np(P: np.ndarray) -> np.ndarray:
    def _lap(A):
        p = np.pad(A, 1, mode="edge")
        return 4.0 * A - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]

    return _lap(_lap(P))


def _solve_p0_pcg_cpu(
    residuals, weights, scales, kx, ky, valid, lap_reg, outer_reg, sampling, maxiter, x_init
):
    """Multi-threaded chunked OpenBLAS Jacobi-PCG solver for the exposure-mean PSF (zero Numba)."""
    val_np = np.asarray(valid, dtype=np.float64)
    active = np.flatnonzero(val_np > 0.0)
    n_mod = int(kx.shape[-1])
    if len(active) == 0:
        return jnp.zeros((n_mod, n_mod), dtype=np.float64)

    res_np = np.asarray(residuals, dtype=np.float64)
    w_np = np.asarray(weights, dtype=np.float64)
    sc_np = np.asarray(scales, dtype=np.float64)[active]
    n_nat = res_np.shape[-1]
    r_box = min(20, n_nat // 2)
    c0, c1 = n_nat // 2 - r_box, n_nat // 2 + r_box + 1
    sl_c = slice(c0, c1)

    res_c = np.ascontiguousarray(res_np[active, c0:c1, c0:c1])
    w_v = np.ascontiguousarray(w_np[active, c0:c1, c0:c1] * val_np[active, None, None])
    eff_w = np.ascontiguousarray(w_v * (sc_np[:, None, None] ** 2))
    rhs_nat = np.ascontiguousarray(w_v * (sc_np[:, None, None] * res_c))

    # Pre-expand compact banded Lanczos for active stars once before CG iterations
    N_act = len(active)
    chunk = 256
    ranges = [(s0, min(s0 + chunk, N_act)) for s0 in range(0, N_act, chunk)]
    kx_a = np.empty((N_act, c1 - c0, n_mod), dtype=np.float64)
    ky_a = np.empty((N_act, c1 - c0, n_mod), dtype=np.float64)

    def _expand_chunk(rng):
        s0, s1 = rng
        idx_b = active[s0:s1]
        kx_a[s0:s1] = _dense_slice(kx, idx_b, sl_c)
        ky_a[s0:s1] = _dense_slice(ky, idx_b, sl_c)

    _runtime.map_threads(_expand_chunk, ranges)
    kx_aT = kx_a.swapaxes(-1, -2)
    ky_aT = ky_a.swapaxes(-1, -2)

    yy, xx = np.mgrid[:n_mod, :n_mod]
    rr_nat = np.hypot(xx - n_mod // 2, yy - n_mod // 2) * float(sampling)
    outer_w = np.where(rr_nat > 18.0, ((rr_nat - 18.0) / 5.0) ** 2, 0.0)

    info_scale = max(float(np.sum(eff_w)) / (n_nat * n_nat), 1.0)
    lam_lap = float(lap_reg) * info_scale
    lam_out = float(outer_reg) * info_scale
    reg_diag = lam_out * outer_w + 1e-8 * info_scale

    # Partition chunks across worker threads
    n_workers = min(_runtime.claimed(), len(ranges))
    worker_slices = [ranges[i::n_workers] for i in range(n_workers)]

    def _rhs_worker(sub_ranges):
        b_loc = np.zeros((n_mod, n_mod), dtype=np.float64)
        d_loc = np.zeros((n_mod, n_mod), dtype=np.float64)
        for s0, s1 in sub_ranges:
            kxb = kx_a[s0:s1]
            kybT = ky_aT[s0:s1]
            b_loc += np.sum(np.matmul(kybT, np.matmul(rhs_nat[s0:s1], kxb)), axis=0)
            d_loc += np.sum(np.matmul(kybT * kybT, np.matmul(eff_w[s0:s1], kxb * kxb)), axis=0)
        return b_loc, d_loc

    parts = _runtime.map_threads(_rhs_worker, worker_slices)
    b = sum(p[0] for p in parts)
    diag_data = sum(p[1] for p in parts)
    inv_diag = 1.0 / np.maximum(diag_data + 20.0 * lam_lap + reg_diag, 1e-18)

    def _matvec(P):
        def _mv_worker(sub_ranges):
            acc = np.zeros((n_mod, n_mod), dtype=np.float64)
            for s0, s1 in sub_ranges:
                t1 = np.matmul(ky_a[s0:s1], P)
                fwd = np.matmul(t1, kx_aT[s0:s1])
                t2 = np.matmul(eff_w[s0:s1] * fwd, kx_a[s0:s1])
                acc += np.sum(np.matmul(ky_aT[s0:s1], t2), axis=0)
            return acc

        adj = sum(_runtime.map_threads(_mv_worker, worker_slices))
        return adj + lam_lap * _biharmonic_edge_bc_np(P) + reg_diag * P

    b_norm2 = float(np.sum(b * b))
    tol2 = (1e-6 * 1e-6) * max(b_norm2, 1e-30)
    if x_init is not None:
        x = np.ascontiguousarray(np.asarray(x_init, dtype=np.float64)).copy()
        r = b - _matvec(x)
    else:
        x = np.zeros((n_mod, n_mod), dtype=np.float64)
        r = b.copy()
    z = inv_diag * r
    p = z.copy()
    rz = float(np.sum(r * z))
    for _ in range(int(maxiter)):
        if float(np.sum(r * r)) <= tol2:
            break
        Ap = _matvec(p)
        pAp = float(np.sum(p * Ap))
        if pAp <= 1e-30:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        if float(np.sum(r * r)) <= tol2:
            break
        z = inv_diag * r
        rz_n = float(np.sum(r * z))
        beta = rz_n / rz if rz > 1e-30 else 0.0
        p = z + beta * p
        rz = rz_n
    return jnp.asarray(x)


@_runtime.gpu_jit(static_argnums=(8,))
def _solve_p0_pcg_jax(
    residuals: jnp.ndarray,
    weights: jnp.ndarray,
    scales: jnp.ndarray,
    kx: jnp.ndarray,
    ky: jnp.ndarray,
    valid: jnp.ndarray,
    lap_reg: float,
    outer_reg: float,
    sampling: float,
    maxiter: int,
    x_init: jnp.ndarray,
    has_init: jnp.ndarray,
) -> jnp.ndarray:
    N, _, n_nat = residuals.shape
    n_mod = kx.shape[-1]
    r_box = min(20, n_nat // 2)
    c0, c1 = n_nat // 2 - r_box, n_nat // 2 + r_box + 1
    n_c = c1 - c0
    res_c = residuals[:, c0:c1, c0:c1]
    w_c = weights[:, c0:c1, c0:c1]
    kx_c = kx[:, c0:c1, :]
    ky_c = ky[:, c0:c1, :]

    yy, xx = jnp.mgrid[:n_mod, :n_mod]
    rr_nat = jnp.hypot(xx - n_mod // 2, yy - n_mod // 2) * sampling
    outer_w = jnp.where(rr_nat > 18.0, ((rr_nat - 18.0) / 5.0) ** 2, 0.0)

    w_v = w_c * valid[:, None, None]
    eff_w = w_v * (scales[:, None, None] ** 2)
    info_scale = jnp.maximum(jnp.sum(eff_w) / (n_nat * n_nat), 1.0)
    lam_lap = lap_reg * info_scale
    lam_out = outer_reg * info_scale
    reg_diag = lam_out * outer_w + 1e-8 * info_scale
    rhs_nat = w_v * scales[:, None, None] * res_c

    chunk = _GPU_STAR_CHUNK
    use_chunks = (N % chunk == 0) and (N > chunk)

    if use_chunks:
        n_chunks = N // chunk

        def _rhs_body(ci, carry):
            b_acc, d_acc = carry
            s = ci * chunk
            rn_b = jax.lax.dynamic_slice(rhs_nat, (s, 0, 0), (chunk, n_c, n_c))
            ew_b = jax.lax.dynamic_slice(eff_w, (s, 0, 0), (chunk, n_c, n_c))
            kx_b = jax.lax.dynamic_slice(kx_c, (s, 0, 0), (chunk, n_c, n_mod))
            ky_b = jax.lax.dynamic_slice(ky_c, (s, 0, 0), (chunk, n_c, n_mod))
            ky_2d = ky_b.reshape(chunk * n_c, n_mod)
            b_c = ky_2d.T @ jnp.matmul(rn_b, kx_b).reshape(chunk * n_c, n_mod)
            d_c = (ky_2d * ky_2d).T @ jnp.matmul(ew_b, kx_b * kx_b).reshape(chunk * n_c, n_mod)
            return b_acc + b_c, d_acc + d_c

        zeros_m = jnp.zeros((n_mod, n_mod), dtype=jnp.float64)
        b, diag_data = jax.lax.fori_loop(0, n_chunks, _rhs_body, (zeros_m, zeros_m))

        def _data_mv(P):
            def _mv_body(ci, acc):
                s = ci * chunk
                ew_b = jax.lax.dynamic_slice(eff_w, (s, 0, 0), (chunk, n_c, n_c))
                kx_b = jax.lax.dynamic_slice(kx_c, (s, 0, 0), (chunk, n_c, n_mod))
                ky_b = jax.lax.dynamic_slice(ky_c, (s, 0, 0), (chunk, n_c, n_mod))
                ky_2d = ky_b.reshape(chunk * n_c, n_mod)
                t1 = (ky_2d @ P).reshape(chunk, n_c, n_mod)
                fwd = jnp.matmul(t1, jnp.swapaxes(kx_b, -2, -1))
                t2 = jnp.matmul(ew_b * fwd, kx_b).reshape(chunk * n_c, n_mod)
                return acc + ky_2d.T @ t2

            return jax.lax.fori_loop(0, n_chunks, _mv_body, zeros_m)
    else:
        kx_cT = jnp.swapaxes(kx_c, -2, -1)
        ky_2d = ky_c.reshape(N * n_c, n_mod)
        b = ky_2d.T @ jnp.matmul(rhs_nat, kx_c).reshape(N * n_c, n_mod)
        diag_data = (ky_2d * ky_2d).T @ jnp.matmul(eff_w, kx_c * kx_c).reshape(N * n_c, n_mod)

        def _data_mv(P):
            t1 = (ky_2d @ P).reshape(N, n_c, n_mod)
            fwd = jnp.matmul(t1, kx_cT)
            t2 = jnp.matmul(eff_w * fwd, kx_c).reshape(N * n_c, n_mod)
            return ky_2d.T @ t2

    inv_diag = 1.0 / jnp.maximum(diag_data + 20.0 * lam_lap + reg_diag, 1e-18)

    def _matvec(P):
        return _data_mv(P) + lam_lap * biharmonic_edge_bc(P) + reg_diag * P

    x0 = jnp.where(has_init, x_init, jnp.zeros((n_mod, n_mod), dtype=jnp.float64))
    r0 = jnp.where(has_init, b - _matvec(x0), b)
    z0 = inv_diag * r0
    rz0 = jnp.sum(r0 * z0)
    tol2 = (1e-6 * 1e-6) * jnp.maximum(jnp.sum(b * b), 1e-30)

    def _cond(state):
        i, _, r, _, _, _ = state
        return (i < maxiter) & (jnp.sum(r * r) > tol2)

    def _body(state):
        i, x, r, z, p, rz = state
        Ap = _matvec(p)
        pAp = jnp.sum(p * Ap)
        alpha = jnp.where(pAp > 1e-30, rz / jnp.maximum(pAp, 1e-30), 0.0)
        x_n = x + alpha * p
        r_n = r - alpha * Ap
        z_n = inv_diag * r_n
        rz_n = jnp.sum(r_n * z_n)
        beta = jnp.where(rz > 1e-30, rz_n / jnp.maximum(rz, 1e-30), 0.0)
        return (i + 1, x_n, r_n, z_n, z_n + beta * p, rz_n)

    _, P_sol, _, _, _, _ = jax.lax.while_loop(_cond, _body, (0, x0, r0, z0, z0, rz0))
    return P_sol


def solve_weighted_pixel_image_cg_with_mats(
    residuals: jnp.ndarray,
    weights: jnp.ndarray,
    scales: jnp.ndarray,
    kx,
    ky,
    valid: jnp.ndarray,
    lap_reg: float,
    outer_reg: float,
    sampling: float,
    maxiter: int,
    x_init: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Jacobi-preconditioned matrix-free Conjugate Gradient solver for an oversampled
    ``(n_mod, n_mod)`` image using precomputed Lanczos operators ``(kx, ky)``."""
    if isinstance(kx, (BandedLanczos1D, np.ndarray)) or (on_cpu(residuals) and on_cpu(kx)):
        return _solve_p0_pcg_cpu(
            residuals, weights, scales, kx, ky, valid, lap_reg, outer_reg, sampling, maxiter, x_init
        )
    n_mod = kx.shape[-1]
    has_init = jnp.bool_(x_init is not None)
    x0_arg = jnp.zeros((n_mod, n_mod), dtype=jnp.float64) if x_init is None else jnp.asarray(x_init, dtype=jnp.float64)
    return _solve_p0_pcg_jax(
        residuals, weights, scales, kx, ky, valid, lap_reg, outer_reg, sampling, maxiter, x0_arg, has_init
    )


def orthogonalize_against_base6(
    stamp_mod: np.ndarray,
    mean_model: np.ndarray,
) -> np.ndarray:
    """Orthogonalize a 2D stamp ``(n, n)`` against ``[mean_model, d/dx, d/dy, d/dg1, d/dg2, d/dlnT]``."""
    n_mod = mean_model.shape[-1]
    d_dx, d_dy, d_g1, d_g2, d_T = stamp_lie_derivatives(
        jnp.asarray(mean_model, dtype=jnp.float64), jnp.zeros((2,), dtype=jnp.float64)
    )
    basis = [
        np.asarray(mean_model, dtype=np.float64),
        np.asarray(d_dx, dtype=np.float64),
        np.asarray(d_dy, dtype=np.float64),
        np.asarray(d_g1, dtype=np.float64),
        np.asarray(d_g2, dtype=np.float64),
        np.asarray(d_T, dtype=np.float64),
    ]
    Q_base, _ = np.linalg.qr(np.stack(basis, axis=0).reshape(6, -1).T)
    vec = np.asarray(stamp_mod, dtype=np.float64).ravel()
    vec = vec - Q_base @ (Q_base.T @ vec)
    return vec.reshape(n_mod, n_mod)
