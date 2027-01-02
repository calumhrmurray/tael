"""Kernel-by-kernel mathematical verification of the CPU/GPU performance optimizations."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from tael import psfex_reg as R
from tael.evaluate import _resample_matrix, native_psf_stamps
from tael.gp_kernel import (
    STAR_FIELD_SHAPE_PARAMS,
    STAR_FIELD_SIZE_PARAMS,
    _CPUFactorizedGP,
    _flux_and_smooth_var_jax_impl,
    _gpu_diag_inv_chunked,
    _gpu_factor_component,
    _gpu_solve_coupled_woodbury,
    build_geometry_arrays,
    fit_eb_gp,
    flux_and_smooth_var_jax,
    pad_geometry,
)
from tael.pixel_field import (
    _clipped_outskirts_sky_np,
    _get_real_dft,
    _get_spatial_prior_eig,
)
from tael.render import (
    N_CCDS_FULL,
    _jax_adaptive_moments_impl,
    adaptive_moments_nb,
    basis_moments_nb,
    precompute_lanczos_1d,
    precompute_lanczos_1d_banded,
)


def test_spatial_prior_lowrank_matches_dense_eigh():
    """Exact block-low-rank P^-1 (Woodbury), preconditioner, and spin-2 packing vs dense eigh."""
    rng = np.random.default_rng(42)
    ccd_rms_sh = (0.0027, 0.0015, 0.00088)
    ccd_rms_sz = (0.023, 0.0080, 0.0047)
    fp_rms = 0.10
    prior = _get_spatial_prior_eig(ccd_rms_sh, ccd_rms_sz, fp_rms)

    nodes, weights = np.polynomial.legendre.leggauss(4)
    u, v = (a.ravel() for a in np.meshgrid(nodes, nodes))
    project = R.ortho_design(u, v) * (np.outer(weights, weights).ravel() / 4.0)[:, None]
    Phi = (
        np.concatenate(
            [
                project.T
                @ R.focal_plane_poly(
                    R.ccd_center_fp(c)[0] + R.LX * u, R.ccd_center_fp(c)[1] + R.LY * v
                )
                for c in range(N_CCDS_FULL)
            ],
            axis=0,
        )
        * fp_rms
    )
    K_fp = Phi @ Phi.T

    n_v = 35
    _, freq, par = _get_real_dft(n_v)
    par_np = np.asarray(par)
    one_p_W = 1.0 + 0.3 * (freq[:, None] ** 2 + freq[None, :] ** 2) / 10.0
    n_modes = N_CCDS_FULL * 6
    x = rng.standard_normal((n_modes, n_v, n_v))
    d_bar = 12.3
    s_sh, s_sz = 0.73, 0.41

    def _ref_eig(rms):
        c0, l0, q0 = rms
        d_diag = np.tile([c0, l0, l0, q0, q0, q0], N_CCDS_FULL) ** 2 + 1e-10
        P = K_fp + np.diag(d_diag)
        w, V = np.linalg.eigh(0.5 * (P + P.T))
        return V, 1.0 / np.maximum(w, 1e-12)

    V_sh, lam_sh = _ref_eig(ccd_rms_sh)
    V_sz, lam_sz = _ref_eig(ccd_rms_sz)

    same_par = 0.5 * (1.0 + par_np[:, None] * par_np[None, :])
    par_col = par_np[:, None]
    x_sh = 0.5 * same_par * (x - par_col * np.swapaxes(x, -2, -1))
    x_sz = x - x_sh

    ref_mv = (
        V_sh @ ((s_sh * lam_sh)[:, None] * (V_sh.T @ x_sh.reshape(n_modes, -1)))
    ).reshape(n_modes, n_v, n_v) + (
        V_sz @ ((s_sz * lam_sz)[:, None] * (V_sz.T @ x_sz.reshape(n_modes, -1)))
    ).reshape(n_modes, n_v, n_v)

    inv_p_sh = 1.0 / (d_bar + (s_sh * lam_sh)[:, None, None] * one_p_W[None])
    inv_p_sz = 1.0 / (d_bar + (s_sz * lam_sz)[:, None, None] * one_p_W[None])
    ref_pr = (
        V_sh
        @ (
            (V_sh.T @ x_sh.reshape(n_modes, -1)).reshape(n_modes, n_v, n_v) * inv_p_sh
        ).reshape(n_modes, -1)
    ).reshape(n_modes, n_v, n_v) + (
        V_sz
        @ (
            (V_sz.T @ x_sz.reshape(n_modes, -1)).reshape(n_modes, n_v, n_v) * inv_p_sz
        ).reshape(n_modes, -1)
    ).reshape(n_modes, n_v, n_v)

    ii, jj = np.mgrid[:n_v, :n_v]
    sh_mask = (same_par > 0.5) & ((ii < jj) | ((ii == jj) & (par_col < 0.0)))
    sh_i, sh_j = np.nonzero(sh_mask)
    sh_sign = -par_np[sh_i]
    sh_off = sh_i != sh_j
    sh_i_off, sh_j_off, sh_sign_off = sh_i[sh_off], sh_j[sh_off], sh_sign[sh_off]

    x_sh_p = 0.5 * (x[:, sh_i, sh_j] - par_np[sh_i][None, :] * x[:, sh_j, sh_i])
    x_sz_chk = x.copy()
    x_sz_chk[:, sh_i, sh_j] -= x_sh_p
    x_sz_chk[:, sh_j_off, sh_i_off] -= sh_sign_off[None, :] * x_sh_p[:, sh_off]
    assert np.max(np.abs(x_sz_chk - x_sz)) < 1e-14

    sh_p, sz_p = prior["sh"], prior["sz"]
    p_sh_p = (s_sh * sh_p["inv_d_vec"])[:, None] * x_sh_p - (s_sh * sh_p["W_P"]) @ (
        sh_p["W_PT"] @ x_sh_p
    )
    p_tot = (
        (s_sz * sz_p["inv_d_vec"])[:, None] * x_sz_chk.reshape(n_modes, -1)
        - (s_sz * sz_p["W_P"]) @ (sz_p["W_PT"] @ x_sz_chk.reshape(n_modes, -1))
    ).reshape(n_modes, n_v, n_v)
    p_tot[:, sh_i, sh_j] += p_sh_p
    p_tot[:, sh_j_off, sh_i_off] += sh_sign_off[None, :] * p_sh_p[:, sh_off]
    assert float(np.max(np.abs(p_tot - ref_mv)) / np.max(np.abs(ref_mv))) < 1e-9

    Q0, Q1, Q2 = prior["Q0"], prior["Q1"], prior["Q2"]
    Q0T, Q1T, Q2T = prior["Q0T"], prior["Q1T"], prior["Q2T"]
    r0, r1 = Q0.shape[1], Q1.shape[1]

    def _apply_prec(X_m, s_v, cp, w_cols):
        M = X_m.shape[1]
        X_c = X_m.reshape(N_CCDS_FULL, 6, M)
        Y = np.vstack(
            (
                Q0T @ X_c[:, 0, :],
                Q1T @ X_c[:, 1:3, :].reshape(2 * N_CCDS_FULL, M),
                Q2T @ X_c[:, 3:6, :].reshape(3 * N_CCDS_FULL, M),
            )
        )
        inv_sub = 1.0 / (d_bar + (s_v * cp["lam_sub"])[:, None] * w_cols[None, :])
        inv_dsub = 1.0 / (d_bar + (s_v * cp["lam_d_sub"])[:, None] * w_cols[None, :])
        inv_d6 = 1.0 / (d_bar + (s_v * cp["inv_d_6"])[:, None] * w_cols[None, :])
        Z = cp["U"] @ (inv_sub * (cp["UT"] @ Y)) - inv_dsub * Y
        out = X_c * inv_d6[None, :, :]
        out[:, 0, :] += Q0 @ Z[:r0]
        out[:, 1:3, :] += (Q1 @ Z[r0 : r0 + r1]).reshape(N_CCDS_FULL, 2, M)
        out[:, 3:6, :] += (Q2 @ Z[r0 + r1 :]).reshape(N_CCDS_FULL, 3, M)
        return out.reshape(n_modes, M)

    z_sh_p = _apply_prec(x_sh_p, s_sh, sh_p, one_p_W[sh_i, sh_j])
    z_tot = _apply_prec(x_sz_chk.reshape(n_modes, -1), s_sz, sz_p, one_p_W.ravel()).reshape(
        n_modes, n_v, n_v
    )
    z_tot[:, sh_i, sh_j] += z_sh_p
    z_tot[:, sh_j_off, sh_i_off] += sh_sign_off[None, :] * z_sh_p[:, sh_off]
    assert float(np.max(np.abs(z_tot - ref_pr)) / np.max(np.abs(ref_pr))) < 1e-9


def test_peak_outward_moments_matches_jax():
    """Peak-outward Gaussian recurrence moments match JAX implementation to < 1e-12."""
    rng = np.random.default_rng(7)
    H = W = 51
    yy, xx = np.mgrid[:H, :W]
    y, x = yy - H // 2, xx - W // 2
    stamps = []
    for sig, e1, e2, dx, dy in [
        (1.2, 0.0, 0.0, 0.0, 0.0),
        (2.3, 0.15, -0.08, 0.45, -0.35),
        (3.8, -0.25, 0.20, -1.2, 0.8),
        (5.5, 0.10, 0.30, 0.1, -0.9),
        (0.9, -0.05, 0.04, 0.2, 0.1),
    ]:
        xp = (x - dx) * (1 - e1) - (y - dy) * e2
        yp = (y - dy) * (1 + e1) - (x - dx) * e2
        r2 = (xp * xp + yp * yp) / (sig * sig)
        st = (1.0 + r2 / 3.5) ** (-3.0) + 0.02 * rng.standard_normal((H, W)) * np.exp(-0.05 * r2)
        st /= st.sum()
        stamps.append(st)
    stamps = np.asarray(stamps, dtype=np.float64)
    g1_nb, g2_nb, T_nb = adaptive_moments_nb(stamps, n_iter=32)
    g1_j, g2_j, T_j = _jax_adaptive_moments_impl(jnp.asarray(stamps), 32)
    assert max(
        float(np.max(np.abs(g1_nb - np.asarray(g1_j)))),
        float(np.max(np.abs(g2_nb - np.asarray(g2_j)))),
        float(np.max(np.abs(T_nb - np.asarray(T_j)))),
    ) < 1e-12

    L_nat = np.zeros((2, 6, H, W), dtype=np.float64)
    L_nat[0, 0] = stamps[0]
    L_nat[0, 1] = 0.05 * stamps[1]
    L_nat[1, 0] = stamps[2]
    L_nat[1, 2] = 0.05 * stamps[3]
    ccd = np.array([0, 1, 0, 1], dtype=np.int32)
    psi = np.array(
        [[1, 0.3, 0, 0, 0, 0], [1, 0, -0.4, 0, 0, 0], [1, -0.2, 0, 0, 0, 0], [1, 0, 0.5, 0, 0, 0]],
        dtype=np.float64,
    )
    st_comb = np.einsum("nm,nmij->nij", psi, L_nat[ccd])
    g1_b, g2_b, T_b = basis_moments_nb(L_nat, ccd, psi, n_iter=32)
    g1_r, g2_r, T_r = adaptive_moments_nb(st_comb, n_iter=32)
    assert float(np.max(np.abs(g1_b - g1_r))) < 1e-14
    assert float(np.max(np.abs(T_b - T_r))) < 1e-14


def test_banded_lanczos_and_native_stamps_exact():
    """Active-tap vectorized Lanczos matches dense _resample_matrix and JAX to < 1e-13."""
    rng = np.random.default_rng(13)
    N, n_mod, sampling, a = 32, 73, 0.7, 7
    n_nat = int(n_mod * sampling) | 1
    psfs = rng.standard_normal((N, n_mod, n_mod))
    offsets = rng.uniform(-0.8, 0.8, size=(N, 2))
    offsets[0] = [0.0, 0.0]
    offsets[1] = [0.7, -0.7]

    out_fast = native_psf_stamps(psfs, sampling, offsets, lanczos_a=a)
    out_ref = np.empty_like(out_fast)
    for k in range(N):
        kx = _resample_matrix(n_mod, n_nat, sampling, offsets[k, 0], a=a)
        ky = _resample_matrix(n_mod, n_nat, sampling, offsets[k, 1], a=a)
        out_ref[k] = ky @ psfs[k] @ kx.T
    assert float(np.max(np.abs(out_fast - out_ref))) < 1e-13

    out_c_fast = native_psf_stamps(psfs, sampling, None, lanczos_a=a)
    k0 = _resample_matrix(n_mod, n_nat, sampling, 0.0, a=a)
    out_c_ref = np.einsum("ij,njk,lk->nil", k0, psfs, k0)
    assert float(np.max(np.abs(out_c_fast - out_c_ref))) < 1e-13

    bx, _ = precompute_lanczos_1d_banded(offsets, n_mod, n_nat, sampling, a)
    kx_j, _ = precompute_lanczos_1d(jnp.asarray(offsets), n_mod, n_nat, sampling, a)
    kx_j_np = np.asarray(kx_j)
    max_b_err = 0.0
    for k in range(N):
        for j in range(n_nat):
            row = np.zeros(n_mod)
            i0 = bx.i0[k, j]
            row[i0 : i0 + bx.w.shape[2]] = bx.w[k, j]
            max_b_err = max(max_b_err, float(np.max(np.abs(row - kx_j_np[k, j]))))
    assert max_b_err < 1e-13


def test_cpu_and_gpu_coupled_gp_woodbury_exact():
    """Blocked CPU GP, mixed FP32/FP64 refinement, and CPU/GPU rank-k Woodbury updates match fresh Cholesky."""
    rng = np.random.default_rng(101)
    N_tr, N_te = 180, 60
    ccd_tr = rng.integers(0, 8, size=N_tr).astype(np.int32)
    ccd_te = rng.integers(0, 8, size=N_te).astype(np.int32)
    u_tr, v_tr = rng.uniform(-1, 1, N_tr), rng.uniform(-1, 1, N_tr)
    u_te, v_te = rng.uniform(-1, 1, N_te), rng.uniform(-1, 1, N_te)
    fx_tr, fy_tr = rng.uniform(-1, 1, N_tr), rng.uniform(-1, 1, N_tr)
    fx_te, fy_te = rng.uniform(-1, 1, N_te), rng.uniform(-1, 1, N_te)
    geom_tr = build_geometry_arrays(fx_tr, fy_tr, u_tr, v_tr, ccd_tr, fx_tr * 30.0, fy_tr * 30.0)
    geom_te = build_geometry_arrays(fx_te, fy_te, u_te, v_te, ccd_te, fx_te * 30.0, fy_te * 30.0)

    p_sh = STAR_FIELD_SHAPE_PARAMS + np.array([0, 0, 0, 0.2, -0.3, 0.25, -0.15])
    p_sz = STAR_FIELD_SIZE_PARAMS + np.array([0, 0, 0, -0.1, 0.2, -0.2, 0.3])

    R0 = np.zeros((N_tr, 3, 3))
    for i in range(N_tr):
        A = rng.standard_normal((3, 3)) * 1e-4
        R0[i] = np.diag([1e-5, 1.2e-5, 2e-4]) + 0.05 * (A @ A.T)
        R0[i, 0, 1] = R0[i, 1, 0] = 1e-6 * rng.standard_normal()
    theta = rng.standard_normal((N_tr, 3)) * 0.01
    cov_idx = np.arange(0, N_te, 3)

    s_f64 = _CPUFactorizedGP(geom_tr, p_sh, p_sz, R0, use_mixed=False)
    s_mix = _CPUFactorizedGP(geom_tr, p_sh, p_sz, R0, use_mixed=True)
    pm64, pc64, lr64, _ = s_f64.solve_pass(
        theta, R0, [None] * 3, s_f64.q0, geom_te=geom_te, cov_idx=cov_idx, compute_cov=True, compute_loo=True
    )
    pmM, pcM, lrM, _ = s_mix.solve_pass(
        theta, R0, [None] * 3, s_mix.q0, geom_te=geom_te, cov_idx=cov_idx, compute_cov=True, compute_loo=True
    )
    assert float(np.max(np.abs(pm64 - pmM))) < 1e-9
    assert float(np.max(np.abs(pc64 - pcM))) < 2e-6
    assert float(np.max(np.abs(lr64 - lrM))) < 2e-6

    R1 = R0.copy()
    R1[np.arange(0, N_tr, 7)] *= 4.5
    V_S, q1 = s_f64.build_woodbury_update(R1)
    pm_wb, pc_wb, lr_wb, lc_wb = s_f64.solve_pass(
        theta, R1, V_S, q1, geom_te=geom_te, cov_idx=cov_idx, compute_cov=True, compute_loo=True
    )
    s_fresh = _CPUFactorizedGP(geom_tr, p_sh, p_sz, R1, use_mixed=False)
    pm_fr, pc_fr, lr_fr, lc_fr = s_fresh.solve_pass(
        theta, R1, [None] * 3, s_fresh.q0, geom_te=geom_te, cov_idx=cov_idx, compute_cov=True, compute_loo=True
    )
    assert max(
        float(np.max(np.abs(pm_wb - pm_fr))),
        float(np.max(np.abs(pc_wb - pc_fr))),
        float(np.max(np.abs(lr_wb - lr_fr))),
        float(np.max(np.abs(lc_wb - lc_fr))),
    ) < 1e-11

    gp_tr_pad = pad_geometry(geom_tr, N_tr)
    gp_te_pad = pad_geometry(geom_te, N_te)
    p_sh_j, p_sz_j = jnp.asarray(p_sh), jnp.asarray(p_sz)
    R0_j, R1_j, th_j, ci_j = (
        jnp.asarray(R0),
        jnp.asarray(R1),
        jnp.asarray(theta),
        jnp.asarray(cov_idx, dtype=jnp.int32),
    )
    L0, d0 = _gpu_factor_component(
        gp_tr_pad["poly"], gp_tr_pad["modes"], gp_tr_pad["xy"], gp_tr_pad["ccd"], gp_tr_pad["valid"], p_sh_j, "exp", R0_j[:, 0, 0]
    )
    L1, d1 = _gpu_factor_component(
        gp_tr_pad["poly"], gp_tr_pad["modes"], gp_tr_pad["xy"], gp_tr_pad["ccd"], gp_tr_pad["valid"], p_sh_j, "exp", R0_j[:, 1, 1]
    )
    L2, d2 = _gpu_factor_component(
        gp_tr_pad["poly"], gp_tr_pad["modes"], gp_tr_pad["xy"], gp_tr_pad["ccd"], gp_tr_pad["valid"], p_sz_j, "exp", R0_j[:, 2, 2]
    )
    q0_g = jnp.stack(
        [_gpu_diag_inv_chunked(L0, d0), _gpu_diag_inv_chunked(L1, d1), _gpu_diag_inv_chunked(L2, d2)],
        axis=1,
    )
    pm_gwb, pc_gwb, lr_gwb, _ = _gpu_solve_coupled_woodbury(
        L0, d0, L1, d1, L2, d2, q0_g, jnp.diagonal(R0_j, axis1=1, axis2=2),
        gp_tr_pad, gp_te_pad, p_sh_j, p_sz_j, "exp", th_j, R1_j, ci_j,
        compute_cov=True, compute_loo=True,
    )
    assert max(
        float(np.max(np.abs(np.asarray(pm_gwb) - pm_fr))),
        float(np.max(np.abs(np.asarray(pc_gwb) - pc_fr))),
        float(np.max(np.abs(np.asarray(lr_gwb) - lr_fr))),
    ) < 1e-11


def test_cpu_eb_flux_and_clipped_sky_exact():
    """Vectorized CPU EB GP fit, flux/variance helper, and clipped outskirts sky match reference."""
    rng = np.random.default_rng(99)
    N = 128
    ccd = rng.integers(0, 8, size=N).astype(np.int32)
    geom = build_geometry_arrays(
        rng.uniform(-1, 1, N), rng.uniform(-1, 1, N),
        rng.uniform(-1, 1, N), rng.uniform(-1, 1, N),
        ccd, rng.uniform(-25, 25, N), rng.uniform(-25, 25, N),
    )
    y = rng.standard_normal((N, 2)) * 0.015
    fv = rng.uniform(1e-6, 5e-5, size=N)
    p_opt, cn, fl = fit_eb_gp(geom, y, fv, STAR_FIELD_SHAPE_PARAMS, kernel="aniso_exp", eb_max_stars=128)
    assert np.all(np.isfinite(p_opt)) and 0.25 <= cn <= 6.0 and 1e-4 <= fl <= 0.15

    H = W = 51
    yy, xx = np.mgrid[:H, :W]
    s0 = np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 25) ** 2) / 4.0)
    s0 = np.broadcast_to(s0 / s0.sum(), (16, H, W)).copy()
    vig = rng.uniform(5e3, 2e4, size=(16, 1, 1)) * s0 + rng.normal(0, 5.0, size=(16, H, W))
    msk = rng.random((16, H, W)) > 0.02
    sv = np.full(16, 25.0)
    ig = np.full(16, 0.5)
    f_c, v_c, c_c = flux_and_smooth_var_jax(jnp.asarray(vig), jnp.asarray(msk), jnp.asarray(s0), jnp.asarray(sv), jnp.asarray(ig))
    f_j, v_j, c_j = _flux_and_smooth_var_jax_impl(jnp.asarray(vig), jnp.asarray(msk), jnp.asarray(s0), jnp.asarray(sv), jnp.asarray(ig))
    assert float(np.max(np.abs(np.asarray(f_c) - np.asarray(f_j)))) < 1e-10
    assert float(np.max(np.abs(np.asarray(v_c) - np.asarray(v_j)))) < 1e-12
    assert float(np.max(np.abs(np.asarray(c_c) - np.asarray(c_j)))) < 1e-12

    sky_true = rng.normal(2.0, 1.0, size=16)
    vig_sky = vig + sky_true[:, None, None]
    lvl, _ = _clipped_outskirts_sky_np(vig_sky, s0, np.asarray(f_c), msk, np.full(16, 5.0), 18.0)
    out_m = ((xx - 25) ** 2 + (yy - 25) ** 2) > 18.0 ** 2
    r_all = vig_sky - np.asarray(f_c)[:, None, None] * s0
    lvl_ref = np.zeros(16)
    for _ in range(6):
        keep = msk & out_m[None] & (np.abs(r_all - lvl_ref[:, None, None]) < 15.0)
        lvl_ref = np.sum(np.where(keep, r_all, 0.0), axis=(1, 2)) / np.maximum(keep.sum(axis=(1, 2)), 1)
    assert float(np.max(np.abs(lvl - lvl_ref))) < 1e-13
