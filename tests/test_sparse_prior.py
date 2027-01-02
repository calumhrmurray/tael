"""Unit tests for the O(2)-invariant degree-damped focal-plane polynomial prior."""

from __future__ import annotations

import numpy as np
import pytest

from tael import gp_kernel as gk
from tael import pixel_field as pf
from tael import psfex_reg as R
from tael import star_field as sf
from tael import star_fit as sf_fit
from tael.camera import HSC, MEGACAM, CameraGeometry


@pytest.mark.parametrize("cam", [MEGACAM, HSC])
def test_focal_plane_poly_prior_is_o2_invariant_and_bounded(cam: CameraGeometry):
    """Prior kernel K_fp(x, x') is strictly O(2)-invariant and bounded at all CCD corners."""
    rng = np.random.default_rng(7)
    r_max = cam.fp_corner_radius
    assert r_max > 0.0

    # Sample points across the focal plane and verify exact rotational invariance.
    angles = rng.uniform(0.0, 2.0 * np.pi, size=12)
    radii = rng.uniform(0.0, r_max, size=12)
    dx = radii * np.cos(angles)
    dy = radii * np.sin(angles)
    fx = cam.fp_poly_x0 + dx
    fy = cam.fp_poly_y0 + dy

    Phi = cam.focal_plane_poly_prior(fx, fy)
    K0 = Phi @ Phi.T

    # Closed-form Szego/geometric kernel formula K(x, x') = rms^2 * sum_{d=0}^D (decay^2 * u.u')^d
    ux, uy = dx / r_max, dy / r_max
    dot = ux[:, None] * ux[None, :] + uy[:, None] * uy[None, :]
    K_exact = (cam.fp_poly_rms**2) * sum(
        (cam.fp_poly_decay ** (2 * d)) * (dot**d) for d in range(cam.fp_poly_degree + 1)
    )
    np.testing.assert_allclose(K0, K_exact, rtol=1e-13, atol=1e-15)

    # Rotate all focal-plane points by an arbitrary angle theta = 0.73 rad.
    theta = 0.73
    c_th, s_th = np.cos(theta), np.sin(theta)
    fx_rot = cam.fp_poly_x0 + c_th * dx - s_th * dy
    fy_rot = cam.fp_poly_y0 + s_th * dx + c_th * dy
    Phi_rot = cam.focal_plane_poly_prior(fx_rot, fy_rot)
    np.testing.assert_allclose(Phi_rot @ Phi_rot.T, K0, rtol=1e-13, atol=1e-15)

    # Every CCD corner has strictly bounded prior variance <= rms^2 / (1 - decay^2).
    upper_bound = (cam.fp_poly_rms**2) / (1.0 - cam.fp_poly_decay**2)
    corner_fx, corner_fy = [], []
    for c in range(cam.n_ccds):
        cx, cy = cam.ccd_center_fp(c)
        lx, ly = cam.ccd_half_size_fp(c)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                corner_fx.append(cx + sx * lx)
                corner_fy.append(cy + sy * ly)
    Phi_corners = cam.focal_plane_poly_prior(np.array(corner_fx), np.array(corner_fy))
    var_corners = np.sum(Phi_corners**2, axis=1)
    assert float(np.max(var_corners)) <= upper_bound + 1e-14

    if cam.name == "megacam":
        # Raw unnormalized MegaCam monomials diverge at corners (~14x larger variance: 0.475 vs 0.034).
        Phi_raw = cam.focal_plane_poly(np.array(corner_fx), np.array(corner_fy)) * cam.fp_poly_rms
        var_raw = np.sum(Phi_raw**2, axis=1)
        assert float(np.max(var_raw)) / float(np.max(var_corners)) > 10.0


@pytest.mark.parametrize("cam,test_ccds", [(MEGACAM, (0, 13, 39)), (HSC, (0, 50, 102))])
def test_all_four_prior_call_sites_match_exactly(cam: CameraGeometry, test_ccds: tuple[int, ...]):
    """Stage-1 pixel_field, Stage-2 gp_kernel, star_field.points, and star_fit.rebuild_exposure_precision
    must use the identical degree-damped focal-plane prior covariance."""
    rng = np.random.default_rng(19)
    ccds = np.repeat(np.array(test_ccds, dtype=np.int32), 3)
    n = len(ccds)
    u_loc = rng.uniform(-0.8, 0.8, size=n)
    v_loc = rng.uniform(-0.8, 0.8, size=n)
    x_loc = cam.xc + u_loc * cam.lx
    y_loc = cam.yc + v_loc * cam.ly

    # 1. star_field.points vs gp_kernel.build_geometry_arrays
    u_fp = np.empty(n)
    v_fp = np.empty(n)
    fx = np.empty(n)
    fy = np.empty(n)
    sf_polys = []
    for i, c in enumerate(ccds):
        pt = sf.points(int(c), u_loc[i : i + 1], v_loc[i : i + 1], camera=cam)
        sf_polys.append(pt["poly"][0])
        uf, vf = cam.local_uv_to_fp_uv(int(c), u_loc[i : i + 1], v_loc[i : i + 1])
        cx, cy = cam.ccd_center_fp(int(c))
        lx, ly = cam.ccd_half_size_fp(int(c))
        u_fp[i], v_fp[i] = uf[0], vf[0]
        fx[i], fy[i] = cx + uf[0] * lx, cy + vf[0] * ly
    sf_poly_arr = np.vstack(sf_polys)
    geom = gk.build_geometry_arrays(
        fx, fy, u_fp, v_fp, ccds, fx * cam.arcmin_per_pix, fy * cam.arcmin_per_pix, camera=cam
    )
    np.testing.assert_allclose(sf_poly_arr, geom["poly"], rtol=0, atol=1e-14)

    # 2. star_fit.rebuild_exposure_precision matches gp_kernel covariance to machine precision
    n_var = rng.uniform(1e-4, 5e-4, size=(n, 3))
    y_val = rng.normal(0.0, 0.01, size=(n, 3))
    stars = np.empty(n, dtype=sf_fit.EXPOSURE_STAR_FIT_DTYPE)
    stars["CCD_NB"] = ccds
    stars["X"] = x_loc
    stars["Y"] = y_loc
    stars["RA"] = 0.0
    stars["DEC"] = 0.0
    stars["SNR"] = 100.0
    stars["MAG"] = 20.0
    stars["Y_G1"], stars["Y_G2"], stars["Y_T"] = y_val[:, 0], y_val[:, 1], y_val[:, 2]
    stars["N_G1"], stars["N_G2"], stars["N_T"] = n_var[:, 0], n_var[:, 1], n_var[:, 2]
    stars["DG1_LOO"] = stars["DG2_LOO"] = stars["DT_LOO"] = 0.0
    stars["SINGLE"] = 1
    meta = sf_fit.make_kernel_meta(
        kernel="aniso_exp",
        p_shape=gk.STAR_FIELD_SHAPE_PARAMS,
        p_size=gk.STAR_FIELD_SIZE_PARAMS,
        has_reserve=False,
        n_stars=n,
        t_ref=0.20,
        camera=cam.name,
    )
    P, _ = sf_fit.rebuild_exposure_precision(stars, meta, camera=cam)
    c0, l0, q0, amp0 = np.exp(meta["p_shape"][:4])
    rms2 = np.array([c0 * c0, l0 * l0, l0 * l0, q0 * q0, q0 * q0, q0 * q0])
    same = (ccds[:, None] == ccds[None, :]).astype(float)
    s = sf_fit._aniso_distance_np(
        geom["xy"], geom["xy"], meta["p_shape"][4], meta["p_shape"][5], meta["p_shape"][6]
    )
    C_exp = (
        geom["poly"] @ geom["poly"].T
        + same * ((geom["modes"] * rms2) @ geom["modes"].T)
        + amp0 * amp0 * np.exp(-s)
        + np.diag(n_var[:, 0])
    )
    np.testing.assert_allclose(P[0] @ C_exp, np.eye(n), atol=1e-9)

    # 3. Stage-1 _get_spatial_prior_eig reconstructs exact projected K_fp + per-CCD diagonal
    pf._SPATIAL_PRIOR_CACHE.clear()
    ccd_sh = (0.0027, 0.0015, 0.00088)
    ccd_sz = (0.023, 0.0080, 0.0047)
    V_sh, lam_sh, _, _ = pf._get_spatial_prior_eig(ccd_sh, ccd_sz, cam.fp_poly_rms, camera=cam)
    P_s1 = np.asarray(V_sh) @ np.diag(1.0 / np.asarray(lam_sh)) @ np.asarray(V_sh).T

    # Check chip-0 mean block (index 0, 0) equals Gauss-Legendre integral of K_fp + c0^2 + 1e-10
    nodes, weights = np.polynomial.legendre.leggauss(4)
    u_g, v_g = (a.ravel() for a in np.meshgrid(nodes, nodes))
    w_g = np.outer(weights, weights).ravel() / 4.0
    cx, cy = cam.ccd_center_fp(0)
    lx, ly = cam.ccd_half_size_fp(0)
    phi0 = cam.focal_plane_poly_prior(cx + lx * u_g, cy + ly * v_g)
    mean_phi0 = w_g @ phi0
    expected_00 = float(mean_phi0 @ mean_phi0) + ccd_sh[0] ** 2 + 1e-10
    assert P_s1[0, 0] == pytest.approx(expected_00, rel=1e-10)


def test_sparse_edge_chip_extrapolation_eliminates_runge_blowup():
    """On a MegaCam focal plane with empty corner chips (K=0 stars), the degree-damped O(2)
    prior keeps corner-chip GP extrapolation error far lower than raw degree-8 monomials."""
    rng = np.random.default_rng(2027)
    corner_ccds = {0, 35, 36, 39}

    # Sample 12 training stars per non-corner CCD and 15 test stars per corner CCD
    tr_fx, tr_fy, tr_u, tr_v, tr_ccd = [], [], [], [], []
    te_fx, te_fy, te_u, te_v, te_ccd = [], [], [], [], []
    for c in range(MEGACAM.n_ccds):
        cx, cy = MEGACAM.ccd_center_fp(c)
        lx, ly = MEGACAM.ccd_half_size_fp(c)
        n_c = 15 if c in corner_ccds else 12
        u = rng.uniform(-0.9, 0.9, size=n_c)
        v = rng.uniform(-0.9, 0.9, size=n_c)
        fx, fy = cx + u * lx, cy + v * ly
        if c in corner_ccds:
            te_fx.append(fx); te_fy.append(fy); te_u.append(u); te_v.append(v)
            te_ccd.append(np.full(n_c, c, dtype=np.int32))
        else:
            tr_fx.append(fx); tr_fy.append(fy); tr_u.append(u); tr_v.append(v)
            tr_ccd.append(np.full(n_c, c, dtype=np.int32))

    tr_fx, tr_fy = np.concatenate(tr_fx), np.concatenate(tr_fy)
    tr_u, tr_v, tr_ccd = np.concatenate(tr_u), np.concatenate(tr_v), np.concatenate(tr_ccd)
    te_fx, te_fy = np.concatenate(te_fx), np.concatenate(te_fy)
    te_u, te_v, te_ccd = np.concatenate(te_u), np.concatenate(te_v), np.concatenate(te_ccd)

    # Smooth physical degree-3 optical field + realistic star measurement noise (0.008)
    r_max = MEGACAM.fp_corner_radius
    def _true_field(fx_a, fy_a):
        x = (fx_a - MEGACAM.fp_poly_x0) / r_max
        y = (fy_a - MEGACAM.fp_poly_y0) / r_max
        return 0.015 * (x * x - y * y) + 0.008 * x * y + 0.006 * (x**3 - 3 * x * y * y)

    y_tr = _true_field(tr_fx, tr_fy) + rng.normal(0.0, 0.008, size=len(tr_fx))
    y_te_true = _true_field(te_fx, te_fy)
    noise_var = 0.008**2

    def _gp_extrap_rms(Phi_tr, Phi_te):
        K_tt = Phi_tr @ Phi_tr.T + noise_var * np.eye(len(Phi_tr))
        K_et = Phi_te @ Phi_tr.T
        pred = K_et @ np.linalg.solve(K_tt, y_tr)
        return float(np.sqrt(np.mean((pred - y_te_true) ** 2)))

    rms_raw = _gp_extrap_rms(
        MEGACAM.focal_plane_poly(tr_fx, tr_fy) * MEGACAM.fp_poly_rms,
        MEGACAM.focal_plane_poly(te_fx, te_fy) * MEGACAM.fp_poly_rms,
    )
    rms_damped = _gp_extrap_rms(
        MEGACAM.focal_plane_poly_prior(tr_fx, tr_fy),
        MEGACAM.focal_plane_poly_prior(te_fx, te_fy),
    )
    assert rms_damped < 0.5 * rms_raw
    assert rms_damped < 0.008
