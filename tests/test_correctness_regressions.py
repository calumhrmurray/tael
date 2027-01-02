"""Mutation-checked regression tests for verified correctness fixes on tael."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits


def test_compute_psf_shapes_batch_sky_centroid_offset():
    """With wcs_list, return_details reports sky-coordinate centroid offsets
    centered on (0, 0) [arcsec] rather than subtracting the pixel center x0."""
    import galsim
    from tael.evaluate import compute_psf_shapes_batch

    wcs = galsim.JacobianWCS(0.187, 0.0, 0.0, 0.187)
    prof = galsim.Gaussian(sigma=0.45).shear(g1=0.05, g2=-0.03)
    st_center = prof.drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel").array
    st_shift = prof.shift(0.5, -0.3).drawImage(nx=51, ny=51, wcs=wcs, method="no_pixel").array

    _, cx_w, cy_w, _ = compute_psf_shapes_batch(
        [st_center, st_shift], [wcs, wcs], return_details=True
    )
    assert cx_w[0] == pytest.approx(0.0, abs=1e-3)
    assert cy_w[0] == pytest.approx(0.0, abs=1e-3)
    assert cx_w[1] == pytest.approx(0.5, abs=1e-3)
    assert cy_w[1] == pytest.approx(-0.3, abs=1e-3)

    _, cx_p, cy_p, _ = compute_psf_shapes_batch(
        [st_center, st_shift], None, return_details=True
    )
    assert cx_p[0] == pytest.approx(0.0, abs=1e-3)
    assert cy_p[0] == pytest.approx(0.0, abs=1e-3)
    assert cx_p[1] == pytest.approx(0.5 / 0.187, abs=1e-2)
    assert cy_p[1] == pytest.approx(-0.3 / 0.187, abs=1e-2)


def test_evaluate_psfex_constant_model_applies_star_field_and_chrom_sed(tmp_path):
    """Constant PSF models (POLNAXIS=0 or POLDEG=0) still apply STAR_FIELD and
    validate/apply chrom_sed instead of returning early."""
    import galsim
    import jax.numpy as jnp
    from tael.colour_term import V_DCR_REF_ARCSEC2
    from tael.evaluate import evaluate_psfex
    from tael.render import stamp_lie_derivatives

    n_mod = 51
    yy, xx = np.mgrid[:n_mod, :n_mod]
    base = np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 25) ** 2) / 2.0**2)
    base /= base.sum()
    _, _, dg1, dg2, dlnT = stamp_lie_derivatives(jnp.asarray(base), jnp.zeros(2))
    sf_stamps = np.stack([np.asarray(dg1), np.asarray(dg2), np.asarray(dlnT)], axis=0).astype(np.float32)
    sf_grid = np.zeros((4, 3, 4, 4), dtype=np.float32)
    sf_grid[:, 0, :, :] = 0.05

    def _write_const_psf(path, chrom_mode):
        col = fits.Column(
            name="PSF_MASK",
            format=f"{base.size}E",
            dim=f"({n_mod},{n_mod},1)",
            array=base.astype(np.float32)[None, None, ...],
        )
        hdu = fits.BinTableHDU.from_columns([col], name="PSF_DATA")
        hdu.header["POLNAXIS"] = 0
        hdu.header["PSF_SAMP"] = 1.0
        hdu.header["ACCEPTED"] = 50
        hdu.header["CHI2"] = 1.0
        hdu.header["JPSF_CM"] = chrom_mode
        if chrom_mode != "none":
            hdu.header["JPSF_TZ2"] = 0.4
            hdu.header["JPSF_DU1"] = -1.0
            hdu.header["JPSF_DU2"] = 0.0
            hdu.header["JPSF_TPS"] = 0.16
            hdu.header["JPSF_RBL"] = 0.0
            hdu.header["JPSF_RVD"] = V_DCR_REF_ARCSEC2
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                hdu,
                fits.ImageHDU(sf_grid, name="STAR_FIELD"),
                fits.ImageHDU(sf_stamps, name="STAR_FIELD_STAMPS"),
            ]
        ).writeto(path, overwrite=True)

    pos = np.array([[1024.5, 2306.5]])
    p_none = tmp_path / "star_split_ratio_90-2236653-22.psf"
    _write_const_psf(p_none, "none")

    st = evaluate_psfex(str(p_none), pos, star_thresh=10, chi2_thresh=5.0)
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(st[0])))
    assert m.observed_shape.g1 == pytest.approx(0.05, abs=3e-3)

    with pytest.raises(ValueError, match="lacks active chromaticity"):
        evaluate_psfex(
            str(p_none),
            pos,
            star_thresh=10,
            chi2_thresh=5.0,
            chrom_sed=(np.array([0.02]), np.array([V_DCR_REF_ARCSEC2]), np.array([True])),
        )

    p_chrom = tmp_path / "star_split_ratio_90-2236654-22.psf"
    _write_const_psf(p_chrom, "phys_prior")
    st_ch = evaluate_psfex(
        str(p_chrom),
        pos,
        star_thresh=10,
        chi2_thresh=5.0,
        chrom_sed=(np.array([0.02]), np.array([V_DCR_REF_ARCSEC2]), np.array([True])),
    )
    m_ch = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(st_ch[0])))
    assert m_ch.moments_sigma > m.moments_sigma * 1.005


def test_without_star_sky_preserves_promoted_float32_sentinel(tmp_path):
    """without_star_sky checks <= -1e29 so float32 -1e30 sentinels promoted to
    float64 (-1.0000000150474662e+30 != -1e30) are never modified."""
    from tael.evaluate import without_star_sky
    from tael.star_fit import STAR_SKY_HDU

    p_sky = tmp_path / "large_sky.psf"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(np.array([[100.0, 100.0, 1e16]], dtype=np.float64), name=STAR_SKY_HDU),
        ]
    ).writeto(p_sky, overwrite=True)
    vig_f32 = np.full((1, 3, 3), 2e16, dtype=np.float32)
    vig_f32[0, 0, 0] = np.float32(-1e30)
    vig_f64 = vig_f32.astype(np.float64)
    out_f64 = without_star_sky(vig_f64, np.array([[100.0, 100.0]]), str(p_sky))
    assert out_f64[0, 0, 0] == vig_f64[0, 0, 0]
    assert out_f64[0, 1, 1] == pytest.approx(vig_f64[0, 1, 1] - 1e16, rel=1e-12)


def test_without_star_sky_handles_empty_star_sky_hdu(tmp_path):
    """without_star_sky returns vignets unchanged on an empty (data=None) STAR_SKY HDU."""
    from tael.evaluate import without_star_sky
    from tael.star_fit import STAR_SKY_HDU

    p_empty = tmp_path / "empty_sky.psf"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(name=STAR_SKY_HDU)]).writeto(p_empty, overwrite=True)
    vig0 = np.ones((1, 5, 5), dtype=np.float32)
    out0 = without_star_sky(vig0, np.array([[100.0, 100.0]]), str(p_empty))
    np.testing.assert_array_equal(out0, vig0)


def _make_sky_test_exp(vignets, masks, flux, sky_std=5.0):
    from tael.data import ARCMIN, ExposureData

    n_s = len(flux)
    return ExposureData(
        eid=1,
        vignets=vignets.astype(np.float32),
        masks=masks,
        sky_std=np.full(n_s, sky_std, dtype=np.float64),
        gain=np.full(n_s, 1.6, dtype=np.float64),
        offsets_fp=np.zeros((n_s, 2), dtype=np.float64),
        pos_ccd=np.full((n_s, 2), 1000.0, dtype=np.float64),
        u_fp=np.zeros(n_s),
        v_fp=np.zeros(n_s),
        fx=np.zeros(n_s),
        fy=np.zeros(n_s),
        xa=np.zeros(n_s) * ARCMIN,
        ya=np.zeros(n_s) * ARCMIN,
        ccd=np.zeros(n_s, np.int32),
        reserve=np.zeros(n_s, bool),
        acc=np.ones(n_s, bool),
        snr=flux / 50.0,
        mag=30.0 - 2.5 * np.log10(flux),
        ra=np.zeros(n_s),
        dec=np.zeros(n_s),
    )


def test_without_leftover_sky_recovers_large_5sigma_pedestal():
    """Median initialization + pedestal-free P0 recovers a 5-sigma (+25 ADU) sky pedestal."""
    from tael.pixel_field import Rung2NonAffineConfig, without_leftover_sky

    rng = np.random.default_rng(202705)
    n_s = 40
    yy, xx = np.mgrid[:51, :51]
    psf0 = np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 25) ** 2) / 2.2**2)
    psf0 /= psf0.sum()
    flux = np.linspace(2e4, 1.2e5, n_s)
    v_ped = flux[:, None, None] * psf0[None] + 25.0 + rng.normal(0.0, 5.0, (n_s, 51, 51))
    exp = _make_sky_test_exp(v_ped, np.ones((n_s, 51, 51), bool), flux, sky_std=5.0)
    out = without_leftover_sky(exp, Rung2NonAffineConfig(n_cg_p0=15), np.ones(n_s, bool))
    assert abs(float(np.mean(out.sky)) - 25.0) < 0.6
    assert float(np.std(out.sky)) < 0.5


def test_without_leftover_sky_leaves_masked_outskirts_stars_untouched():
    """Stars with 0 unmasked outskirts pixels get sky == 0 instead of -wing * flux."""
    from tael.pixel_field import Rung2NonAffineConfig, without_leftover_sky

    rng = np.random.default_rng(202706)
    n_s = 40
    yy, xx = np.mgrid[:51, :51]
    r = np.hypot(xx - 25, yy - 25)
    psf0 = np.exp(-0.5 * r**2 / 2.2**2)
    psf0 /= psf0.sum()
    flux = np.linspace(2e4, 1.2e5, n_s)
    masks = np.ones((n_s, 51, 51), bool)
    masks[:5, r > 18.0] = False
    vig = flux[:, None, None] * (psf0[None] + 2e-5 * (r > 18.0)[None]) + 1.0 + rng.normal(0.0, 2.0, (n_s, 51, 51))
    vig[~masks] = 0.0
    exp = _make_sky_test_exp(vig, masks, flux, sky_std=2.0)
    out = without_leftover_sky(exp, Rung2NonAffineConfig(n_cg_p0=15), np.ones(n_s, bool))
    np.testing.assert_array_equal(out.sky[:5], 0.0)
    assert abs(float(np.mean(out.sky[5:])) - 1.0) < 0.15


def test_without_leftover_sky_stable_under_uniform_flux():
    """Ridge regularization prevents polyfit explosion when all stars have identical flux."""
    from tael.pixel_field import Rung2NonAffineConfig, without_leftover_sky

    rng = np.random.default_rng(202707)
    n_s = 40
    yy, xx = np.mgrid[:51, :51]
    psf0 = np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 25) ** 2) / 2.2**2)
    psf0 /= psf0.sum()
    flux = np.full(n_s, 5e4)
    vig = flux[:, None, None] * psf0[None] + 1.5 + rng.normal(0.0, 3.0, (n_s, 51, 51))
    exp = _make_sky_test_exp(vig, np.ones((n_s, 51, 51), bool), flux, sky_std=3.0)
    out = without_leftover_sky(exp, Rung2NonAffineConfig(n_cg_p0=15), np.ones(n_s, bool))
    assert abs(float(np.mean(out.sky)) - 1.5) < 0.3
    assert float(np.std(out.sky)) < 0.3


def test_without_leftover_sky_keeps_stars_when_noiseless_zero_residual():
    """Noiseless two-flux stars have zero line-fit residual (off == 0) and must
    not be dropped by a strict off < 4 * median(off) cut."""
    from tael.pixel_field import Rung2NonAffineConfig, without_leftover_sky

    n_s = 40
    yy, xx = np.mgrid[:51, :51]
    r = np.hypot(xx - 25, yy - 25)
    psf0 = np.exp(-0.5 * r**2 / 2.2**2)
    psf0 /= psf0.sum()
    flux = np.r_[np.full(n_s // 2, 3e4), np.full(n_s // 2, 9e4)]
    vig = flux[:, None, None] * (psf0[None] + 2e-5 * (r > 18.0)[None]) + 1.0
    exp = _make_sky_test_exp(vig, np.ones((n_s, 51, 51), bool), flux, sky_std=2.0)
    out = without_leftover_sky(exp, Rung2NonAffineConfig(n_cg_p0=15), np.ones(n_s, bool))
    assert float(np.max(np.abs(out.sky - 1.0))) < 0.05


def test_fit_2d_bf_stamp_stage1_excludes_nonsingle_stars():
    """Non-single added stars carrying higher kurtosis do not leak into bf_2d_ortho."""
    import jax.numpy as jnp
    from tael import data as jdata
    from tael import pixel_field as pf
    from tael import render

    rng = np.random.default_rng(202713)
    n_nat, samp = 51, 0.7
    yy, xx = np.mgrid[:73, :73]
    r2_m = ((xx - 36) * samp) ** 2 + ((yy - 36) * samp) ** 2
    base = np.exp(-0.5 * r2_m / 1.8**2)
    base /= float(np.sum(render.render_lanczos_batch(jnp.asarray(base)[None], jnp.zeros((1, 2)), samp, n_nat, 7)))
    rho2 = r2_m / (1.8**2)
    kurt_mod = base * (rho2**2 - 4.0 * rho2 + 2.0) * np.exp(-0.15 * rho2)
    kurt_mod = render.orthogonalize_against_base6(kurt_mod, base)
    kurt_mod /= np.linalg.norm(kurt_mod)

    n_gold, n_add = 120, 120
    n = n_gold + n_add
    mag = np.r_[rng.uniform(18.5, 21.8, n_gold), rng.uniform(21.2, 22.2, n_add)]
    single = np.r_[np.ones(n_gold, bool), np.zeros(n_add, bool)]
    flux = 6e4 * 10.0 ** (-0.4 * (mag - 20.0))
    mods = np.broadcast_to(base[None], (n, 73, 73)).copy()
    mods[~single] += 0.08 * kurt_mod[None]
    offs = rng.uniform(-0.4, 0.4, (n, 2))
    st = np.asarray(render.render_lanczos_batch(jnp.asarray(mods), jnp.asarray(offs), samp, n_nat, 7))
    vig = (flux[:, None, None] * st + rng.normal(0.0, 5.0, st.shape)).astype(np.float32)

    exp = jdata.ExposureData(
        eid=42,
        vignets=vig,
        masks=np.ones((n, n_nat, n_nat), bool),
        sky_std=np.full(n, 5.0),
        gain=np.full(n, 1.6),
        offsets_fp=offs,
        pos_ccd=np.full((n, 2), 1000.0),
        u_fp=np.zeros(n),
        v_fp=np.zeros(n),
        fx=np.zeros(n),
        fy=np.zeros(n),
        xa=np.zeros(n),
        ya=np.zeros(n),
        ccd=np.zeros(n, np.int32),
        reserve=np.zeros(n, bool),
        acc=np.ones(n, bool),
        snr=flux / 50.0,
        mag=mag,
        ra=np.zeros(n),
        dec=np.zeros(n),
        single=single,
    )
    cfg = pf.Rung2NonAffineConfig(
        use_brighter_fatter=True, bf_2d_stage1=True, n_pcg_pass1=10, n_pcg_pass2=8, n_irls=1
    )
    res = pf.fit_rung2_nonaffine_exposure(exp, cfg)
    proj = abs(float(np.sum(res["bf_2d_ortho"] * kurt_mod)))
    assert proj < 1e-3, f"Non-single kurtosis leaked into bf_2d_ortho: proj={proj:.4e}"


def test_spatial_prior_eig_uses_exact_degree10_quadrature():
    """_get_spatial_prior_eig integrates the degree-2 x degree-8 product exactly
    (6-point Gauss-Legendre matches 8-point to < 1e-13)."""
    from tael import pixel_field as pf
    from tael import psfex_reg as R

    ccd_sh = (0.0027, 0.0015, 0.00088)
    ccd_sz = (0.023, 0.0080, 0.0047)
    fp_rms = 0.10
    V_sh, lam_sh, _, _ = pf._get_spatial_prior_eig(ccd_sh, ccd_sz, fp_rms)
    V_np, lam_np = np.asarray(V_sh), np.asarray(lam_sh)
    P_got = (V_np * (1.0 / lam_np)[None, :]) @ V_np.T

    nd, wt = np.polynomial.legendre.leggauss(8)
    uu, vv = (a.ravel() for a in np.meshgrid(nd, nd))
    proj = R.ortho_design(uu, vv) * (np.outer(wt, wt).ravel() / 4.0)[:, None]
    modes = []
    for c in range(40):
        cx, cy = R.ccd_center_fp(c)
        modes.append(proj.T @ R.focal_plane_poly(cx + R.LX * uu, cy + R.LY * vv))
    Phi = np.concatenate(modes, axis=0) * fp_rms
    c0, l0, q0 = ccd_sh
    d_diag = np.tile([c0, l0, l0, q0, q0, q0], 40) ** 2 + 1e-10
    P_ref = Phi @ Phi.T + np.diag(d_diag)
    assert float(np.max(np.abs(P_got - P_ref))) < 1e-13


def test_fit_rung2_nonaffine_exposure_populates_t_ref_in_star_meta():
    """fit_rung2_nonaffine_exposure writes positive t_ref into star_meta so
    rebuild_exposure_precision(..., size_units='T') succeeds directly."""
    import jax.numpy as jnp
    from tael import data as jdata
    from tael import pixel_field as pf
    from tael import render
    from tael import star_fit

    rng = np.random.default_rng(202715)
    n_nat, samp = 51, 0.7
    yy, xx = np.mgrid[:73, :73]
    base = np.exp(-0.5 * (((xx - 36) * samp) ** 2 + ((yy - 36) * samp) ** 2) / 1.8**2)
    base /= float(np.sum(render.render_lanczos_batch(jnp.asarray(base)[None], jnp.zeros((1, 2)), samp, n_nat, 7)))
    n = 36
    offs = rng.uniform(-0.4, 0.4, (n, 2))
    st = np.asarray(render.render_lanczos_batch(jnp.broadcast_to(jnp.asarray(base)[None], (n, 73, 73)), jnp.asarray(offs), samp, n_nat, 7))
    vig = (6e4 * st + rng.normal(0.0, 5.0, st.shape)).astype(np.float32)
    x = rng.uniform(200, 1800, n)
    y = rng.uniform(200, 4400, n)
    exp = jdata.ExposureData(
        eid=7,
        vignets=vig,
        masks=np.ones((n, n_nat, n_nat), bool),
        sky_std=np.full(n, 5.0),
        gain=np.full(n, 1.6),
        offsets_fp=offs,
        pos_ccd=np.column_stack([x, y]),
        u_fp=(x - 1024.5) / 1024.0,
        v_fp=(y - 2306.5) / 2306.0,
        fx=x,
        fy=y,
        xa=x * jdata.ARCMIN,
        ya=y * jdata.ARCMIN,
        ccd=np.full(n, 22, np.int32),
        reserve=np.zeros(n, bool),
        acc=np.ones(n, bool),
        snr=np.full(n, 150.0),
        mag=np.full(n, 20.0),
        ra=np.zeros(n),
        dec=np.zeros(n),
    )
    cfg = pf.Rung2NonAffineConfig(use_brighter_fatter=False, n_pcg_pass1=8, n_pcg_pass2=6, n_irls=1)
    fit = pf.fit_rung2_nonaffine_exposure(exp, cfg)
    table, meta = fit["star_fit"]
    assert np.isfinite(meta["t_ref"]) and meta["t_ref"] > 0.0
    P, u = star_fit.rebuild_exposure_precision(table, meta, size_units="T")
    assert P.shape == (3, len(table["CCD_NB"]), len(table["CCD_NB"]))
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(u))


def test_p0_cg_solver_converges_on_high_snr_low_sky_stars():
    """Jacobi-preconditioned CG in solve_weighted_pixel_image_cg_with_mats converges
    at default n_cg_p0=30 even under 300x core-to-wing variance contrast (no +28% P0 blur)."""
    import jax.numpy as jnp
    from tael import data as jdata
    from tael import pixel_field as pf
    from tael import render

    rng = np.random.default_rng(202716)
    n_nat, samp = 51, 0.7
    yy, xx = np.mgrid[:73, :73]
    xm, ym = (xx - 36) * samp, (yy - 36) * samp
    alpha = 3.2 / (2.0 * math.sqrt(2.0 ** (1.0 / 3.0) - 1.0))
    base = (1.0 + (xm**2 + ym**2) / alpha**2) ** (-3.0)
    base_nat = np.asarray(render.render_lanczos_batch(jnp.asarray(base)[None], jnp.zeros((1, 2)), samp, n_nat, 7)[0])
    s_nat = float(base_nat.sum())
    base = base / s_nat
    base_nat = base_nat / s_nat
    T_true = float(render.jax_adaptive_moments(jnp.asarray(base_nat)[None])[2][0])

    n = 48
    offs = rng.uniform(-0.45, 0.45, (n, 2))
    st = np.asarray(render.render_lanczos_batch(jnp.broadcast_to(jnp.asarray(base)[None], (n, 73, 73)), jnp.asarray(offs), samp, n_nat, 7))
    flux = 1e5 * 10.0 ** (-0.4 * (rng.uniform(18.6, 21.8, n) - 20.0))
    vig = (flux[:, None, None] * st).astype(np.float32)

    exp = jdata.ExposureData(
        eid=99,
        vignets=vig,
        masks=np.ones((n, n_nat, n_nat), bool),
        sky_std=np.full(n, 3.0),
        gain=np.full(n, 1.585),
        offsets_fp=offs,
        pos_ccd=np.full((n, 2), 1000.0),
        u_fp=np.zeros(n),
        v_fp=np.zeros(n),
        fx=np.zeros(n),
        fy=np.zeros(n),
        xa=np.zeros(n),
        ya=np.zeros(n),
        ccd=np.full(n, 22, np.int32),
        reserve=np.zeros(n, bool),
        acc=np.ones(n, bool),
        snr=np.full(n, 300.0),
        mag=np.full(n, 20.0),
        ra=np.zeros(n),
        dec=np.zeros(n),
    )
    cfg = pf.Rung2NonAffineConfig()
    m = pf._fit_mean_psf(exp, cfg, np.ones(n, bool))
    T_p0 = float(render.jax_adaptive_moments(m["p0_nat"])[2][0])
    rel_l2 = float(np.linalg.norm(np.asarray(m["P0"]) - base) / np.linalg.norm(base))
    assert abs(T_p0 / T_true - 1.0) < 0.02, f"P0 size biased: T_p0={T_p0:.4f} vs T_true={T_true:.4f}"
    assert rel_l2 < 0.02, f"P0 L2 error too large: {rel_l2:.4f}"


def test_first_stage_combine_excludes_exact_upper_edge(tmp_path):
    """Pairs at r >= EDGES[-1] returned by cKDTree.query_pairs do not crash
    different-exposure binning or leak into different-exposure bin 0."""
    from tael import first_stage as fs

    # Real-sky pair where cKDTree.query_pairs(EDGES[-1]*ARCMIN) returns (0, 1)
    # while ||x0 - x1|| / ARCMIN == 20.000000000000004 >= EDGES[-1].
    ra0, ra1 = 10.0, 10.333333803423734
    f1, f2 = tmp_path / "e0.npz", tmp_path / "e1.npz"
    for fp, ra in ((f1, ra0), (f2, ra1)):
        np.savez(
            fp,
            star=np.array([[0.01, 0.0, 0.0]]),
            refit=np.array([[0.002, 0.0, 0.0]]),
            algebra=np.array([[0.001, 0.0, 0.0]]),
            fold=np.array([0]),
            weight=np.array([1.0]),
            ra=np.array([ra]),
            dec=np.array([0.0]),
        )
    res_diff = fs.combine([f1, f2])
    assert np.all(np.isnan(res_diff["refit"]))

    f_same, f_other = tmp_path / "same.npz", tmp_path / "other.npz"
    np.savez(
        f_same,
        star=np.array([[0.01, 0.0, 0.0], [0.01, 0.0, 0.0]]),
        refit=np.array([[0.01, 0.0, 0.0], [0.01, 0.0, 0.0]]),
        algebra=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        fold=np.array([0, 0]),
        weight=np.array([1.0, 1.0]),
        ra=np.array([ra0, ra1]),
        dec=np.array([0.0, 0.0]),
    )
    np.savez(
        f_other,
        star=np.array([[0.01, 0.0, 0.0]]),
        refit=np.array([[0.0, 0.0, 0.0]]),
        algebra=np.array([[0.0, 0.0, 0.0]]),
        fold=np.array([0]),
        weight=np.array([1.0]),
        ra=np.array([50.0]),
        dec=np.array([0.0]),
    )
    res_same = fs.combine([f_same, f_other])
    assert np.isnan(res_same["refit"][1, 0, 0])


def test_first_stage_refit_exposure_invariant_to_leftover_sky_pedestal():
    """refit_exposure measures star moments on sky-subtracted clean_vignets,
    matching the zero-pedestal result even under a +20 ADU sky pedestal."""
    from dataclasses import replace
    import jax.numpy as jnp
    from tael import data as jdata
    from tael import first_stage as fs
    from tael import pixel_field as pf
    from tael import render

    rng = np.random.default_rng(202717)
    n_nat, samp = 51, 0.7
    yy, xx = np.mgrid[:73, :73]
    base = np.exp(-0.5 * (((xx - 36) * samp) ** 2 + ((yy - 36) * samp) ** 2) / 1.9**2)
    base /= float(np.sum(render.render_lanczos_batch(jnp.asarray(base)[None], jnp.zeros((1, 2)), samp, n_nat, 7)))
    n = 30
    offs = rng.uniform(-0.35, 0.35, (n, 2))
    st = np.asarray(render.render_lanczos_batch(jnp.broadcast_to(jnp.asarray(base)[None], (n, 73, 73)), jnp.asarray(offs), samp, n_nat, 7))
    flux = rng.uniform(3e4, 8e4, n)
    vig_zero = (flux[:, None, None] * st + rng.normal(0.0, 4.0, st.shape)).astype(np.float32)
    vig_ped = (vig_zero + 20.0).astype(np.float32)
    x = rng.uniform(200, 1800, n)
    y = rng.uniform(200, 4400, n)

    base_exp = jdata.ExposureData(
        eid=12,
        vignets=vig_zero,
        masks=np.ones((n, n_nat, n_nat), bool),
        sky_std=np.full(n, 4.0),
        gain=np.full(n, 1.6),
        offsets_fp=offs,
        pos_ccd=np.column_stack([x, y]),
        u_fp=(x - 1024.5) / 1024.0,
        v_fp=(y - 2306.5) / 2306.0,
        fx=x,
        fy=y,
        xa=x * jdata.ARCMIN,
        ya=y * jdata.ARCMIN,
        ccd=np.full(n, 22, np.int32),
        reserve=np.zeros(n, bool),
        acc=np.ones(n, bool),
        snr=np.full(n, 150.0),
        mag=np.full(n, 20.0),
        ra=np.zeros(n),
        dec=np.zeros(n),
    )
    cfg = pf.Rung2NonAffineConfig(use_brighter_fatter=False, n_pcg_pass1=8, n_pcg_pass2=6, n_irls=1)
    fold = np.arange(n) % 2  # 2 folds for speed
    star0, refit0, alg0, use0 = fs.refit_exposure(replace(base_exp), cfg, fold)
    star_p, refit_p, alg_p, use_p = fs.refit_exposure(replace(base_exp, vignets=vig_ped), cfg, fold)

    both = use0 & use_p
    assert int(np.sum(both)) >= 24
    assert abs(float(np.median(star_p[both, 2] - star0[both, 2]))) < 0.01
    assert abs(float(np.median(refit_p[both, 2]))) < 0.02
    assert abs(float(np.median(alg_p[both, 2]))) < 0.02


def test_examples_simulated_psf_uses_valid_chromatic_header_cards():
    """examples/simulated_psf.py constructs real JPSF_TZ2/DU1/DU2/TPS header cards
    that yield nonzero pure-DCR chromatic shifts (not nonexistent JPSF_ZE/PA/S0)."""
    import tael
    from tael.colour_term import V_DCR_REF_ARCSEC2, evaluate_chromatic_3_from_header

    repo_root = Path(tael.__file__).resolve().parents[2]
    example_path = repo_root / "examples" / "simulated_psf.py"
    src = example_path.read_text()
    for bad_card in ("JPSF_ZE", "JPSF_PA", "JPSF_S0"):
        assert bad_card not in src, f"Nonexistent header card {bad_card} in {example_path}"
    for req_card in ("JPSF_TZ2", "JPSF_DU1", "JPSF_DU2", "JPSF_TPS"):
        assert req_card in src, f"Missing chromatic card {req_card} in {example_path}"

    # Execute the header construction inside main()'s AST block and check pure DCR shift
    tree = ast.parse(src)
    hdr_assign = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "hdr" for t in node.targets
        ):
            hdr_assign = node
            break
    assert hdr_assign is not None
    ns = {"fits": fits, "np": np, "V_DCR_REF_ARCSEC2": V_DCR_REF_ARCSEC2, "zenith_rad": np.deg2rad(30.0), "parang_rad": np.deg2rad(35.0), "t_psf_arcsec2": 2.0 * (0.72 / 2.3548200450309493) ** 2}
    exec(compile(ast.Module(body=[hdr_assign], type_ignores=[]), str(example_path), "exec"), ns)
    hdr = ns["hdr"]
    rbl = float(hdr["JPSF_RBL"])
    rvd = float(hdr["JPSF_RVD"])
    d3_dcr = evaluate_chromatic_3_from_header(
        hdr, np.array([rbl]), np.array([rvd + 1e-3]), np.array([True]), np.array([0.0]), np.array([0.0])
    )[0]
    assert np.all(np.abs(d3_dcr) > 1e-4), f"Pure DCR shift silently zero: {d3_dcr}"
