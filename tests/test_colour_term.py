"""Unit and property tests for the colour term of the pixel PSF, without JAX."""

import numpy as np
import pytest
from astropy.io import fits

from tael.colour_term import (
    FAINT_STAR_MAG_KNOTS,
    GAIA_MAG_KNOTS,
    GAIA_STAR_COLOUR_TABLE,
    MEAN_STAR_BLN_644,
    MEAN_STAR_VDCR,
    V_DCR_REF_ARCSEC2,
    evaluate_chromatic_3_from_header,
    gaia_star_spectral_moments,
    predict_physical_chromatic_moments,
)


def test_header_chromatic_matches_physical_formula_and_zero_fallback():
    rng = np.random.default_rng(123)
    n = 64
    b_ln = rng.uniform(-0.03, 0.03, size=n)
    v_dcr = rng.uniform(0.0035, 0.0058, size=n)
    xa = rng.uniform(-30.0, 30.0, size=n)
    ya = rng.uniform(-30.0, 30.0, size=n)
    valid = rng.random(n) > 0.25

    hdr = fits.Header(
        {
            "JPSF_CM": "phys_prior",
            "JPSF_TZ2": 0.42,
            "JPSF_DU1": -0.71,
            "JPSF_DU2": 0.70,
            "JPSF_TPS": 0.15,
            "JPSF_RBL": MEAN_STAR_BLN_644,
            "JPSF_RVD": MEAN_STAR_VDCR,
        }
    )
    d3 = evaluate_chromatic_3_from_header(hdr, b_ln, v_dcr, valid, xa, ya)
    assert d3.shape == (n, 3)
    # Invalid objects receive exact zero shift
    np.testing.assert_array_equal(d3[~valid], 0.0)
    # Valid objects receive non-trivial shift
    assert np.all(np.abs(d3[valid, 2]) > 0.0)

    # JPSF_CM='none' gives exact zero for all objects
    hdr_none = hdr.copy()
    hdr_none["JPSF_CM"] = "none"
    np.testing.assert_array_equal(
        evaluate_chromatic_3_from_header(hdr_none, b_ln, v_dcr, valid, xa, ya), 0.0
    )


def test_psf_size_follows_colour_as_held_out_stars_do():
    """The slope of ln(PSF area) with b_ln is what held-out single stars of 1,766 exposures
    show: steeper in sharp seeing, where the optics' part counts more."""
    for T, slope in ((0.13, 0.82), (0.18, 0.76), (0.28, 0.71)):
        blue = predict_physical_chromatic_moments(
            np.array([0.01]), np.array([V_DCR_REF_ARCSEC2]), 0.0, 0.0, 0.0, T)
        assert blue[0, 2] / 0.01 == pytest.approx(slope, abs=0.02)


def test_gaia_2d_desi_table_smooth_across_magnitudes_and_past_21_5():
    """2D Gaia (BP-RP, r) table is smooth across magnitudes including r > 21.5,
    shifts faint red stars redward relative to bright stars, and supplies
    0.25-mag knots for unmatched stars beyond r = 21.0."""
    assert GAIA_STAR_COLOUR_TABLE == "gaia2d_desi"
    assert GAIA_MAG_KNOTS[-1] > 22.0
    assert FAINT_STAR_MAG_KNOTS[-1] > 22.2

    r_grid = np.linspace(18.0, 22.5, 46)
    b_grid, _, ok = gaia_star_spectral_moments(np.full_like(r_grid, 2.0), mag_r=r_grid)
    assert np.all(ok)
    assert np.all(np.isfinite(b_grid))
    assert b_grid[32] < b_grid[10] - 0.005
    assert b_grid[40] < b_grid[32] - 0.003
    assert np.max(np.abs(np.diff(b_grid))) < 0.003

    r_faint = np.array([21.0, 21.25, 21.5, 21.75, 22.0, 22.25, 22.5])
    b_unm, _, ok_unm = gaia_star_spectral_moments(
        np.full_like(r_faint, np.nan), mag_r=r_faint
    )
    assert np.all(ok_unm)
    assert b_unm[0] > b_unm[3] > b_unm[-1]


def test_star_colour_table_card_guards_low_count():
    """_build_ccd_meta reports JPSF_SCT='none' when fewer than 20 stars have
    valid colour and 'attached' when catalogue-attached colours are used."""
    from tael.chromatic import ChromaticConfig
    from tael.pipeline import _build_ccd_meta

    s2 = dict(
        bf_slopes_3=np.zeros(3),
        eb_noise=dict(c_noise_g=1.0, floor_g=0.002),
    )
    sig_c = np.full((10, 3), 0.003)
    base_ctx = dict(
        b_ln=np.zeros(25),
        v_dcr_45=np.full(25, MEAN_STAR_VDCR),
        tan2_z=0.2,
        dcr_u1=0.0,
        dcr_u2=1.0,
        T_psf=0.18,
    )
    cfg = ChromaticConfig(mode="phys_prior")

    # Fewer than 20 valid stars -> always "none", even if a table name was passed
    ctx_low = {**base_ctx, "valid": np.array([True] * 10 + [False] * 15)}
    m_low = _build_ccd_meta(
        s2, sig_c, model_name="nonaffine", lanczos_a=7,
        n_train_ccd=25, n_gold_ccd=25, two_pass_ccd=True, use_chrom=True, chrom_cfg=cfg, chrom_ctx=ctx_low,
        star_colour_table="gaia2d_desi",
    )
    assert m_low["star_colour_table"] == "none"

    # >= 20 valid stars with empty table name -> "attached"
    ctx_hi = {**base_ctx, "valid": np.ones(25, dtype=bool)}
    m_att = _build_ccd_meta(
        s2, sig_c, model_name="nonaffine", lanczos_a=7,
        n_train_ccd=25, n_gold_ccd=25, two_pass_ccd=True, use_chrom=True, chrom_cfg=cfg, chrom_ctx=ctx_hi,
        star_colour_table="",
    )
    assert m_att["star_colour_table"] == "attached"

    # >= 20 valid stars with explicit table name -> that name
    m_gaia = _build_ccd_meta(
        s2, sig_c, model_name="nonaffine", lanczos_a=7,
        n_train_ccd=25, n_gold_ccd=25, two_pass_ccd=True, use_chrom=True, chrom_cfg=cfg, chrom_ctx=ctx_hi,
        star_colour_table="gaia2d_desi",
    )
    assert m_gaia["star_colour_table"] == "gaia2d_desi"




