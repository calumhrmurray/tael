"""Regression tests for the six origin/hsc-camera multi-camera bugs."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from tael import colour_term as ct
from tael import evaluate as ev
from tael import gp_kernel as gk
from tael import pipeline as pipe
from tael import psfex_reg as R
from tael import star_field as sf
from tael import star_fit as sf_fit
from tael.camera import HSC, MEGACAM
from tael.chromatic import REF_BLN_MEAN_PSF_STAR, REF_VDCR_MEAN_PSF_STAR
from tael.visit_file import read_visit_psf, write_visit_psf


def _write_hsc_psf(
    path,
    *,
    ccd: int = 102,
    band: str = "g",
    chrom_mode: str = "none",
    sf_grid: np.ndarray | None = None,
    sf_stamps: np.ndarray | None = None,
):
    n_mod = 25
    yy, xx = np.mgrid[:n_mod, :n_mod]
    c = n_mod // 2
    p0 = np.exp(-0.5 * ((xx - c) ** 2 + (yy - c) ** 2) / (2.5**2))
    p0 /= p0.sum()
    basis = np.zeros((6, n_mod, n_mod), dtype=np.float32)
    basis[0] = p0.astype(np.float32)

    col = fits.Column(
        name="PSF_MASK",
        format=f"{basis.size}E",
        dim=f"({n_mod},{n_mod},6)",
        array=basis[None, ...],
    )
    tbhdu = fits.BinTableHDU.from_columns([col], name="PSF_DATA")
    hdr = tbhdu.header
    hdr["POLNAXIS"] = 2
    hdr["POLNGRP"] = 1
    hdr["POLDEG1"] = 2
    hdr["POLNAME1"] = "XWIN_IMAGE"
    hdr["POLNAME2"] = "YWIN_IMAGE"
    hdr["POLGRP1"] = 1
    hdr["POLGRP2"] = 1
    hdr["POLZERO1"] = HSC.xc
    hdr["POLSCAL1"] = HSC.lx
    hdr["POLZERO2"] = HSC.yc
    hdr["POLSCAL2"] = HSC.ly
    hdr["PSF_SAMP"] = 1.0
    hdr["ACCEPTED"] = 50
    hdr["CHI2"] = 1.0
    hdr["JPSF_CAM"] = "hsc"
    if chrom_mode != "none":
        hdr["JPSF_CM"] = chrom_mode
        hdr["JPSF_BND"] = band
        hdr["JPSF_TZ2"] = 0.0
        hdr["JPSF_DU1"] = 0.0
        hdr["JPSF_DU2"] = 0.0
        hdr["JPSF_TPS"] = 0.20
        hdr["JPSF_RBL"] = ct.HSC_G_BLN_REF if band == "g" else ct.HSC_Z_BLN_REF
        hdr["JPSF_RVD"] = (
            ct.HSC_G_VDCR_REF_ARCSEC2 if band == "g" else ct.HSC_Z_VDCR_REF_ARCSEC2
        )

    if sf_grid is None:
        sf_grid = np.zeros((4, 3, sf.GRID_NY, sf.GRID_NX), dtype=np.float32)
    if sf_stamps is None:
        sf_stamps = np.zeros((3, n_mod, n_mod), dtype=np.float32)
        sf_stamps[0, c, c] = 1.0
        sf_stamps[2, c, c] = 1.0

    fits.HDUList(
        [
            fits.PrimaryHDU(),
            tbhdu,
            fits.ImageHDU(sf_grid.astype(np.float32), name="STAR_FIELD"),
            fits.ImageHDU(sf_stamps.astype(np.float32), name="STAR_FIELD_STAMPS"),
        ]
    ).writeto(path, overwrite=True)


def test_eval_star_field_uses_hsc_polzero_no_219px_shift(tmp_path):
    """_eval_star_field must use header POLZERO/POLSCAL (or camera), not MegaCam defaults."""
    sf_grid = np.zeros((4, 3, sf.GRID_NY, sf.GRID_NX), dtype=np.float64)
    v_nodes = np.linspace(-1.0, 1.0, sf.GRID_NY)
    sf_grid[:, 0, :, :] = v_nodes[:, None]

    psf_path = tmp_path / "hsc-262188-50.psf"
    _write_hsc_psf(psf_path, ccd=50, sf_grid=sf_grid)

    # Evaluate at HSC CCD center y = HSC.yc = 2087.5 -> v_loc = 0.0 -> STAR_FIELD value == 0.0.
    # Unfixed MegaCam default (yc=2306.5) shifts by 219 px and gives ~ -0.095.
    pos = np.array([[HSC.xc, HSC.yc], [HSC.xc, HSC.yc + 0.5 * HSC.ly]])
    with fits.open(psf_path) as hdul:
        corr = ev.star_field_stamps(hdul, pos, slot=ev.GALAXY_SLOT)
    c = corr.shape[-1] // 2
    assert corr[0, c, c] == pytest.approx(0.0, abs=1e-6)
    assert corr[1, c, c] == pytest.approx(0.5, abs=1e-6)

    # Also check legacy HSC .psf header that omits JPSF_CAM and only carries POLZERO/POLSCAL.
    with fits.open(psf_path, mode="update") as hdul:
        del hdul[1].header["JPSF_CAM"]
    with fits.open(psf_path) as hdul:
        corr_legacy = ev.star_field_stamps(hdul, pos, slot=ev.GALAXY_SLOT)
    assert corr_legacy[0, c, c] == pytest.approx(0.0, abs=1e-6)
    assert corr_legacy[1, c, c] == pytest.approx(0.5, abs=1e-6)


def test_focal_plane_arcmin_and_evaluate_psfex_chrom_sed_on_hsc_ccds(tmp_path):
    """focal_plane_arcmin and evaluate_psfex(..., chrom_sed=...) must support HSC CCDs 0..103."""
    pos_center = np.array([[HSC.xc, HSC.yc]])
    xa_102, ya_102 = ct.focal_plane_arcmin(102, pos_center, camera=HSC)
    cx, cy = HSC.ccd_center_fp(102)
    assert xa_102[0] == pytest.approx(cx * HSC.arcmin_per_pix, abs=1e-12)
    assert ya_102[0] == pytest.approx(cy * HSC.arcmin_per_pix, abs=1e-12)

    # CCD 10 exists on both cameras, but coordinates differ by camera geometry.
    xa_mc, ya_mc = ct.focal_plane_arcmin(10, pos_center, camera=MEGACAM)
    xa_hsc, ya_hsc = ct.focal_plane_arcmin(10, pos_center, camera=HSC)
    assert np.hypot(xa_mc[0] - xa_hsc[0], ya_mc[0] - ya_hsc[0]) > 5.0

    # End-to-end evaluate_psfex with chrom_sed on HSC CCD 102 (would crash on MegaCam table).
    psf_path = tmp_path / "hsc-262188-102.psf"
    _write_hsc_psf(psf_path, ccd=102, band="g", chrom_mode="phys_prior")
    db = 0.02
    b_ln = np.array([ct.HSC_G_BLN_REF + db])
    v_dcr = np.array([ct.HSC_G_VDCR_REF_ARCSEC2])
    c_val = np.array([True])

    st_achrom = ev.evaluate_psfex(
        str(psf_path), pos_center, star_thresh=1, chi2_thresh=10.0
    )
    st_chrom = ev.evaluate_psfex(
        str(psf_path),
        pos_center,
        star_thresh=1,
        chi2_thresh=10.0,
        chrom_sed=(b_ln, v_dcr, c_val),
    )
    expected_dlnT = (ct.HSC_G_VISIT_P_SEE + ct.HSC_G_VISIT_DT_OPT_ARCSEC2 / 0.20) * db
    c = st_chrom.shape[-1] // 2
    assert (st_chrom[0, c, c] - st_achrom[0, c, c]) == pytest.approx(
        expected_dlnT, rel=1e-5
    )


def test_rebuild_exposure_precision_hsc_all_ccds_and_header_camera(tmp_path):
    """STAR_FIT header records camera and rebuild_exposure_precision works on HSC CCDs >= 40."""
    rng = np.random.default_rng(17)
    ccds = np.array([0, 0, 50, 50, 102, 102], dtype=np.int32)
    n = len(ccds)
    x = rng.uniform(200.0, 1800.0, size=n)
    y = rng.uniform(300.0, 3800.0, size=n)
    y_val = rng.normal(0.0, 0.01, size=(n, 3))
    n_var = rng.uniform(1e-5, 5e-5, size=(n, 3))
    loo = np.zeros((n, 3))

    meta = sf_fit.make_kernel_meta(
        kernel="aniso_exp",
        p_shape=gk.STAR_FIELD_SHAPE_PARAMS,
        p_size=gk.STAR_FIELD_SIZE_PARAMS,
        has_reserve=False,
        n_stars=n,
        t_ref=0.20,
        camera="hsc",
    )
    assert meta["camera"] == "hsc"

    # Round-trip through STAR_FIT FITS HDU
    tbl = sf_fit.make_star_fit_table(
        x=x,
        y=y,
        ra=np.zeros(n),
        dec=np.zeros(n),
        snr=np.full(n, 100.0),
        mag=np.full(n, 20.0),
        y_val=y_val,
        n_var=n_var,
        loo_shift=loo,
        single=np.ones(n, dtype=np.int16),
    )
    hdul = fits.HDUList([fits.PrimaryHDU()])
    sf_fit.write_star_fit(hdul, tbl, meta, ccd=102)
    assert hdul[sf_fit.STAR_FIT_HDU].header["SF_CAM"] == "hsc"
    parsed = sf_fit.read_star_fit_header(hdul[sf_fit.STAR_FIT_HDU].header)
    assert parsed["camera"] == "hsc"

    # Rebuild precision matrix and compare against direct HSC geometry covariance
    stars = np.empty(n, dtype=sf_fit.EXPOSURE_STAR_FIT_DTYPE)
    for name in tbl.dtype.names:
        stars[name] = tbl[name]
    stars["CCD_NB"] = ccds
    P, u = sf_fit.rebuild_exposure_precision(stars, parsed)
    assert P.shape == (3, n, n)
    assert u.shape == (3, n)
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(u))

    # Build expected K_shape directly via HSC CameraGeometry
    u_l, v_l = HSC.ccd_coordinates(np.column_stack([x, y]))
    u_fp, v_fp, fx, fy = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i, c in enumerate(ccds):
        uf, vf = HSC.local_uv_to_fp_uv(int(c), u_l[i : i + 1], v_l[i : i + 1])
        cx, cy = HSC.ccd_center_fp(int(c))
        lx, ly = HSC.ccd_half_size_fp(int(c))
        u_fp[i], v_fp[i] = uf[0], vf[0]
        fx[i], fy[i] = cx + uf[0] * lx, cy + vf[0] * ly
    geom = gk.build_geometry_arrays(
        fx, fy, u_fp, v_fp, ccds, fx * HSC.arcmin_per_pix, fy * HSC.arcmin_per_pix, camera=HSC
    )
    c0, l0, q0, amp0 = np.exp(meta["p_shape"][:4])
    rms2 = np.array([c0 * c0, l0 * l0, l0 * l0, q0 * q0, q0 * q0, q0 * q0])
    same = (ccds[:, None] == ccds[None, :]).astype(float)
    s = sf_fit._aniso_distance_np(
        geom["xy"], geom["xy"], meta["p_shape"][4], meta["p_shape"][5], meta["p_shape"][6]
    )
    K_exp = geom["poly"] @ geom["poly"].T + same * ((geom["modes"] * rms2) @ geom["modes"].T) + amp0 * amp0 * np.exp(-s)
    C_exp = K_exp + np.diag(n_var[:, 0])
    np.testing.assert_allclose(P[0] @ C_exp, np.eye(n), atol=1e-8)


def test_hsc_chrom_reference_fallback_and_vdcr_ref():
    """HSC chromatic fallback must stay on the HSC band scale, never MegaCam r."""
    cfg_g = pipe.hsc_nonaffine_config("g")
    cfg_z = pipe.hsc_nonaffine_config("z")
    cfg_mc = pipe.default_nonaffine_config("phys_prior")

    assert cfg_g.chromatic.ref_v_dcr_45 == pytest.approx(ct.HSC_G_VDCR_REF_ARCSEC2)
    assert cfg_z.chromatic.ref_v_dcr_45 == pytest.approx(ct.HSC_Z_VDCR_REF_ARCSEC2)
    assert cfg_g.chromatic.ref_v_dcr_45 != pytest.approx(ct.V_DCR_REF_ARCSEC2)
    assert cfg_z.chromatic.ref_v_dcr_45 != pytest.approx(ct.V_DCR_REF_ARCSEC2)

    low_ctx = {"valid": np.array([True] * 5 + [False] * 30)}
    ref_b_g, ref_v_g = pipe._chrom_reference_for_stars(low_ctx, cfg_g.chromatic, True)
    assert ref_b_g == pytest.approx(ct.HSC_G_BLN_REF)
    assert ref_v_g == pytest.approx(ct.HSC_G_VDCR_REF_ARCSEC2)

    ref_b_z, ref_v_z = pipe._chrom_reference_for_stars(low_ctx, cfg_z.chromatic, True)
    assert ref_b_z == pytest.approx(ct.HSC_Z_BLN_REF)
    assert ref_v_z == pytest.approx(ct.HSC_Z_VDCR_REF_ARCSEC2)

    # MegaCam fallback remains the UNIONS r-band mean PSF star.
    ref_b_mc, ref_v_mc = pipe._chrom_reference_for_stars(low_ctx, cfg_mc.chromatic, True)
    assert ref_b_mc == pytest.approx(REF_BLN_MEAN_PSF_STAR)
    assert ref_v_mc == pytest.approx(REF_VDCR_MEAN_PSF_STAR)


def test_visit_file_roundtrip_metadata_parent_dir_numpy_scalars_and_empty(tmp_path):
    """write_visit_psf / read_visit_psf preserve meta/visit/band/about, create parents, handle NumPy scalars and empty visits."""
    chip_entry = {
        "B_loc": np.ones((6, 11, 11), dtype=np.float64),
        "grid": np.zeros((4, 3, sf.GRID_NY, sf.GRID_NX), dtype=np.float64),
        "stamps": np.ones((3, 11, 11), dtype=np.float64),
        "n_train": 42,
        "chi2": 1.15,
        "sampling": 0.7,
        "lanczos_a": 7,
        "fwhm_pix": 3.5,
        "camera": "hsc",
        "polzero1": HSC.xc,
        "polscal1": HSC.lx,
        "polzero2": HSC.yc,
        "polscal2": HSC.ly,
        "meta": {"model": "rung2_nonaffine", "bf_t": np.float64(-0.012)},
    }
    nested = tmp_path / "missing_parent" / "sub" / "visit_262188.npz"
    write_visit_psf(
        nested,
        np.int64(262188),
        "g",
        {50: chip_entry},
        n_stars=np.int64(1234),
        seeing_arcsec=np.float32(0.75),
        streamed=np.bool_(True),
    )
    assert nested.exists()
    assert not list(nested.parent.glob("*.part.npz"))

    back, info = read_visit_psf(nested, return_info=True)
    assert info["visit"] == 262188
    assert info["band"] == "g"
    assert info["about"]["n_stars"] == 1234
    assert info["about"]["seeing_arcsec"] == pytest.approx(0.75, abs=1e-6)
    assert info["about"]["streamed"] is True
    assert back[50]["visit"] == 262188
    assert back[50]["band"] == "g"
    assert back[50]["about"]["n_stars"] == 1234
    assert back[50]["meta"]["model"] == "rung2_nonaffine"
    assert back[50]["meta"]["bf_t"] == pytest.approx(-0.012)

    # Empty chips={} must not raise IndexError and must preserve visit metadata.
    empty_path = tmp_path / "empty_parent" / "visit_999.npz"
    write_visit_psf(empty_path, 999, "z", {}, status="empty", count=np.int32(0))
    empty_chips, empty_info = read_visit_psf(empty_path, return_info=True)
    assert empty_chips == {}
    assert empty_info == {"visit": 999, "band": "z", "about": {"status": "empty", "count": 0}}
    from tael.visit_file import read_visit_psf_info

    header_info = read_visit_psf_info(empty_path)
    assert header_info["chips"] == []
    assert header_info["about"]["count"] == 0


def test_star_field_rotated_chip_convention_documented_and_exact():
    """Verify star_field documents HSC rotated chips 100-103 and 0- vs 1-indexed pixels,
    and that rotated derivative stamps match focal-plane -> local stamp perturbations."""
    doc = sf.__doc__ or ""
    assert "100" in doc and "103" in doc
    assert "0-indexed" in doc and "1-indexed" in doc

    n = 21
    yy, xx = np.mgrid[:n, :n] - n // 2
    sig = 2.2
    p0 = np.exp(-0.5 * (xx * xx + yy * yy) / (sig**2))
    p0 /= p0.sum()
    dg1_fp = ((xx * xx - yy * yy) / (sig**2)) * p0
    dg1_loc_from_fp = HSC.rotate_stamp_to_local(dg1_fp, 102)
    # 90-deg rotation swaps x and y -> flips sign of (x^2 - y^2) (g1)
    np.testing.assert_allclose(dg1_loc_from_fp, -dg1_fp, atol=1e-13)
