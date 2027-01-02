"""Unit tests for camera/band-parameterized chromaticity and single-visit streaming."""

from __future__ import annotations

import json
import numpy as np
import pytest

from tael import colour_term as ct
from tael import pipeline as pipe
from tael.camera import HSC, MEGACAM
from tael.visit_file import evaluate_visit_psf, read_visit_psf, read_visit_psf_info
from tael.visit_stream import (
    load_visit_stars_npz,
    local_file_fetcher,
    main as stream_cli_main,
    shell_command_fetcher,
    stream_visit_psf,
)


def _write_synthetic_visit_cutouts(path, *, visit=262188, band="g", n_per_chip=5, ccds=(0, 50, 102), g_prefix=False):
    rng = np.random.default_rng(visit)
    n_nat = 35
    half = n_nat // 2
    yy, xx = np.mgrid[:n_nat, :n_nat]
    ccd_arr = np.repeat(np.asarray(ccds, dtype=np.int32), n_per_chip)
    n = len(ccd_arr)
    pos = np.column_stack([rng.uniform(200.0, 1800.0, n), rng.uniform(300.0, 3800.0, n)])
    off = rng.uniform(-0.35, 0.35, (n, 2))
    mag = rng.uniform(18.5, 21.0, n)
    bp_rp = rng.uniform(0.7, 2.7, n)
    flux = 10.0 ** (-0.4 * (mag - 28.0))
    sky_std = np.full(n, 8.0)
    gain = np.full(n, 3.0)
    snr = flux / (sky_std * np.sqrt(4.0 * np.pi * 2.0**2))
    ra = 150.0 + rng.uniform(-0.5, 0.5, n)
    dec = 30.0 + rng.uniform(-0.5, 0.5, n)

    spec = ct.get_band_chromatic("hsc", band)
    b_ln, _, _ = ct.gaia_star_spectral_moments(bp_rp, camera="hsc", band=band)
    vig = np.empty((n, n_nat, n_nat), dtype=np.float32)
    msk = np.ones((n, n_nat, n_nat), dtype=bool)
    for i in range(n):
        c = int(ccd_arr[i])
        # Inject true chromatic size scaling matching HSC band law
        sig0 = 2.1
        T_as2 = 2.0 * (sig0 * HSC.pixel_scale_arcsec) ** 2
        dlnT = (spec.tensor.p_see + spec.tensor.dT_opt_arcsec2 / T_as2) * (b_ln[i] - spec.ref_b_ln)
        sig = sig0 * np.exp(0.5 * dlnT)
        off_fp = HSC.local_offset_to_fp(c, off[i : i + 1])[0]
        dx = xx - half - off_fp[0]
        dy = yy - half - off_fp[1]
        st_fp = np.exp(-0.5 * (dx * dx + dy * dy) / (sig**2))
        st_fp /= st_fp.sum()
        st_loc = HSC.rotate_stamp_to_local(st_fp, c)
        vig[i] = (flux[i] * st_loc + rng.normal(0.0, sky_std[i], (n_nat, n_nat))).astype(np.float32)

    hdr = json.dumps({"AIRMASS": 1.15, "HA": "+00:30:00", "DEC": "+30:00:00", "EXPTIME": 90.0})
    if g_prefix:
        np.savez(
            path,
            visit=np.int64(visit),
            header_json=hdr,
            g_ccd=ccd_arr,
            g_vig=vig,
            g_msk=msk,
            g_pos=pos,
            g_off=off,
            g_sky=sky_std,
            g_gain=gain,
            g_snr=snr,
            g_mag=mag,
            g_ra=ra,
            g_dec=dec,
            g_bprp=bp_rp,
        )
    else:
        np.savez(
            path,
            visit=np.int64(visit),
            band=band,
            header=hdr,
            ccd=ccd_arr,
            vignet=vig,
            good=msk,
            pos=pos,
            offset=off,
            sky_std=sky_std,
            gain=gain,
            snr=snr,
            mag=mag,
            ra=ra,
            dec=dec,
            bp_rp=bp_rp,
        )


def test_band_chromatic_specs_and_gaia_moments():
    mc_r = ct.get_band_chromatic("megacam", "r")
    hsc_g = ct.get_band_chromatic("hsc", "g")
    hsc_z = ct.get_band_chromatic("hsc", "z")

    assert mc_r.ref_b_ln == pytest.approx(0.0)
    assert mc_r.fallback_b_ln == pytest.approx(ct.MEAN_STAR_BLN_644)
    assert hsc_g.ref_b_ln == pytest.approx(ct.HSC_G_BLN_REF)
    assert hsc_g.fallback_b_ln == pytest.approx(ct.HSC_G_BLN_REF)
    assert hsc_g.ref_v_dcr_45 == pytest.approx(ct.HSC_G_VDCR_REF_ARCSEC2)
    assert hsc_z.ref_b_ln == pytest.approx(ct.HSC_Z_BLN_REF)
    assert hsc_z.ref_v_dcr_45 == pytest.approx(ct.HSC_Z_VDCR_REF_ARCSEC2)

    with pytest.raises(ValueError):
        ct.get_band_chromatic("hsc", "u")

    bp_rp = np.array([0.8, 1.5, 2.5, np.nan])
    b_g, v_g, ok_g = ct.gaia_star_spectral_moments(bp_rp, camera="hsc", band="g")
    assert list(ok_g) == [True, True, True, False]
    assert b_g[0] > b_g[1] > b_g[2]  # bluer stars have larger b_ln = -<ln(lam/480)>
    assert b_g[3] == pytest.approx(ct.HSC_G_BLN_REF)
    np.testing.assert_allclose(v_g, ct.HSC_G_VDCR_REF_ARCSEC2)

    b_z, v_z, ok_z = ct.gaia_star_spectral_moments(bp_rp, camera="hsc", band="z")
    assert list(ok_z) == [True, True, True, False]
    assert b_z[0] > b_z[1] > b_z[2]
    assert b_z[3] == pytest.approx(ct.HSC_Z_BLN_REF)
    np.testing.assert_allclose(v_z, ct.HSC_Z_VDCR_REF_ARCSEC2)

    # MegaCam r default path unchanged
    b_r0, v_r0, ok_r0 = ct.gaia_star_spectral_moments(bp_rp)
    b_r1, v_r1, ok_r1 = ct.gaia_star_spectral_moments(bp_rp, camera="megacam", band="r")
    np.testing.assert_array_equal(b_r0, b_r1)
    np.testing.assert_array_equal(v_r0, v_r1)
    np.testing.assert_array_equal(ok_r0, ok_r1)


def test_load_visit_stars_npz_both_layouts(tmp_path):
    p_std = tmp_path / "std_stars.npz"
    p_gp = tmp_path / "gp_stars.npz"
    _write_synthetic_visit_cutouts(p_std, visit=262188, band="g", g_prefix=False)
    _write_synthetic_visit_cutouts(p_gp, visit=262188, band="g", g_prefix=True)

    exp1, info1 = load_visit_stars_npz(p_std, band="g", chromatic_mode="phys_prior")
    exp2, info2 = load_visit_stars_npz(p_gp, band="g", chromatic_mode="phys_prior")
    assert exp1.n_stars == exp2.n_stars == 15
    assert info1["n_chrom_valid"] == 15
    assert info2["n_chrom_valid"] == 15
    assert exp1.obs_geom["airmass"] == pytest.approx(1.15)
    assert exp2.obs_geom["airmass"] == pytest.approx(1.15)
    np.testing.assert_allclose(exp1.b_ln, exp2.b_ln, atol=1e-12)


def test_stream_visit_psf_e2e_cleanup_idempotency_and_empty(tmp_path):
    src = tmp_path / "source" / "262188_stars.npz"
    src.parent.mkdir(parents=True)
    _write_synthetic_visit_cutouts(src, visit=262188, band="g", n_per_chip=8, ccds=(0, 50, 102))

    scratch = tmp_path / "scratch"
    out_npz = tmp_path / "out" / "visit_262188.npz"
    cfg = pipe.hsc_nonaffine_config("g", chromatic_mode="phys_prior")
    cfg.n_pcg_pass1 = 10
    cfg.n_pcg_pass2 = 8
    cfg.eb_max_stars = 64
    cfg.two_pass_selection = False

    summary = stream_visit_psf(
        262188,
        "g",
        out_npz,
        fetch_fn=local_file_fetcher(src, stage_copy=True),
        cfg=cfg,
        backend="cpu",
        scratch_dir=scratch,
    )
    assert summary["status"] == "ok"
    assert summary["n_chips"] == 104
    assert summary["n_stars"] == 24
    assert summary["n_chrom_valid"] == 24
    assert summary["peak_scratch_bytes"] >= src.stat().st_size
    assert summary["out_bytes"] > 0
    assert summary["raw_deleted"] is True
    assert list(scratch.glob("*")) == []  # temp cutout dir completely deleted

    # Idempotent skip without overwrite
    summary_skip = stream_visit_psf(
        262188,
        "g",
        out_npz,
        fetch_fn=lambda v, b, d: (_ for _ in ()).throw(AssertionError("should not fetch when exists")),
        backend="cpu",
        scratch_dir=scratch,
        overwrite=False,
    )
    assert summary_skip["status"] == "exists"

    # Full round-trip + chromatic evaluation via evaluate_visit_psf
    chips, info = read_visit_psf(out_npz, return_info=True)
    assert info["visit"] == 262188
    assert info["band"] == "g"
    assert info["about"]["chromatic_mode"] == "phys_prior"
    assert chips[50]["meta"]["chrom_band"] == "g"
    assert chips[50]["meta"]["ref_b_ln"] == pytest.approx(ct.HSC_G_BLN_REF)

    pos = np.array([[HSC.xc, HSC.yc], [HSC.xc + 200.0, HSC.yc - 300.0]])
    b_vals = np.array([ct.HSC_G_BLN_REF + 0.015, ct.HSC_G_BLN_REF - 0.015])
    v_vals = np.full(2, ct.HSC_G_VDCR_REF_ARCSEC2)
    st_achrom = evaluate_visit_psf(chips[102], pos, ccd=102)
    st_chrom = evaluate_visit_psf(chips[102], pos, ccd=102, chrom_sed=(b_vals, v_vals, np.array([True, True])))
    assert st_chrom.shape == st_achrom.shape
    assert np.all(np.isfinite(st_chrom))
    assert not np.allclose(st_chrom, st_achrom)

    # Empty visit writes cleanly without IndexError and cleans scratch
    empty_src = tmp_path / "source" / "empty_stars.npz"
    np.savez(
        empty_src,
        visit=999000,
        band="z",
        ccd=np.empty(0, dtype=np.int32),
        vignet=np.empty((0, 35, 35), dtype=np.float32),
        good=np.empty((0, 35, 35), dtype=bool),
        pos=np.empty((0, 2), dtype=np.float64),
        offset=np.empty((0, 2), dtype=np.float64),
        sky_std=np.empty(0, dtype=np.float64),
        gain=np.empty(0, dtype=np.float64),
        snr=np.empty(0, dtype=np.float64),
        mag=np.empty(0, dtype=np.float64),
    )
    out_empty = tmp_path / "out" / "visit_999000.npz"
    sum_empty = stream_visit_psf(
        999000,
        "z",
        out_empty,
        fetch_fn=shell_command_fetcher(f"cp {empty_src} {{dest}}"),
        cfg=pipe.hsc_nonaffine_config("z", chromatic_mode="none"),
        backend="cpu",
        scratch_dir=scratch,
    )
    assert sum_empty["status"] == "empty"
    assert sum_empty["n_chips"] == 0
    assert sum_empty["raw_deleted"] is True
    assert list(scratch.glob("*")) == []
    assert read_visit_psf(out_empty) == {}
    assert read_visit_psf_info(out_empty)["about"]["status"] == "empty"

    # CLI smoke test on empty visit (fast, exercises argparse + shell_command_fetcher)
    out_cli = tmp_path / "out" / "visit_999001.npz"
    rc = stream_cli_main(
        [
            "--visit", "999001",
            "--band", "z",
            "--out", str(out_cli),
            "--input", str(empty_src),
            "--chromatic-mode", "none",
            "--backend", "cpu",
            "--scratch", str(scratch),
        ]
    )
    assert rc == 0
    assert out_cli.exists()
    assert list(scratch.glob("*")) == []


def test_hsc_single_visit_chromatic_law_and_lst_header_geometry():
    # Single-visit HSC g tensor uses calibrated single-visit parameters;
    # coadd hsc_dlnT preserves Subaru PSFEx constants unless visit_psf=True.
    g_tensor = ct.hsc_chromatic_tensor("g")
    assert g_tensor.p_see == pytest.approx(ct.HSC_G_VISIT_P_SEE)
    assert g_tensor.dT_opt_arcsec2 == pytest.approx(ct.HSC_G_VISIT_DT_OPT_ARCSEC2)

    assert ct.hsc_dlnT("g", ct.HSC_G_BLN_REF, 0.25) == pytest.approx(ct.HSC_G_OFFSET)
    assert ct.hsc_dlnT("g", ct.HSC_G_BLN_REF, 0.25, visit_psf=True) == pytest.approx(0.0)
    assert ct.hsc_dlnT("z", ct.HSC_Z_BLN_REF, 0.15, visit_psf=True) == pytest.approx(0.0)

    # HSC FITS headers supply LST and BORE-RA/BORE-DEC without an HA card.
    hdr = {
        "LST": "01:36:25.802",
        "BORE-RA": "357.658625",
        "BORE-DEC": "38.0453333",
        "AIRMASS": "1.14505",
        "EXPTIME": "90.0",
    }
    geom = ct.exposure_geometry_from_header(hdr)
    assert geom["ha_valid"] is True
    assert geom["ha_deg"] == pytest.approx(26.449, abs=0.05)
    assert geom["tan2_z"] == pytest.approx(1.14505**2 - 1.0, abs=1e-4)
    assert np.hypot(geom["dcr_u1"], geom["dcr_u2"]) == pytest.approx(1.0, abs=1e-6)

    # Merging 24b134b preserves eb_by_position=True for HSC and False for MegaCam.
    assert pipe.hsc_nonaffine_config("g").eb_by_position is True
    assert pipe.default_nonaffine_config().eb_by_position is False
