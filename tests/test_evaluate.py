"""Unit tests for tael.evaluate (evaluate_psfex gates, STAR_FIELD, oversampling)."""

import galsim
import numpy as np
import pytest
from astropy.io import fits

from tael.evaluate import (
    BAD_CHI2,
    BAD_RESERVE,
    NOT_ENOUGH_STARS,
    evaluate_psfex,
)


def _gauss_stamp(size, sigma=1.8, g1=0.0, g2=0.0, sampling=1.0):
    obj = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    img = obj.drawImage(nx=size, ny=size, scale=sampling, method="sb").array
    return (img / img.sum()).astype(np.float64)


def _moments(img):
    m = galsim.hsm.FindAdaptiveMom(
        galsim.Image(np.ascontiguousarray(img), scale=1.0),
        strict=True,
    )
    return m.observed_shape.g1, m.observed_shape.g2, m.moments_sigma


def _write_psf(
    path,
    basis,
    *,
    polnaxis=2,
    poldeg=2,
    sampling=1.0,
    n_acc=40,
    chi2=1.0,
    rsv_ok=None,
    star_field=None,
):
    ny, nx = basis.shape[-2:]
    n_terms = basis.shape[0] if basis.ndim == 3 else 1
    arr = basis if basis.ndim == 3 else basis[None, ...]
    col = fits.Column(
        name="PSF_MASK",
        format=f"{arr.size}E",
        dim=f"({nx},{ny},{n_terms})",
        array=arr.astype(np.float32)[None, ...],
    )
    hdu = fits.BinTableHDU.from_columns([col], name="PSF_DATA")
    hdr = hdu.header
    hdr["POLNAXIS"] = polnaxis
    if polnaxis >= 2:
        hdr["POLNAME1"] = "XWIN_IMAGE"
        hdr["POLZERO1"] = 1000.0
        hdr["POLSCAL1"] = 1000.0
        hdr["POLNAME2"] = "YWIN_IMAGE"
        hdr["POLZERO2"] = 1000.0
        hdr["POLSCAL2"] = 1000.0
        hdr["POLGRP1"] = 1
        hdr["POLGRP2"] = 1
        hdr["POLNGRP"] = 1
        hdr["POLDEG1"] = poldeg
    hdr["PSF_SAMP"] = sampling
    hdr["ACCEPTED"] = n_acc
    hdr["CHI2"] = chi2
    if rsv_ok is not None:
        hdr["RSV_OK"] = rsv_ok
    hdus = [fits.PrimaryHDU(), hdu]
    if star_field is not None:
        sf_grid, sf_stamps = star_field
        hdus.append(fits.ImageHDU(sf_grid.astype(np.float32), name="STAR_FIELD"))
        hdus.append(fits.ImageHDU(sf_stamps.astype(np.float32), name="STAR_FIELD_STAMPS"))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def test_evaluate_psfex_gates_and_star_field(tmp_path):
    base = np.zeros((6, 25, 25), dtype=np.float64)
    base[0] = _gauss_stamp(25, sigma=1.8, g1=0.05)
    base[2] = 0.02 * _gauss_stamp(25, sigma=2.2, g1=-0.05)
    pos = np.array([[1000.0, 1000.0]])

    p_low = tmp_path / "low_stars.psf"
    _write_psf(p_low, base, n_acc=21)
    assert evaluate_psfex(str(p_low), pos, star_thresh=22, chi2_thresh=2.0) == NOT_ENOUGH_STARS

    p_chi2 = tmp_path / "bad_chi2.psf"
    _write_psf(p_chi2, base, n_acc=40, chi2=2.5)
    assert evaluate_psfex(str(p_chi2), pos, star_thresh=22, chi2_thresh=2.0) == BAD_CHI2

    p_rsv_bad = tmp_path / "rsv_bad.psf"
    _write_psf(p_rsv_bad, base, rsv_ok=False)
    assert (
        evaluate_psfex(str(p_rsv_bad), pos, star_thresh=22, chi2_thresh=2.0, reserve_verdict=True)
        == BAD_RESERVE
    )
    assert isinstance(
        evaluate_psfex(str(p_rsv_bad), pos, star_thresh=22, chi2_thresh=2.0, reserve_verdict=False),
        np.ndarray,
    )

    delta = _gauss_stamp(25, sigma=1.8, g1=-0.05) - base[0]
    sf_grid = np.zeros((2, 3, 4, 4), dtype=np.float64)
    sf_grid[:, 0, :, :] = 1.0
    sf_stamps = np.zeros((3, 25, 25), dtype=np.float64)
    sf_stamps[0] = delta
    p_sf = tmp_path / "star_field.psf"
    _write_psf(p_sf, base, star_field=(sf_grid, sf_stamps))
    st_sf = evaluate_psfex(str(p_sf), pos, star_thresh=22, chi2_thresh=2.0)
    assert _moments(st_sf[0])[0] == pytest.approx(-0.05, abs=2e-3)


def test_evaluate_psfex_constant_and_oversampled(tmp_path):
    s0 = _gauss_stamp(25, sigma=1.8, g1=0.06)
    p0 = tmp_path / "const.psf"
    _write_psf(p0, s0[None, ...], polnaxis=0, poldeg=0)
    out0 = evaluate_psfex(str(p0), np.array([[500.0, 500.0]]), star_thresh=22, chi2_thresh=2.0)
    assert out0.shape == (1, 25, 25)
    g1, g2, sig = _moments(out0[0])
    assert g1 == pytest.approx(0.06, abs=2e-3)
    assert g2 == pytest.approx(0.0, abs=2e-3)
    assert sig == pytest.approx(1.8, abs=0.05)

    s07 = _gauss_stamp(35, sigma=1.8, g1=-0.04, g2=0.05, sampling=0.7)
    p07 = tmp_path / "over.psf"
    _write_psf(p07, s07[None, ...], polnaxis=0, poldeg=0, sampling=0.7)
    out07 = evaluate_psfex(str(p07), np.array([[1000.0, 1000.0]]), star_thresh=22, chi2_thresh=2.0)
    g1, g2, sig = _moments(out07[0])
    assert g1 == pytest.approx(-0.04, abs=2e-3)
    assert g2 == pytest.approx(0.05, abs=2e-3)
    assert sig == pytest.approx(1.8, abs=0.05)
