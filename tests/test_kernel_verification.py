"""Independent kernel-verification and invariant tests for tael.

Verifies core numerical primitives against independent analytic formulas,
direct integration, matrix exponentials, finite differences, dense linear
algebra, and fresh-subprocess import isolation checks.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

def _active_src_dir() -> str:
    import tael

    return str(Path(tael.__file__).resolve().parents[1])


def _run_subprocess(code: str, blocked: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    prefix = ""
    if blocked:
        prefix = (
            "import sys\n"
            "class _Block:\n"
            f"    names = {blocked!r}\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if any(fullname == n or fullname.startswith(n + '.') for n in self.names):\n"
            "            raise ImportError(f'blocked {fullname}')\n"
            "sys.meta_path.insert(0, _Block())\n"
        )
    env = {
        "PYTHONPATH": _active_src_dir(),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "JAX_PLATFORMS": "cpu",
    }
    for k in ("TMPDIR", "NUMBA_CACHE_DIR", "SP_JAX_CACHE_DIR"):
        if k in os.environ:
            env[k] = os.environ[k]
    return subprocess.run(
        [sys.executable, "-c", prefix + code],
        capture_output=True,
        text=True,
        env=env,
    )


def test_nonjax_submodules_do_not_import_jax():
    """Importing top-level tael and non-JAX submodules never initializes JAX."""
    for stmt in (
        "import tael",
        "import tael.evaluate",
        "import tael.colour_term",
        "import tael.psfex_reg",
        "import tael.star_fit",
        "import tael.star_field",
        "import tael.data",
    ):
        p = _run_subprocess(f"import sys; {stmt}; assert 'jax' not in sys.modules")
        assert p.returncode == 0, f"{stmt} failed: {p.stderr}"


def test_read_star_fits_does_not_import_jax(tmp_path):
    """data.read_star_fits uses colour_term instead of chromatic and never imports JAX."""
    from astropy.io import fits

    star_fits = tmp_path / "star_split_ratio_90-2236653-22.fits"
    cards = np.array(
        [
            "SIMPLE  =                    T",
            "GAIN    =                1.585",
            "DATASEC = '[33:2080,1:4612]'   ",
            "HA      = '+01:00:00.0'        ",
            "DEC_DEG =               50.000",
        ],
        dtype="S80",
    )
    h1 = fits.BinTableHDU.from_columns(
        [fits.Column(name="Field Header Card", format=f"{80*len(cards)}A", dim=f"(80,{len(cards)})", array=[cards])],
        name="LDAC_IMHEAD",
    )
    h2 = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="XWIN_IMAGE", format="D", array=[100.0]),
            fits.Column(name="YWIN_IMAGE", format="D", array=[200.0]),
            fits.Column(name="X_IMAGE", format="D", array=[100.0]),
            fits.Column(name="Y_IMAGE", format="D", array=[200.0]),
            fits.Column(name="SNR_WIN", format="D", array=[100.0]),
            fits.Column(name="VIGNET", format="25E", dim="(5,5)", array=np.zeros((1, 5, 5), dtype=np.float32)),
        ],
        name="LDAC_OBJECTS",
    )
    fits.HDUList([fits.PrimaryHDU(), h1, h2]).writeto(star_fits, overwrite=True)

    p_read = _run_subprocess(
        f"from tael.data import read_star_fits; r = read_star_fits({str(star_fits)!r}); assert len(r['pos']) == 1",
        blocked=("jax",),
    )
    assert p_read.returncode == 0, f"read_star_fits imported JAX: {p_read.stderr}"


def test_non_hsm_imports_succeed_without_optional_galsim():
    """star_field, evaluate, data, and pixel_field import cleanly without galsim."""
    for stmt in (
        "import tael.star_field",
        "import tael.evaluate",
        "import tael.data",
        "import tael.pixel_field",
    ):
        p_nogs = _run_subprocess(stmt, blocked=("galsim",))
        assert p_nogs.returncode == 0, f"{stmt} failed without galsim: {p_nogs.stderr}"


def test_hsm_columns_and_reserve_star_stats_succeed_without_cs_util():
    """evaluate._hsm_columns and reserve_star_stats do not require undeclared cs_util."""
    p_nocs = _run_subprocess(
        "import numpy as np; from tael.evaluate import reserve_star_stats, _hsm_columns; "
        "s = np.array([[0.01, -0.02, 2.0, 0.0, 0.0, 0.0, 2.0]]); "
        "cols = _hsm_columns(s, 'PSF'); assert np.isclose(cols['HSM_T_PSF'][0], 8.0); "
        "n, dg, dT = reserve_star_stats(s, s); assert n == 1 and dg == 0.0 and dT == 0.0",
        blocked=("cs_util",),
    )
    assert p_nocs.returncode == 0, f"reserve_star_stats required cs_util: {p_nocs.stderr}"


def test_lanczos_numba_numpy_jax_parity_including_borders():
    """Numba, NumPy, and JAX Lanczos-a kernels agree to < 1e-12 on all pixels
    (borders included) and preserve Gaussian flux, centroid, shear, and size."""
    import galsim
    import jax.numpy as jnp
    from tael import evaluate as ev
    from tael import render

    rng = np.random.default_rng(202701)
    for samp, n_mod, n_nat in ((0.7, 73, 51), (0.5, 101, 51), (1.0, 51, 51)):
        for a in (3, 5, 7):
            psfs = rng.normal(0.0, 1.0, size=(4, n_mod, n_mod))
            offs = rng.uniform(-1.2, 1.2, size=(4, 2))
            ref = np.stack(
                [
                    ev._resample_matrix(n_mod, n_nat, samp, offs[i, 1], a=a)
                    @ psfs[i]
                    @ ev._resample_matrix(n_mod, n_nat, samp, offs[i, 0], a=a).T
                    for i in range(4)
                ]
            )
            got_nb = ev.native_psf_stamps(psfs, samp, offs, lanczos_a=a)
            got_jax = np.asarray(
                render.render_lanczos_batch(jnp.asarray(psfs), jnp.asarray(offs), samp, n_nat, a)
            )
            np.testing.assert_allclose(got_nb, ref, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(got_nb, got_jax, atol=1e-12, rtol=0.0)

    # Analytic shifted elliptical Gaussian
    yy_m, xx_m = np.mgrid[:73, :73]
    xm, ym = (xx_m - 36) * 0.7, (yy_m - 36) * 0.7
    sig, g1_t, g2_t = 1.8, 0.07, -0.05
    sc = 1.0 / math.sqrt(1.0 - g1_t**2 - g2_t**2)
    xms = sc * ((1.0 - g1_t) * xm - g2_t * ym)
    yms = sc * (-g2_t * xm + (1.0 + g1_t) * ym)
    gauss_mod = np.exp(-0.5 * (xms**2 + yms**2) / sig**2)
    gauss_mod /= np.sum(ev.native_psf_stamps(gauss_mod[None], 0.7, lanczos_a=7))

    offs = rng.uniform(-0.5, 0.5, size=(12, 2))
    stamps = ev.native_psf_stamps(
        np.broadcast_to(gauss_mod[None], (12, 73, 73)), 0.7, offs, lanczos_a=7
    )
    assert float(np.max(np.abs(stamps.sum(axis=(1, 2)) - 1.0))) < 1e-4
    for i in range(12):
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(stamps[i])))
        assert abs((m.moments_centroid.x - 26.0) - offs[i, 0]) < 1e-4
        assert abs((m.moments_centroid.y - 26.0) - offs[i, 1]) < 1e-4
        assert abs(m.observed_shape.g1 - g1_t) < 5e-5
        assert abs(m.observed_shape.g2 - g2_t) < 5e-5
        assert abs(m.moments_sigma**2 / sig**2 - 1.0) < 1e-3


def test_lie_derivatives_centered_dft_and_orthogonalization():
    """Shifted elliptical Gaussian Lie derivatives match central finite differences
    to < 1e-8; centered real DFT matches rfft2/irfft2 and spin-2 projection to < 1e-13."""
    import jax.numpy as jnp
    from tael import pixel_field as pf
    from tael import render

    rng = np.random.default_rng(202702)
    n = 73
    yy, xx = np.mgrid[:n, :n]
    x0_g, y0_g = (xx - n // 2).astype(float), (yy - n // 2).astype(float)
    sig, g1, g2, dx, dy = 3.5, 0.08, -0.06, 0.37, -0.42

    def eval_gauss(ddx, ddy, dg1, dg2, dlnT):
        x, y = x0_g - (dx + ddx), y0_g - (dy + ddy)
        sc_d = math.exp(-0.5 * dlnT) / math.sqrt(1.0 - dg1**2 - dg2**2)
        xp = sc_d * ((1.0 - dg1) * x - dg2 * y)
        yp = sc_d * (-dg2 * x + (1.0 + dg1) * y)
        sc0 = 1.0 / math.sqrt(1.0 - g1**2 - g2**2)
        xs = sc0 * ((1.0 - g1) * xp - g2 * yp)
        ys = sc0 * (-g2 * xp + (1.0 + g1) * yp)
        return math.exp(-dlnT) * np.exp(-0.5 * (xs**2 + ys**2) / sig**2) / (2.0 * math.pi * sig**2)

    base = eval_gauss(0, 0, 0, 0, 0)
    eps = 1e-6
    fd = [
        (eval_gauss(eps, 0, 0, 0, 0) - eval_gauss(-eps, 0, 0, 0, 0)) / (2 * eps),
        (eval_gauss(0, eps, 0, 0, 0) - eval_gauss(0, -eps, 0, 0, 0)) / (2 * eps),
        (eval_gauss(0, 0, eps, 0, 0) - eval_gauss(0, 0, -eps, 0, 0)) / (2 * eps),
        (eval_gauss(0, 0, 0, eps, 0) - eval_gauss(0, 0, 0, -eps, 0)) / (2 * eps),
        (eval_gauss(0, 0, 0, 0, eps) - eval_gauss(0, 0, 0, 0, -eps)) / (2 * eps),
    ]
    got = [np.asarray(d) for d in render.stamp_lie_derivatives(jnp.asarray(base), jnp.array([dx, dy]))]
    for a, b in zip(got, fd):
        assert float(np.linalg.norm(a - b) / np.linalg.norm(b)) < 1e-8

    # Centered real DFT orthonormality, Fourier multiplier, and spin-2 split
    for nv in (15, 35, 51):
        Q, freq, par = render.centered_real_dft_matrix(nv)
        assert float(np.max(np.abs(Q @ Q.T - np.eye(nv)))) < 1e-13
        X = rng.normal(size=(nv, nv))
        M_real = np.exp(-0.1 * (freq[:, None] ** 2 + freq[None, :] ** 2))
        y_q = Q.T @ ((Q @ X @ Q.T) * M_real) @ Q
        ky = np.fft.fftfreq(nv) * nv
        kx = np.fft.rfftfreq(nv) * nv
        M_fft = np.exp(-0.1 * (ky[:, None] ** 2 + kx[None, :] ** 2))
        y_fft = np.fft.irfft2(np.fft.rfft2(X) * M_fft, s=(nv, nv))
        assert float(np.max(np.abs(y_q - y_fft))) < 1e-13

        same_par = 0.5 * (1.0 + par[:, None] * par[None, :])
        Xh = Q @ X @ Q.T
        sh_q = Q.T @ (0.5 * same_par * (Xh - par[:, None] * Xh.T)) @ Q
        sh_ref = np.asarray(pf._ellipticity_part_jax(jnp.asarray(X)))
        assert float(np.max(np.abs(sh_q - sh_ref))) < 1e-13

    # Orthogonalization against the 6 affine/centroid/flux base modes
    mean_m = base / base.sum()
    orth = render.orthogonalize_against_base6(rng.normal(size=(n, n)), mean_m)
    d6 = render.stamp_lie_derivatives(jnp.asarray(mean_m), jnp.zeros(2))
    for b_mode in (mean_m, *(np.asarray(d) for d in d6)):
        assert abs(float(np.sum(orth * b_mode))) < 1e-14


def test_fourth_moments_direct_integration_reflection_and_local_wcs():
    """Fourth moments match direct whitened pixel integration and are invariant under
    reflected (det J < 0) WCS; local_wcs_list matches GalSim including RA=0 and Dec=80."""
    import galsim
    from astropy.wcs import WCS as AstropyWCS
    from tael import evaluate as ev

    wcs_pos = galsim.JacobianWCS(0.187, 0.0, 0.0, 0.187)
    wcs_neg = galsim.JacobianWCS(-0.187, 0.0, 0.0, 0.187)
    prof = (
        galsim.Gaussian(sigma=0.4).shear(e1=0.4)
        + galsim.Gaussian(sigma=1.0).shear(e1=0.1, e2=0.15)
    ).rotate(22.0 * galsim.degrees)
    st_pos = prof.drawImage(nx=81, ny=81, wcs=wcs_pos, method="no_pixel").array
    st_neg = prof.drawImage(nx=81, ny=81, wcs=wcs_neg, method="no_pixel").array

    r_pos = ev.compute_psf_shapes_batch([st_pos], [wcs_pos])[0]
    r_neg = ev.compute_psf_shapes_batch([st_neg], [wcs_neg])[0]
    np.testing.assert_allclose(r_pos, r_neg, atol=1e-13, rtol=1e-13)

    m_pos = galsim.hsm.FindAdaptiveMom(
        galsim.Image(np.ascontiguousarray(st_pos), wcs=wcs_pos), use_sky_coords=True
    )
    fm_pos = ev._fourth_moments(st_pos, m_pos, wcs_pos)
    np.testing.assert_allclose(r_pos[4:7], fm_pos, atol=1e-14)

    # Independent direct pixel integration
    ny, nx = st_pos.shape
    yg, xg = np.mgrid[:ny, :nx] + 1.0
    u = 0.187 * (xg - 0.5 * (nx + 1)) - m_pos.moments_centroid.x
    v = 0.187 * (yg - 0.5 * (ny + 1)) - m_pos.moments_centroid.y
    A = galsim.Shear(e1=m_pos.observed_shape.e1, e2=m_pos.observed_shape.e2).getMatrix()
    w_e, V_e = np.linalg.eigh((m_pos.moments_sigma**2) * (A @ A.T))
    S = V_e @ np.diag(w_e**-0.5) @ V_e.T
    su, sv = S[0, 0] * u + S[0, 1] * v, S[1, 0] * u + S[1, 1] * v
    iw = np.exp(-0.5 * (su**2 + sv**2)) * st_pos
    norm = np.sum(iw)
    M40 = np.sum(iw * su**4) / norm
    M04 = np.sum(iw * sv**4) / norm
    M22 = np.sum(iw * su**2 * sv**2) / norm
    M31 = np.sum(iw * su**3 * sv) / norm
    M13 = np.sum(iw * su * sv**3) / norm
    assert abs(r_pos[4] - (M40 - M04)) < 1e-14
    assert abs(r_pos[5] - 2.0 * (M13 + M31)) < 1e-14
    assert abs(r_pos[6] - (M40 + 2.0 * M22 + M04)) < 1e-5

    # local_wcs_list exactness vs GalSim across sky regimes
    for ra0, dec0, cd11, cd12, cd21, cd22 in (
        (144.0, 50.0, -5.19444e-5, 0.0, 0.0, 5.19444e-5),
        (0.001, 45.0, -5.19444e-5, 1e-6, -1e-6, 5.19444e-5),
        (120.0, 80.0, -5.19444e-5, 0.0, 0.0, 5.19444e-5),
        (210.0, 60.0, 5.19444e-5, 0.0, 0.0, -5.19444e-5),
    ):
        aw = AstropyWCS(naxis=2)
        aw.wcs.crpix = [1024.5, 2306.5]
        aw.wcs.crval = [ra0, dec0]
        aw.wcs.cd = np.array([[cd11, cd12], [cd21, cd22]])
        aw.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        gw = galsim.AstropyWCS(wcs=aw)
        pos = np.array([[100.0, 200.0], [1024.5, 2306.5], [1950.0, 4400.0]])
        for got_w, ref_w in zip(
            ev.local_wcs_list(aw, pos),
            [gw.local(image_pos=galsim.PositionD(float(x), float(y))) for x, y in pos],
        ):
            np.testing.assert_allclose(got_w.getMatrix(), ref_w.getMatrix(), atol=1e-14)


def test_aniso_gp_distance_eb_nll_grad_and_schur_fisher():
    """Anisotropic GP distance matches expm; EB NLL and gradients match dense NumPy
    and finite differences; Schur Fisher matches explicit 6x6 elimination."""
    import jax.numpy as jnp
    from tael import gp_kernel as gk
    from tael import render
    from tael import star_fit as sf_fit

    rng = np.random.default_rng(202704)
    xy_a = rng.uniform(-25.0, 25.0, size=(20, 2))
    xy_b = rng.uniform(-25.0, 25.0, size=(15, 2))
    for log_th, a1, a2 in (
        (math.log(20.0), 0.0, 0.0),
        (math.log(15.0), 1e-8, -1e-8),
        (math.log(30.0), 0.7, -0.5),
        (math.log(5.0), -1.1, 0.9),
    ):
        M = expm(np.array([[a1, a2], [a2, -a1]]))
        dx = xy_a[:, 0:1] - xy_b[None, :, 0]
        dy = xy_a[:, 1:2] - xy_b[None, :, 1]
        s_ref = np.sqrt(np.maximum(M[0, 0] * dx**2 + 2.0 * M[0, 1] * dx * dy + M[1, 1] * dy**2, 0.0) + 1e-14) * math.exp(-log_th)
        s_jax = np.asarray(gk._aniso_distance(jnp.asarray(xy_a), jnp.asarray(xy_b), log_th, a1, a2))
        s_np = sf_fit._aniso_distance_np(xy_a, xy_b, log_th, a1, a2)
        np.testing.assert_allclose(s_jax, s_ref, atol=1e-13)
        np.testing.assert_allclose(s_np, s_ref, atol=1e-13)

    # EB NLL & gradient vs dense NumPy & finite differences
    n, n_pad = 32, 40
    fx, fy = rng.uniform(-1e4, 1e4, size=n), rng.uniform(-1e4, 1e4, size=n)
    u, v = rng.uniform(-1, 1, size=n), rng.uniform(-1, 1, size=n)
    ccd = rng.integers(0, 6, size=n, dtype=np.int32)
    geom = gk.build_geometry_arrays(fx, fy, u, v, ccd, fx * (0.187 / 60), fy * (0.187 / 60))
    gp_pad = gk.pad_geometry(geom, n_pad)

    p = np.array([math.log(0.003), math.log(0.001), math.log(0.0005), math.log(0.012), math.log(25.0), 0.4, -0.3])
    K = np.asarray(
        gk._gp_cov_padded(
            gp_pad["poly"], gp_pad["modes"], gp_pad["xy"], gp_pad["ccd"], gp_pad["valid"],
            gp_pad["poly"], gp_pad["modes"], gp_pad["xy"], gp_pad["ccd"], gp_pad["valid"],
            jnp.asarray(p), kernel="exp",
        )
    )
    assert float(np.max(np.abs(K - K.T))) == 0.0
    assert float(np.min(np.linalg.eigvalsh(K[:n, :n]))) > 0.0
    assert float(np.max(np.abs(K[n:, :]))) == 0.0

    y_pad = np.zeros((n_pad, 2))
    y_pad[:n] = rng.normal(0.0, 0.01, size=(n, 2))
    fv_pad = np.ones(n_pad)
    fv_pad[:n] = rng.uniform(1e-5, 5e-4, size=n)
    vec0 = np.concatenate([p, [math.log(1.3), math.log(0.004)]])
    p0 = vec0 - 0.1
    prior_w = np.array([2.5, 2.5, 4.0, 0.5, 0.6, 1.5, 1.5, 0.5, 0.5]) / (0.9**2)
    K_fix = gk._build_k_fixed_padded(
        gp_pad["poly"], gp_pad["modes"], gp_pad["ccd"], gp_pad["valid"], jnp.asarray(p0)
    )
    val_j, grad_j = gk._eb_nll_grad_fixed_k(
        jnp.asarray(vec0), jnp.asarray(p0), jnp.asarray(prior_w),
        K_fix, gp_pad["xy"], gp_pad["valid"], (jnp.asarray(y_pad), jnp.asarray(fv_pad)), "exp",
    )
    amp, lth, a1, a2, cn, fl = math.exp(vec0[3]), vec0[4], vec0[5], vec0[6], math.exp(vec0[7]), math.exp(vec0[8])
    C_ind = (
        np.asarray(K_fix)[:n, :n]
        + sf_fit._atm_kernel_np(sf_fit._aniso_distance_np(geom["xy"], geom["xy"], lth, a1, a2), amp, "exp")
        + np.diag(cn * fv_pad[:n] + fl**2)
    )
    L_ind = np.linalg.cholesky(C_ind)
    alpha_ind = np.linalg.solve(L_ind.T, np.linalg.solve(L_ind, y_pad[:n]))
    nll_ind = (
        0.5 * float(np.sum(y_pad[:n] * alpha_ind))
        + 2.0 * float(np.sum(np.log(np.diag(L_ind))))
        + 0.5 * float(np.sum(prior_w * (vec0 - p0) ** 2))
    )
    assert abs(float(val_j) - nll_ind) < 1e-6

    eps = 1e-6
    grad_j_np = np.asarray(grad_j)
    for k in range(3, 9):
        vp, vm = vec0.copy(), vec0.copy()
        vp[k] += eps
        vm[k] -= eps
        fp, _ = gk._eb_nll_grad_fixed_k(
            jnp.asarray(vp), jnp.asarray(p0), jnp.asarray(prior_w),
            K_fix, gp_pad["xy"], gp_pad["valid"], (jnp.asarray(y_pad), jnp.asarray(fv_pad)), "exp",
        )
        fm, _ = gk._eb_nll_grad_fixed_k(
            jnp.asarray(vm), jnp.asarray(p0), jnp.asarray(prior_w),
            K_fix, gp_pad["xy"], gp_pad["valid"], (jnp.asarray(y_pad), jnp.asarray(fv_pad)), "exp",
        )
        fd_k = (float(fp) - float(fm)) / (2 * eps)
        assert abs(grad_j_np[k] - fd_k) / max(abs(fd_k), 1e-8) < 1e-5

    # Schur-complement Fisher vs explicit 6x6 Fisher with nuisance perturbations
    yy, xx = np.mgrid[:51, :51]
    s0 = np.exp(-0.5 * ((xx - 25) ** 2 + (yy - 25) ** 2) / 2.2**2)
    s0 /= s0.sum()
    dS_ddx, dS_ddy, dg1, dg2, dlnT = [
        np.asarray(x) for x in render.stamp_lie_derivatives(jnp.asarray(s0), jnp.zeros(2))
    ]
    d_true = np.array([0.004, -0.003, 0.008])
    nuis = np.array([0.015, 0.02, -0.015])
    flux = 5e4
    vig = flux * (
        s0 * (1.0 + nuis[0])
        + nuis[1] * dS_ddx + nuis[2] * dS_ddy
        + d_true[0] * dg1 + d_true[1] * dg2 + d_true[2] * dlnT
    )
    msk = np.ones((1, 51, 51), dtype=bool)
    msk[0, 20:23, 28:30] = False
    var = np.full((1, 51, 51), 50.0) + np.maximum(flux * s0[None], 0.0) / 1.6
    F3, h3 = gk.schur_fisher_core3_padded(
        jnp.asarray(vig[None]), jnp.asarray(msk), jnp.asarray(s0[None]),
        jnp.array([flux]), jnp.asarray(var), jnp.zeros((1, 2)), 10.0,
    )
    F3_np, h3_np = np.asarray(F3[0]), np.asarray(h3[0])
    ap = (np.hypot(xx - 25, yy - 25) <= 10.0) & msk[0]
    w_pix = np.where(ap, flux**2 / var[0], 0.0).ravel()
    r_pix = ((vig - flux * s0) / flux).ravel()
    B6 = np.column_stack([a.ravel() for a in (s0, dS_ddx, dS_ddy, dg1, dg2, dlnT)])
    F6 = B6.T @ (w_pix[:, None] * B6)
    h6 = B6.T @ (w_pix * r_pix)
    F_UU = F6[:3, :3] + 1e-12 * np.eye(3)
    F_JU = F6[3:, :3]
    F_s_ref = F6[3:, 3:] - F_JU @ np.linalg.solve(F_UU, F_JU.T)
    h_s_ref = h6[3:] - F_JU @ np.linalg.solve(F_UU, h6[:3])
    np.testing.assert_allclose(F3_np, F_s_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(h3_np, h_s_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.linalg.solve(F3_np, h3_np), d_true, atol=1e-14)

    # Exact anisotropic GP leave-one-out via rebuild_exposure_precision vs brute-force leave-one-out
    n_loo = 18
    ccd_l = rng.integers(0, 6, size=n_loo, dtype=np.int32)
    x_l, y_l = rng.uniform(200, 1800, n_loo), rng.uniform(200, 4400, n_loo)
    stars = np.zeros(n_loo, dtype=sf_fit.EXPOSURE_STAR_FIT_DTYPE)
    stars["CCD_NB"] = ccd_l
    stars["X"], stars["Y"] = x_l, y_l
    stars["Y_G1"], stars["Y_G2"], stars["Y_T"] = rng.normal(0.0, 0.015, (3, n_loo))
    stars["N_G1"], stars["N_G2"], stars["N_T"] = rng.uniform(5e-5, 2e-4, (3, n_loo))
    meta_l = sf_fit.make_kernel_meta(
        kernel="aniso_exp", p_shape=p, p_size=p, has_reserve=False, n_stars=n_loo
    )
    P_l, u_l = sf_fit.rebuild_exposure_precision(stars, meta_l)
    E_loo = np.diagonal(sf_fit.pair_out_residuals(P_l, u_l), axis1=1, axis2=2)
    y_mat = np.vstack([stars["Y_G1"], stars["Y_G2"], stars["Y_T"]])
    for comp in range(3):
        C_l = np.linalg.inv(P_l[comp])
        for idx_i in (0, 7, n_loo - 1):
            rest = np.delete(np.arange(n_loo), idx_i)
            pred_i = C_l[idx_i, rest] @ np.linalg.solve(C_l[np.ix_(rest, rest)], y_mat[comp, rest])
            assert abs(E_loo[comp, idx_i] - (y_mat[comp, idx_i] - pred_i)) < 1e-10


def test_fits_roundtrip_top_and_bottom_ccds_to_float32_precision(tmp_path):
    """write_nonaffine_psf + evaluate_psfex reproduces in-memory B_loc + STAR_FIELD +
    chromatic shift to float32 precision (< 1e-6) on both top (180-deg) and bottom CCDs."""
    import jax.numpy as jnp
    from tael import colour_term as ct
    from tael import evaluate as ev
    from tael import pipeline as pipe
    from tael import psfex_reg as R
    from tael import render

    rng = np.random.default_rng(202709)
    n_mod, n_nat, samp, a = 73, 51, 0.7, 7
    yy, xx = np.mgrid[:n_mod, :n_mod]
    xm, ym = (xx - n_mod // 2) * samp, (yy - n_mod // 2) * samp
    base_fp = np.exp(-0.5 * (xm**2 + ym**2) / 1.8**2)
    base_fp /= float(np.sum(ev.native_psf_stamps(base_fp[None], samp, lanczos_a=a)))
    d3_fp = np.asarray(render.model_basis_derivatives(jnp.asarray(base_fp)))
    M_inv = np.linalg.inv(
        R.psfex_to_ortho_matrix(
            pipe.MEGACAM_POLZERO1, pipe.MEGACAM_POLSCAL1,
            pipe.MEGACAM_POLZERO2, pipe.MEGACAM_POLSCAL2,
        )
    )
    L_fp = np.zeros((6, n_mod, n_mod), dtype=np.float64)
    L_fp[0] = base_fp
    L_fp[1] = 0.015 * d3_fp[0]
    L_fp[2] = -0.012 * d3_fp[2]

    grid = np.zeros((ev.N_STAR_FIELD_SLOTS, 3, 19, 9), dtype=np.float64)
    grid[:, 0] = rng.normal(0.0, 0.01, (19, 9))
    grid[:, 1] = rng.normal(0.0, 0.01, (19, 9))
    grid[:, 2] = rng.normal(0.0, 0.02, (19, 9))

    for ccd in (4, 22):
        top = R.is_top_ccd(ccd)
        L_loc = R.local_to_global(L_fp, ccd)
        B_loc = np.tensordot(M_inv, L_loc, axes=(1, 0))
        stamps_loc = d3_fp[:, ::-1, ::-1].copy() if top else d3_fp.copy()
        entry = dict(
            ccd=ccd, B_loc=B_loc, grid=grid, stamps=stamps_loc,
            sampling=samp, lanczos_a=a, fwhm_pix=3.2, n_train=40, chi2=1.0,
            meta=dict(
                model="rung2_nonaffine", lanczos_a=a, n_train_ccd=40, n_gold_ccd=40,
                two_pass_ccd=False, c_noise_g=1.0, floor_g=0.002,
                bf_g1=0.0, bf_g2=0.0, bf_t=-0.01, sig_g1=0.001, sig_g2=0.001, sig_t=0.003,
                chrom_mode="phys_prior", n_chrom_valid=40, star_colour_table="gaia2d_desi",
                tan2_z=0.35, dcr_u1=-0.6, dcr_u2=0.8, T_psf=0.18,
                ref_b_ln=0.0, ref_v_dcr=ct.V_DCR_REF_ARCSEC2, g1_ccd=0.02, g2_ccd=-0.01,
            ),
        )
        psf_path = tmp_path / f"star_split_ratio_90-2236653-{ccd}.psf"
        pipe.write_nonaffine_psf(psf_path, entry, "stack5")

        pos = np.column_stack([rng.uniform(200, 1800, 8), rng.uniform(200, 4400, 8)])
        offs = rng.uniform(-0.45, 0.45, (8, 2))
        b_ln = rng.uniform(-0.02, 0.02, 8)
        v_dcr = ct.V_DCR_REF_ARCSEC2 + rng.uniform(-5e-4, 5e-4, 8)
        valid = np.ones(8, dtype=bool)
        got = ev.evaluate_psfex(
            str(psf_path), pos, star_thresh=10, chi2_thresh=5.0,
            offsets=offs, star_field_slot=ev.GALAXY_SLOT,
            chrom_sed=(b_ln, v_dcr, valid),
        )
        u_l, v_l = R.ccd_coordinates(pos)
        psfs_ref = np.einsum("nm,mij->nij", R.psfex_design(u_l, v_l), B_loc)
        psfs_ref += np.einsum("nk,kij->nij", ev.on_ccd_grid(grid[ev.GALAXY_SLOT], pos), stamps_loc)
        xa, ya = ct.focal_plane_arcmin(ccd, pos)
        from astropy.io import fits
        d3_ch = ct.evaluate_chromatic_3_from_header(fits.getheader(psf_path, 1), b_ln, v_dcr, valid, xa, ya)
        psfs_ref += np.einsum("nk,kij->nij", d3_ch, stamps_loc[:3])
        ref = ev.native_psf_stamps(psfs_ref, samp, offs, lanczos_a=a)
        rel_l2 = np.linalg.norm((got - ref).reshape(8, -1), axis=1) / np.linalg.norm(ref.reshape(8, -1), axis=1)
        assert float(np.max(rel_l2)) < 1e-6


def test_spherical_3d_dcr_direction_and_sign():
    """observing_geometry matches an independent 3D equatorial-to-tangent-plane
    zenith projection across hour angles and declinations."""
    from tael import colour_term as ct

    lat = math.radians(ct.MAUNAKEA_LAT_DEG)
    z_vec = np.array([math.cos(lat), 0.0, math.sin(lat)])
    for ha_deg in (-60.0, -30.0, -10.0, 0.0, 15.0, 45.0, 70.0):
        for dec_deg in (-10.0, 10.0, 30.0, 50.0, 70.0):
            ha, dec = math.radians(ha_deg), math.radians(dec_deg)
            s = np.array([math.cos(dec) * math.cos(ha), math.cos(dec) * math.sin(ha), math.sin(dec)])
            cos_z = float(np.dot(z_vec, s))
            if cos_z < 0.05:
                continue
            z_tan = z_vec - cos_z * s
            z_norm = float(np.linalg.norm(z_tan))
            if z_norm < 1e-10:
                continue
            e_N = np.array([-math.sin(dec) * math.cos(ha), -math.sin(dec) * math.sin(ha), math.cos(dec)])
            e_W = np.array([-math.sin(ha), math.cos(ha), 0.0])
            z_hat = z_tan / z_norm
            vx, vy = float(np.dot(z_hat, e_W)), float(np.dot(z_hat, e_N))
            g = ct.observing_geometry(ha_deg=ha_deg, dec_deg=dec_deg)
            assert abs(g["zenith_deg"] - math.degrees(math.acos(cos_z))) < 1e-12
            assert abs(g["dcr_u1"] - (vx * vx - vy * vy)) < 1e-12
            assert abs(g["dcr_u2"] - (2.0 * vx * vy)) < 1e-12


def test_jax_adaptive_moments_meets_1e5_claim_across_profiles():
    """Default jax_adaptive_moments matches GalSim FindAdaptiveMom to < 1e-5
    across Gaussians and heavy-wing/broad Moffats (docstring guarantee)."""
    import galsim
    import jax.numpy as jnp
    from tael import render

    rng = np.random.default_rng(202703)
    regimes = [
        ("gauss_high_e", dict(kind="gauss", sig=2.5, g_max=0.40, off_max=0.5)),
        ("gauss_broad", dict(kind="gauss", sig=5.0, g_max=0.15, off_max=0.5)),
        ("gauss_offcenter", dict(kind="gauss", sig=2.0, g_max=0.15, off_max=2.5)),
        ("moffat_b20_heavy_wings", dict(kind="moffat", beta=2.0, fwhm=3.5, g_max=0.15, off_max=0.5)),
        ("moffat_b25_broad", dict(kind="moffat", beta=2.5, fwhm=7.0, g_max=0.20, off_max=0.5)),
    ]
    for name, spec in regimes:
        stamps = []
        for _ in range(8):
            g1, g2 = rng.uniform(-spec["g_max"], spec["g_max"], size=2)
            while math.hypot(g1, g2) > spec["g_max"]:
                g1, g2 = rng.uniform(-spec["g_max"], spec["g_max"], size=2)
            dx, dy = rng.uniform(-spec["off_max"], spec["off_max"], size=2)
            if spec["kind"] == "gauss":
                obj = galsim.Gaussian(sigma=spec["sig"]).shear(g1=g1, g2=g2).shift(dx, dy)
            else:
                obj = galsim.Moffat(beta=spec["beta"], fwhm=spec["fwhm"]).shear(g1=g1, g2=g2).shift(dx, dy)
            arr = obj.drawImage(nx=51, ny=51, scale=1.0, method="no_pixel").array
            stamps.append(arr / arr.sum())
        stamps_arr = np.stack(stamps, axis=0)
        g1_j, g2_j, T_j = [np.asarray(x) for x in render.jax_adaptive_moments(jnp.asarray(stamps_arr))]
        for i in range(len(stamps_arr)):
            m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(stamps_arr[i])))
            T_gs = 2.0 * m.moments_sigma**2
            assert abs(g1_j[i] - m.observed_shape.g1) < 1e-5, f"{name}: dg1={abs(g1_j[i] - m.observed_shape.g1)}"
            assert abs(g2_j[i] - m.observed_shape.g2) < 1e-5, f"{name}: dg2={abs(g2_j[i] - m.observed_shape.g2)}"
            assert abs(T_j[i] - T_gs) / T_gs < 1e-5, f"{name}: dT_rel={abs(T_j[i] - T_gs) / T_gs}"
