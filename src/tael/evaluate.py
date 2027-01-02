"""PSF stamp evaluation, Lanczos resampling, and adaptive/fourth moments."""

import functools
import glob
import math
import os

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from tael import _runtime
from tael.psfex_reg import _ccd_id_from_path
from tael.star_field import on_ccd_grid
from tael.star_fit import STAR_SKY_HDU

try:
    import galsim
    import galsim.hsm as hsm
    from galsim import Image
except ImportError:
    import_fail = True
else:
    import_fail = False


NOT_ENOUGH_STARS = "Fail_stars"
BAD_CHI2 = "Fail_chi2"
BAD_RESERVE = "Fail_reserve"
FILE_NOT_FOUND = "File_not_found"

# Slots of a ``.psf`` file's ``STAR_FIELD``. Slots 0 and 2 are fitted to every
# star, 1 and 3 without the held-out stars; 0 and 3 are in the zero-flux limit of
# the brighter-fatter effect, where galaxies are, 1 and 2 at the reference
# magnitude, where the model is validated on stars.
GALAXY_SLOT, HELD_OUT_SLOT = 0, 1
GALAXY_REFERENCE_FLUX_SLOT, HELD_OUT_ZERO_FLUX_SLOT = 2, 3
N_STAR_FIELD_SLOTS = 4


def galaxy_slot(held_out=False, reference_flux=False):
    """``STAR_FIELD`` slot of the PSF model galaxies receive: fitted to every
    star or, with ``held_out``, without the held-out ones; in the zero-flux limit
    or, with ``reference_flux``, at the reference magnitude."""
    if held_out:
        return HELD_OUT_SLOT if reference_flux else HELD_OUT_ZERO_FLUX_SLOT
    return GALAXY_REFERENCE_FLUX_SLOT if reference_flux else GALAXY_SLOT


class MissingStarFieldSlot(ValueError):
    """A ``.psf`` file does not hold the model at the flux asked for."""


def _lanczos(x, a=3):
    """Lanczos-a kernel (a=3 matches PSFEx's ``INTERPF`` in ``vignet.h``)."""
    return np.where(np.abs(x) < a, np.sinc(x) * np.sinc(x / a), 0.0)


def _lanczos3(x):
    """Lanczos-3 kernel, as PSFEx's ``INTERPF`` (``vignet.h``)."""
    return _lanczos(x, a=3)


def _resample_matrix(n_model, n_native, sampling, offset, a=3):
    """Separable Lanczos-a resampling matrix, native rows x model columns.

    Native pixel ``j`` sits at model coordinate
    ``n_model // 2 + (j - n_native // 2 - offset) / sampling``; each row holds
    the Lanczos-a weights of the model pixels around it, normalised to unit
    sum where the in-bounds weight sum is positive (> 0.5).
    """
    native = np.arange(n_native) - n_native // 2 - offset
    model_pos = n_model // 2 + native / sampling
    weights = _lanczos(model_pos[:, None] - np.arange(n_model)[None, :], a=a)
    s = weights.sum(axis=1, keepdims=True)
    return np.where(s > 0.5, weights / np.maximum(s, 0.5), weights)


def _resample_matrices_1d_batch(n_model, n_native, sampling, off_1d, a=3):
    """Build ``(N, n_native, n_model)`` Lanczos-a matrices evaluating ``sinc`` only on active taps."""
    N = len(off_1d)
    bw = min(2 * a, n_model)
    max_m0 = max(n_model - bw, 0)
    j_rel = np.arange(n_native, dtype=np.float64) - (n_native // 2)
    taps = np.arange(bw, dtype=np.int32)
    pos = (n_model // 2) + (j_rel[None, :] - off_1d[:, None]) / sampling
    m0 = np.clip(np.floor(pos - a).astype(np.int32) + 1, 0, max_m0)
    cols = m0[:, :, None] + taps[None, None, :]
    x = pos[:, :, None] - cols
    w = np.where(np.abs(x) < a, np.sinc(x) * np.sinc(x / a), 0.0)
    s = np.sum(w, axis=2, keepdims=True)
    w = np.where(s > 0.5, w / np.maximum(s, 0.5), w)
    K = np.zeros((N, n_native, n_model), dtype=np.float64)
    np.put_along_axis(K, cols, w, axis=2)
    return K


def native_psf_stamps(psfs, sampling, offsets=None, lanczos_a=3):
    """Native-Pixel PSF Stamps.

    Render PSFEx model stamps on the native pixel grid.

    @sc [decision:star_selection_psf.psf_rendering]
    A PSFEx model (``PSF_MASK`` combined over its basis) is a grid of the
    effective (pixel-convolved) PSF, ``sampling`` native pixels apart,
    centred on grid index ``n // 2``, with values in native-pixel units: the
    grid sums to about ``1 / sampling**2``. PSFEx fits that grid by resampling
    it onto each training star's vignet (``psf_refine``, ``vignet_resample``),
    so the image of a star the model predicts is that resampling. This
    function applies it with separable Lanczos-``lanczos_a`` (default 3,
    matching PSFEx; 7 for ``rung2_nonaffine`` models via ``JPSF_LA``),
    weights normalised to unit sum per output pixel, the model centre
    ``n_model // 2`` placed on the native stamp centre ``n_native // 2``
    shifted by ``offset``. A native stamp therefore carries the model's flux
    in native pixels (about 1), and no pixel response is applied: the model
    already is the effective PSF.

    The native stamp is ``n_native x n_native`` with ``n_native`` the odd
    integer ``int(n_model * sampling) | 1``: 51 for a 51-pixel model at unit
    sampling and for a 101-pixel model at sampling 0.5.

    At ``sampling == 1`` with no offsets the model grid already is the native
    stamp and is returned unchanged.

    Parameters
    ----------
    psfs : numpy.ndarray
        Model-grid stamps, ``(N, n_model, n_model)``.
    sampling : float
        Model pixel size in native pixels (the ``.psf`` ``PSF_SAMP``).
    offsets : numpy.ndarray, optional
        ``(N, 2)`` sub-pixel ``(dx, dy)`` of each PSF centre from the native
        stamp centre, in native pixels. ``None`` centres every stamp.
    lanczos_a : int, optional
        Lanczos kernel half-width ``a`` (default 3).

    Returns
    -------
    numpy.ndarray
        Native stamps, ``(N, n_native, n_native)``.

    """
    if sampling == 1 and offsets is None:
        return psfs

    n_model = psfs.shape[-1]
    n_native = int(n_model * sampling) | 1
    n_stamps = len(psfs)
    if n_stamps == 0:
        return np.empty((0, n_native, n_native), dtype=float)
    psfs_c = np.ascontiguousarray(psfs, dtype=np.float64)
    stamps = np.empty((n_stamps, n_native, n_native), dtype=np.float64)
    chunk = 256
    ranges = [(s0, min(s0 + chunk, n_stamps)) for s0 in range(0, n_stamps, chunk)]

    if offsets is None:
        k0 = _resample_matrix(n_model, n_native, float(sampling), 0.0, a=int(lanczos_a))
        k0T = np.ascontiguousarray(k0.T)

        def _do_centered(rng):
            s0, s1 = rng
            stamps[s0:s1] = np.matmul(np.matmul(k0, psfs_c[s0:s1]), k0T)

        _runtime.map_threads(_do_centered, ranges)
        return stamps

    offsets_c = np.ascontiguousarray(offsets, dtype=np.float64)
    samp_f = float(sampling)
    a_i = int(lanczos_a)

    def _do_offset(rng):
        s0, s1 = rng
        kx = _resample_matrices_1d_batch(n_model, n_native, samp_f, offsets_c[s0:s1, 0], a=a_i)
        ky = _resample_matrices_1d_batch(n_model, n_native, samp_f, offsets_c[s0:s1, 1], a=a_i)
        stamps[s0:s1] = np.matmul(np.matmul(ky, psfs_c[s0:s1]), kx.swapaxes(-1, -2))

    _runtime.map_threads(_do_offset, ranges)
    return stamps


def _select_star_field_slot(grids, header, filename, slot):
    if slot >= len(grids):
        # A fourth component is the brighter-fatter effect's own stamp.
        if grids.shape[1] > 3 or header.get("JPSF_BFT") or header.get("JPSF_BG1"):
            raise MissingStarFieldSlot(
                f"{filename} depends on flux and holds no STAR_FIELD "
                f"slot {slot}, only {len(grids)} slots"
            )
        slot -= 2
    return grids[slot]


def _eval_star_field(grids, stamps, header, filename, pos, slot=GALAXY_SLOT):
    grid = np.asarray(_select_star_field_slot(grids, header, filename, slot), dtype=float)
    w = on_ccd_grid(grid, pos)
    n_m, ny, nx = stamps.shape
    return (w @ stamps.reshape(n_m, ny * nx)).reshape(len(pos), ny, nx)


def star_field_stamps(hdu_list, pos, slot=GALAXY_SLOT):
    """Star-field correction to the model stamps at ``pos``, ``(n, n_model,
    n_model)``.

    The ``.psf`` file holds the correction to the model's ``(g1, g2, ln T)`` on
    a grid (``STAR_FIELD``, one ``slot`` per ``*_SLOT`` constant) and
    the stamp's derivatives with respect to them (``STAR_FIELD_STAMPS``); see
    :mod:`~tael.star_field`.

    A given model (``SP_GIVEN_PSF_DIR``) may hold only slots 0 and 1, or 0 to 2.
    Slots 2 and 3 are slots 0 and 1 at another flux, so a model without flux
    dependence is read from those; one with it raises
    :class:`MissingStarFieldSlot`.
    """
    return _eval_star_field(
        hdu_list["STAR_FIELD"].data,
        hdu_list["STAR_FIELD_STAMPS"].data.astype(float),
        hdu_list[1].header,
        hdu_list.filename(),
        pos,
        slot=slot,
    )


def without_star_sky(vignets, pos, dotpsf_path):
    """Star ``vignets`` without the leftover sky that the PSF fit took off them.

    The fit measures each star's sky, held-out stars included, and writes it to
    ``STAR_SKY`` in the ``.psf`` file, so that a star's size is compared with a
    model of the same sky. A star the fit did not read (on crowded CCDs it
    draws some) gets the median of its CCD. A model without the table took
    none off, and the vignets come back as they are.
    """
    with fits.open(dotpsf_path) as hdu_list:
        if STAR_SKY_HDU not in hdu_list:
            return vignets
        x, y, level = hdu_list[STAR_SKY_HDU].data.astype(np.float64).T
    if len(pos) == 0 or len(level) == 0:
        return vignets
    dist, near = cKDTree(np.column_stack((x, y))).query(np.asarray(pos, dtype=np.float64))
    sky = np.where(dist < 0.01, level[near], np.median(level))
    return np.where(vignets == -1e30, vignets, vignets - sky[:, None, None]).astype(vignets.dtype)


def sextractor_vignet_offsets(pos, barycentre):
    """SExtractor VIGNET Offsets.

    Sub-pixel offset of each position from the centre of its SExtractor
    ``VIGNET``.

    SExtractor cuts ``VIGNET`` around the 0-indexed pixel
    ``int(mx + 0.49999)``, where ``mx = X_IMAGE - 1`` is the isophotal
    barycentre, and places that pixel at stamp index ``w // 2``. The
    windowed centroid ``XWIN_IMAGE`` can round to a different pixel than
    ``X_IMAGE``, so the offset is measured from the ``X_IMAGE`` pixel.
    Measured on SExtractor 2.25 VIGNETs (shapepipe#989): this convention
    places the HSM centroid of 268 bright stars within 0.03 px of
    ``XWIN_IMAGE``, while rounding ``XWIN_IMAGE`` misplaces 28 of them by a
    whole pixel.

    Parameters
    ----------
    pos : numpy.ndarray
        ``(N, 2)`` 1-indexed image positions the PSF is evaluated at
        (``XWIN_IMAGE``, ``YWIN_IMAGE``).
    barycentre : numpy.ndarray
        ``(N, 2)`` 1-indexed ``X_IMAGE``, ``Y_IMAGE``.

    Returns
    -------
    numpy.ndarray
        ``(N, 2)`` ``(dx, dy)`` offsets in pixels.

    """
    centre_pixel = np.floor(barycentre - 1 + 0.49999)
    return pos - 1 - centre_pixel


def local_wcs_list(wcs, positions):
    """Local WCS List.

    Build a list of local (Jacobian) WCS from an astropy/galsim WCS, one per
    object position. Attaching the local WCS to an object-centred stamp lets
    ``FindAdaptiveMom(use_sky_coords=True)`` measure moments directly in world
    coordinates: at the stamp's ``true_center`` galsim evaluates this local WCS,
    which must therefore be the linearisation of the full WCS *at the object's
    position in the original image*, not at the stamp centre.

    Parameters
    ----------
    wcs : galsim.BaseWCS or astropy.wcs.WCS
        Full (celestial) WCS for the CCD.
    positions : numpy.ndarray
        Object positions ``(N, 2)`` in image (pixel) coordinates.

    Returns
    -------
    list of galsim.JacobianWCS
        One local WCS per object position.

    """
    if not isinstance(wcs, galsim.BaseWCS):
        wcs = galsim.AstropyWCS(wcs=wcs)
    positions = np.asarray(positions, dtype=float)
    n_pos = len(positions)
    if n_pos == 0:
        return []
    if isinstance(wcs, galsim.wcs.CelestialWCS):
        # Vectorized equivalent of galsim.wcs.CelestialWCS._local (dx=dy=1 px).
        x0 = positions[:, 0] - wcs.x0
        y0 = positions[:, 1] - wcs.y0
        x_all = np.concatenate((x0, x0 + 1.0, x0 - 1.0, x0, x0))
        y_all = np.concatenate((y0, y0, y0, y0 + 1.0, y0 - 1.0))
        ra, dec = wcs._radec(x_all, y_all, None)
        ra = ra.reshape(5, n_pos)
        dec = dec.reshape(5, n_pos)
        ra0 = ra[0:1]
        ra = np.where(ra < ra0 - np.pi, ra + 2.0 * np.pi, ra)
        ra = np.where(ra > ra0 + np.pi, ra - 2.0 * np.pi, ra)
        factor = galsim.radians / galsim.arcsec
        cosdec = np.cos(dec[0])
        dudx = -0.5 * (ra[1] - ra[2]) * cosdec * factor
        dudy = -0.5 * (ra[3] - ra[4]) * cosdec * factor
        dvdx = 0.5 * (dec[1] - dec[2]) * factor
        dvdy = 0.5 * (dec[3] - dec[4]) * factor
        jwc = galsim.JacobianWCS
        return [
            jwc(float(a), float(b), float(c), float(d))
            for a, b, c, d in zip(dudx, dudy, dvdx, dvdy)
        ]
    return [
        wcs.local(image_pos=galsim.PositionD(float(x), float(y)))
        for x, y in positions
    ]


_MGRID_CACHE = {}


def _cached_mgrid_1based(ny, nx):
    key = (ny, nx)
    val = _MGRID_CACHE.get(key)
    if val is None:
        val = np.mgrid[:ny, :nx] + 1.0
        _MGRID_CACHE[key] = val
    return val


def compute_psf_shapes_batch(
    stamps, wcs_list=None, *, badpix=None, return_details=False
):
    """HSM adaptive + vectorized fourth moments for a batch of PSF stamps."""
    if import_fail:
        raise ImportError("Galsim is required to get shapes information")
    stamps = np.ascontiguousarray(stamps, dtype=np.float64)
    n_obj = len(stamps)
    if n_obj == 0:
        empty = np.empty((0, len(_HSM_ROW)), dtype=float)
        if return_details:
            return (
                empty,
                np.empty(0, dtype=float),
                np.empty(0, dtype=float),
                np.empty(0, dtype=np.int64),
            )
        return empty

    badpix_arr = None if badpix is None else np.ascontiguousarray(badpix, dtype=bool)
    psf_moms = []
    for i in range(n_obj):
        mask = (
            None
            if badpix_arr is None
            else Image(np.ascontiguousarray(badpix_arr[i], dtype=np.int32))
        )
        if wcs_list is not None:
            m = hsm.FindAdaptiveMom(
                Image(stamps[i], wcs=wcs_list[i]),
                badpix=mask,
                strict=False,
                use_sky_coords=True,
            )
        else:
            m = hsm.FindAdaptiveMom(
                Image(stamps[i]), badpix=mask, strict=False
            )
        psf_moms.append(m)

    ny, nx = stamps.shape[1], stamps.shape[2]
    x0 = 0.5 * (nx + 1)
    y0 = 0.5 * (ny + 1)

    out = np.zeros((n_obj, len(_HSM_ROW)), dtype=float)
    cx_off = np.full(n_obj, np.nan, dtype=float)
    cy_off = np.full(n_obj, np.nan, dtype=float)
    statuses = np.zeros(n_obj, dtype=np.int64)
    valid_idx = []
    for i, m in enumerate(psf_moms):
        out[i, 0] = m.observed_shape.g1
        out[i, 1] = m.observed_shape.g2
        out[i, 2] = m.moments_sigma
        out[i, 6] = m.moments_rho4
        statuses[i] = m.moments_status
        if m.error_message:
            out[i, 3] = 1.0
        else:
            cx_off[i] = m.moments_centroid.x - x0
            cy_off[i] = m.moments_centroid.y - y0
            valid_idx.append(i)

    if not valid_idx:
        if return_details:
            return out, cx_off, cy_off, statuses
        return out

    valid_arr = np.asarray(valid_idx, dtype=np.int64)
    n_val = len(valid_arr)
    m_sub = [psf_moms[i] for i in valid_idx]
    e1 = np.fromiter((m.observed_shape.e1 for m in m_sub), np.float64, n_val)
    e2 = np.fromiter((m.observed_shape.e2 for m in m_sub), np.float64, n_val)
    sigma4 = np.fromiter((m.moments_sigma for m in m_sub), np.float64, n_val) ** 4
    cx = np.fromiter((m.moments_centroid.x for m in m_sub), np.float64, n_val)
    cy = np.fromiter((m.moments_centroid.y for m in m_sub), np.float64, n_val)

    c = (1.0 + e1) / (1.0 - e1)
    m11 = np.sqrt(sigma4 / (c - 0.25 * e2 * e2 * (1.0 + c) ** 2))
    m00 = c * m11
    m01 = 0.5 * e2 * (m00 + m11)

    det = m00 * m11 - m01 * m01
    inv_a = m11 / det
    inv_d = m00 / det
    inv_b = -m01 / det
    s = np.sqrt(1.0 / det)
    norm_s = np.sqrt(inv_a + inv_d + 2.0 * s)
    s00 = (inv_a + s) / norm_s
    s01 = inv_b / norm_s
    s11 = (inv_d + s) / norm_s

    y_grid, x_grid = _cached_mgrid_1based(ny, nx)
    dx_pix = x_grid - x0
    dy_pix = y_grid - y0
    jacs = (
        np.ascontiguousarray([wcs_list[i].jacobian().getMatrix() for i in valid_idx], dtype=np.float64)
        if wcs_list is not None
        else None
    )
    m4_1 = np.empty(n_val, dtype=np.float64)
    m4_2 = np.empty(n_val, dtype=np.float64)
    chunk = 256
    ranges = [(k0, min(k0 + chunk, n_val)) for k0 in range(0, n_val, chunk)]

    def _m4_chunk(rng):
        k0, k1 = rng
        idx_b = valid_arr[k0:k1]
        if jacs is not None:
            jb = jacs[k0:k1]
            u = jb[:, 0, 0, None, None] * dx_pix + jb[:, 0, 1, None, None] * dy_pix - cx[k0:k1, None, None]
            v = jb[:, 1, 0, None, None] * dx_pix + jb[:, 1, 1, None, None] * dy_pix - cy[k0:k1, None, None]
        else:
            u = x_grid[None] - cx[k0:k1, None, None]
            v = y_grid[None] - cy[k0:k1, None, None]
        sx = s00[k0:k1, None, None] * u + s01[k0:k1, None, None] * v
        sy = s01[k0:k1, None, None] * u + s11[k0:k1, None, None] * v
        sx2 = sx * sx
        sy2 = sy * sy
        iw = np.exp(-0.5 * np.minimum(sx2 + sy2, 120.0)) * stamps[idx_b]
        if badpix_arr is not None:
            iw = np.where(badpix_arr[idx_b], 0.0, iw)
        norm = np.sum(iw, axis=(1, 2))
        m4_1[k0:k1] = np.sum(iw * (sx2 * sx2 - sy2 * sy2), axis=(1, 2)) / norm
        m4_2[k0:k1] = 2.0 * np.sum(iw * (sx * sy * (sx2 + sy2)), axis=(1, 2)) / norm

    _runtime.map_threads(_m4_chunk, ranges)
    out[valid_arr, 4] = m4_1
    out[valid_arr, 5] = m4_2
    if return_details:
        return out, cx_off, cy_off, statuses
    return out


_compute_psf_shapes_batch = compute_psf_shapes_batch


def _fourth_moments(image, moms, wcs=None):
    r"""Fourth-Order Moments.

    @sc [label:frame] fourth-moments-single-frame
    ``moms`` and the pixel-grid mapping must live in one frame. With ``wcs``,
    ``moms`` comes from ``FindAdaptiveMom(use_sky_coords=True)`` on an image
    carrying that same local WCS, and the whitening matrix is built from those
    world-frame moments; mixing frames silently breaks the CCD-orientation
    invariance that ``test_psf_fourth_moments_frame_invariant`` enforces.

    Compute the spin-2 fourth-moment combinations and galsim's spin-0
    ``moments_rho4`` for a single object, given its HSM adaptive-moment result.

    The spin-2 combinations follow the PSFHOME convention: whiten the pixel grid
    with the object's own second-moment matrix ``M`` (so a matched elliptical
    Gaussian becomes a unit circle), Gaussian-weight it, form the centred
    ``p + q = 4`` moments ``M_pq`` over the whitened coordinates ``(u, v)``, and
    return ::

        fourth_moment_1 = M_40 - M_04
        fourth_moment_2 = 2 * (M_13 + M_31)

    **Frame handling.** Whitening with the *symmetric* matrix square root
    ``sqrt(inv(M))`` leaves the whitened axes aligned with the coordinate frame
    in which ``M`` and the grid are built (it rescales along the object's
    principal axes but does not rotate the frame). The spin-2 combinations are
    therefore measured relative to *those* axes. To make them a property of the
    sky and not of the CCD orientation, everything must live in one frame — the
    world frame:

    * ``moms`` comes from ``FindAdaptiveMom(use_sky_coords=True)``, so
      ``observed_shape``, ``moments_sigma`` (arcsec) and ``moments_centroid``
      are already in world ``(u, v)`` coordinates. ``M`` built from them is the
      world-frame second-moment matrix.
    * The pixel grid is mapped to world offsets about the centroid with the local
      WCS Jacobian ``J``: ``world = J @ (pixel - true_center)``. galsim reports
      ``moments_centroid`` relative to the stamp ``true_center``, so subtracting
      it gives ``J @ (pixel - pixel_centroid)`` — the world offset from the
      centroid, in the same arcsec units as ``M``.

    The result is invariant under a re-orientation of the pixel frame (a
    different WCS rotation viewing the same sky object) — the science guarantee
    that motivates the sky-coordinate measurement. When ``wcs`` is ``None`` the
    computation is done consistently in the pixel frame instead (the axes are
    then the CCD axes and the result is *not* frame-invariant); this path exists
    only for the pixel-frame branch.

    Parameters
    ----------
    image : numpy.ndarray
        Object postage stamp (PSF or star vignet), masked pixels already zeroed.
    moms : galsim.hsm.ShapeData
        Adaptive-moment result for ``image``. Measured with
        ``use_sky_coords=True`` when ``wcs`` is provided.
    wcs : galsim.JacobianWCS, optional
        Local WCS at the object position, matching the one attached to the image
        for the ``use_sky_coords`` measurement. ``None`` selects the pixel frame.

    Returns
    -------
    tuple of float
        ``(fourth_moment_1, fourth_moment_2, moments_rho4)``. On an HSM failure
        (``moms.error_message`` set) the spin-2 terms are filled with ``0.0`` and
        ``moments_rho4`` is passed through (``-1`` on failure); the accompanying
        ``FLAG`` column is the source of truth for validity.

    """
    if moms.error_message:
        return 0.0, 0.0, moms.moments_rho4

    ny, nx = image.shape
    # 1-indexed pixel-centre coordinates (galsim Image origin is (1, 1)).
    y_grid, x_grid = _cached_mgrid_1based(ny, nx)

    # Second-moment matrix M with det(M) = sigma**4, built in the measurement
    # frame from the (distortion) ellipticity and size. In sky mode these are
    # world-frame quantities, so M is the world-frame second-moment matrix.
    e1 = moms.observed_shape.e1
    e2 = moms.observed_shape.e2
    sigma4 = moms.moments_sigma**4
    c = (1 + e1) / (1 - e1)
    M = np.zeros((2, 2))
    M[1, 1] = np.sqrt(sigma4 / (c - 0.25 * e2**2 * (1 + c) ** 2))
    M[0, 0] = c * M[1, 1]
    M[0, 1] = M[1, 0] = 0.5 * e2 * (M[0, 0] + M[1, 1])

    if wcs is not None:
        # Map the pixel grid to world offsets about the world centroid.
        x0 = 0.5 * (nx + 1)
        y0 = 0.5 * (ny + 1)
        pix = np.array([x_grid - x0, y_grid - y0])
        jac = wcs.jacobian().getMatrix()  # [[dudx, dudy], [dvdx, dvdy]]
        world = np.einsum("ij,jqp->iqp", jac, pix)
        u = world[0] - moms.moments_centroid.x
        v = world[1] - moms.moments_centroid.y
    else:
        # Pixel frame: offsets straight from the pixel-frame centroid.
        u = x_grid - moms.moments_centroid.x
        v = y_grid - moms.moments_centroid.y

    # Whiten with the symmetric square root of inv(M) via closed-form 2x2 SPD
    # formula (exact to machine precision without scipy.linalg.sqrtm).
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    inv_a = M[1, 1] / det
    inv_d = M[0, 0] / det
    inv_b = -M[0, 1] / det
    s = np.sqrt(1.0 / det)
    norm = np.sqrt(inv_a + inv_d + 2.0 * s)
    sqrt_inv_M = np.array([[inv_a + s, inv_b], [inv_b, inv_d + s]]) / norm
    std_pos = np.einsum("ij,jqp->iqp", sqrt_inv_M, np.array([u, v]))
    std_x, std_y = std_pos[0], std_pos[1]

    weight = np.exp(-0.5 * (std_x**2 + std_y**2))
    image_weight = weight * image
    normalization = np.sum(image_weight)

    def _m(p, q):
        return np.sum(image_weight * std_x**p * std_y**q) / normalization

    fourth_moment_1 = _m(4, 0) - _m(0, 4)
    fourth_moment_2 = 2 * (_m(1, 3) + _m(3, 1))
    return fourth_moment_1, fourth_moment_2, moms.moments_rho4


# One HSM shape row per object, in this order; ``_hsm_columns`` names them.
_HSM_ROW = ("G1", "G2", "SIGMA", "FLAG", "M4_1", "M4_2", "RHO4")


def _failed_shapes(n_obj):
    """HSM shape rows of ``n_obj`` objects without a stamp: NaN and flagged."""
    shapes = np.full((n_obj, len(_HSM_ROW)), np.nan)
    shapes[:, _HSM_ROW.index("FLAG")] = 1
    return shapes


def _hsm_row(image, moms, wcs=None):
    """HSM shape row for one object, ordered as ``_HSM_ROW``."""
    return [
        moms.observed_shape.g1,
        moms.observed_shape.g2,
        moms.moments_sigma,
        int(bool(moms.error_message)),
        *_fourth_moments(image, moms, wcs),
    ]


def _hsm_columns(shapes, obj):
    """Named ``HSM_*_<obj>`` columns from HSM shape rows.

    @sc [label:schema] hsm-column-grammar
    The only place the ``_HSM_ROW`` slot order meets the column grammar:
    sigma is stored as ``T`` (``cs_util.size.sigma_to_T``), ``FLAG`` as int,
    the fourth moments under ``M4_1``/``M4_2``/``RHO4``. Every writer in this
    module (single-epoch, validation, multi-epoch) goes through here.

    Parameters
    ----------
    shapes : numpy.ndarray
        Shape rows, ``(n_obj, len(_HSM_ROW))`` or a single ``(len(_HSM_ROW),)``
        row; a single row yields Python scalars.
    obj : str
        Object token: ``"PSF"``, ``"PSF_GAL"``, ``"PSF_GAL_ZEROFLUX"`` or
        ``"STAR"``.

    Returns
    -------
    dict
        Column name -> values.

    """
    from cs_util import size as cs_size

    shapes = np.asarray(shapes)
    col = {name: shapes[..., i] for i, name in enumerate(_HSM_ROW)}
    out = {
        f"HSM_G1_{obj}": col["G1"],
        f"HSM_G2_{obj}": col["G2"],
        f"HSM_T_{obj}": cs_size.sigma_to_T(col["SIGMA"]),
        f"HSM_FLAG_{obj}": col["FLAG"].astype(int),
        f"HSM_M4_1_{obj}": col["M4_1"],
        f"HSM_M4_2_{obj}": col["M4_2"],
        f"HSM_RHO4_{obj}": col["RHO4"],
    }
    if shapes.ndim == 1:
        out = {key: np.asarray(val).item() for key, val in out.items()}
    return out


def psfex_monomials(groups, degrees):
    """Exponents of PSFEx's polynomial terms, in its basis order.

    PSFEx enumerates terms as an odometer over the context dimensions in
    ``PSFVAR_KEYS`` order: the first dimension's exponent is raised while its
    group's degree budget allows, otherwise it is reset to zero and the next
    dimension is raised. For one group of (x, y) at degree 2 this is
    1, x, x², y, xy, y².

    Parameters
    ----------
    groups : list of int
        1-based group of each context dimension (``POLGRPn``)
    degrees : list of int
        Degree of each group (``POLDEGn``)

    Returns
    -------
    numpy.ndarray
        ``(n_terms, n_dim)`` exponents

    """
    budget = list(degrees)
    expo = [0] * len(groups)
    terms = [tuple(expo)]
    while True:
        for dim, grp in enumerate(groups):
            if budget[grp - 1] > 0:
                expo[dim] += 1
                budget[grp - 1] -= 1
                break
            budget[grp - 1] += expo[dim]
            expo[dim] = 0
        else:
            return np.array(terms)
        terms.append(tuple(expo))


def reserve_star_stats(star_shapes, psf_shapes):
    """Reserve-Star Statistics.

    Summarise how well a CCD's PSF model predicts its reserve stars, the
    held-out split PSFEx did not fit.

    @sc [decision:star_selection_psf.psf_reserve_gate]
    Only stars whose star and PSF HSM moments both succeeded count. A star's
    ellipticity residual is the modulus ``|g_star - g_psf|`` of the
    reduced-shear difference, its size residual ``|T_star - T_psf| / T_star``.
    The CCD is summarised by their medians, which a few odd stars (a blend, a
    cosmic ray) do not move and a model fitted to galaxies or damaged stars
    does.

    Parameters
    ----------
    star_shapes, psf_shapes : numpy.ndarray
        HSM shape rows (``_HSM_ROW``) of the reserve stars and of the PSF
        model at their positions, ``(n_star, len(_HSM_ROW))``.

    Returns
    -------
    tuple
        ``(n, median_dg, median_dT)``; the medians are NaN when ``n`` is 0.

    """
    star = _hsm_columns(star_shapes, "STAR")
    psf = _hsm_columns(psf_shapes, "PSF")
    ok = (star["HSM_FLAG_STAR"] == 0) & (psf["HSM_FLAG_PSF"] == 0)
    if not ok.any():
        return 0, np.nan, np.nan
    dg = np.hypot(
        star["HSM_G1_STAR"] - psf["HSM_G1_PSF"],
        star["HSM_G2_STAR"] - psf["HSM_G2_PSF"],
    )[ok]
    t_star = star["HSM_T_STAR"][ok]
    dT = np.abs(t_star - psf["HSM_T_PSF"][ok]) / t_star
    return int(ok.sum()), float(np.median(dg)), float(np.median(dT))


def reserve_gate_passes(n, median_dg, median_dT, max_dg, max_dT, ref_n=0):
    """Reserve-Star Gate Verdict.

    @sc [decision:star_selection_psf.psf_reserve_gate]
    A CCD's PSF model passes when neither median residual of
    :func:`reserve_star_stats` exceeds its threshold. A model no reserve star
    can measure (``n`` is 0) fails: nothing vouches for it.

    When ``ref_n > 0``, thresholds for sparse CCDs with ``n < ref_n`` widen by
    ``sqrt(ref_n / max(n, 3))`` to track the finite-sample scatter of the
    sample median (e.g., under a 90/10 train/reserve split) while clamping the
    widening factor below ``n = 3`` so severely broken models with 1–2 reserve
    stars are still rejected. CCDs with ``n >= ref_n`` use ``max_dg`` and
    ``max_dT`` unchanged.

    Returns
    -------
    bool
        ``True`` if the model passes

    """
    if n <= 0:
        return False
    scale = (
        float(np.sqrt(max(1.0, ref_n / max(n, 3))))
        if ref_n and ref_n > 0
        else 1.0
    )
    return bool(median_dg <= max_dg * scale and median_dT <= max_dT * scale)


def true_psf_path(exp_name, ccd):
    """The image simulation's input PSF model for one exposure and CCD.

    Image-simulation diagnostic: with ``SP_TRUE_PSF_DIR`` set to a directory of
    the simulation's input ``.psf`` files (``*-<exposure>-<ccd>.psf``), the
    multi-epoch shape measurement renders each epoch's PSF from the input model
    instead of the fitted one. The fitted model still decides which epochs are
    kept, so both runs measure the same epochs. The validation pass evaluates
    the galaxies' PSF at the held-out stars from the input model too, so the
    variable is set for the exposures as for the tiles.
    """
    directory = os.environ["SP_TRUE_PSF_DIR"]
    paths = glob.glob(f"{directory}/*-{exp_name}-{ccd}.psf")
    if len(paths) != 1:
        raise FileNotFoundError(
            f"{len(paths)} input PSF models for exposure {exp_name}, CCD {ccd}"
            f" in {directory}"
        )
    return paths[0]



@functools.lru_cache(maxsize=256)
def _load_psfex_cached(dotpsfpath, mtime_ns, size):
    """Read and cache one PSFEx ``.psf`` file's header, basis and star-field arrays."""
    with fits.open(dotpsfpath) as hdu_list:
        hdu = hdu_list[1]
        hdr = hdu.header.copy()
        basis = (
            np.ascontiguousarray(hdu.data[0][0], dtype=np.float64)
            if hdu.data is not None and len(hdu.data) > 0
            else None
        )
        sf_grids = (
            np.ascontiguousarray(hdu_list["STAR_FIELD"].data, dtype=np.float64)
            if "STAR_FIELD" in hdu_list else None
        )
        sf_stamps = (
            np.ascontiguousarray(hdu_list["STAR_FIELD_STAMPS"].data, dtype=np.float64)
            if "STAR_FIELD_STAMPS" in hdu_list else None
        )
    return hdr, basis, sf_grids, sf_stamps


_DEG2_EXPO = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [0, 2]])


def _poly_coeffs(context, expo):
    if expo.shape == (6, 2) and np.array_equal(expo, _DEG2_EXPO):
        x = context[:, 0]
        y = context[:, 1]
        out = np.empty((len(x), 6), dtype=np.float64)
        out[:, 0] = 1.0
        out[:, 1] = x
        out[:, 2] = x * x
        out[:, 3] = y
        out[:, 4] = x * y
        out[:, 5] = y * y
        return out
    return np.prod(context[:, None, :] ** expo[None], axis=2)


def evaluate_psfex(
    dotpsfpath,
    pos,
    *,
    star_thresh,
    chi2_thresh,
    offsets=None,
    reserve_verdict=False,
    star_field_slot=GALAXY_SLOT,
    chrom_sed=None,
    w_log=None,
):
    """PSFEx model stamps at CCD positions, or the sentinel of a declining gate.

    The evaluation behind :meth:`PSFExInterpolator.interpsfex`, which documents
    the parameters and the gates; ``star_thresh`` and ``chi2_thresh`` are the
    interpolator's settings of the same name. ``pos`` are 1-indexed CCD pixels, as SExtractor's ``XWIN_IMAGE``.
    """
    try:
        st = os.stat(dotpsfpath)
    except OSError:
        return FILE_NOT_FOUND

    try:
        hdr, PSF_basis, sf_grids, sf_stamps = _load_psfex_cached(
            dotpsfpath, st.st_mtime_ns, st.st_size
        )
    except OSError as err:
        if w_log is not None:
            w_log.info(f"Psf model file {dotpsfpath} empty or corrupt.")
            w_log.info(f"Error: {err=}, {type(err)=}")
        raise

    # Check number of stars used to compute the PSF
    if hdr["ACCEPTED"] < star_thresh:
        return NOT_ENOUGH_STARS
    if hdr["CHI2"] > chi2_thresh:
        return BAD_CHI2
    if reserve_verdict and not hdr.get("RSV_OK", True):
        return BAD_RESERVE

    sampling = hdr["PSF_SAMP"]
    lanczos_a = int(hdr.get("JPSF_LA", 3))
    n_grp = hdr.get("POLNGRP", 1)
    degs = [hdr.get(f"POLDEG{grp + 1}") or 0 for grp in range(n_grp)]
    if hdr.get("POLNAXIS") == 0 or all(deg == 0 for deg in degs):
        # Constant PSF model: PSF_basis may be 2D (ny, nx) or 3D (1, ny, nx).
        base = PSF_basis if PSF_basis.ndim == 2 else PSF_basis[0]
        PSFs = np.repeat(base[None, :, :], len(pos), axis=0)
        return native_psf_stamps(
            PSFs, sampling, offsets, lanczos_a=lanczos_a
        )

    pos_arr = np.asarray(pos, dtype=np.float64)
    n_pos = len(pos_arr)
    n_mod_y, n_mod_x = PSF_basis.shape[-2], PSF_basis.shape[-1]
    if n_pos == 0:
        n_native = n_mod_x if (sampling == 1 and offsets is None) else (int(n_mod_x * sampling) | 1)
        return np.empty((0, n_native, n_native), dtype=np.float64)

    context = np.empty((n_pos, 2), dtype=np.float64)
    context[:, 0] = (pos_arr[:, 0] - hdr["POLZERO1"]) / hdr["POLSCAL1"]
    context[:, 1] = (pos_arr[:, 1] - hdr["POLZERO2"]) / hdr["POLSCAL2"]
    expo = psfex_monomials(
        [hdr.get(f"POLGRP{idx + 1}", 1) for idx in range(2)], degs
    )
    coeffs = _poly_coeffs(context, expo)

    # Combine polynomial, star-field, and chromatic weights before a single BLAS GEMM.
    sf_weights = None
    if sf_grids is not None:
        grid = _select_star_field_slot(sf_grids, hdr, dotpsfpath, star_field_slot)
        sf_weights = on_ccd_grid(grid, pos_arr)

    if chrom_sed is not None:
        chrom_mode = str(hdr.get("JPSF_CM", "none")).strip().lower()
        if chrom_mode in ("", "none") or sf_stamps is None:
            raise ValueError(
                f"Chromatic SED evaluation requested for {dotpsfpath}, "
                f"but PSF lacks active chromaticity (JPSF_CM={hdr.get('JPSF_CM')!r}, "
                f"has_stamps={sf_stamps is not None})"
            )
        from tael.colour_term import (
            evaluate_chromatic_3_from_header,
            focal_plane_arcmin,
        )

        b_ln, v_dcr, c_valid = chrom_sed
        ccd_id = _ccd_id_from_path(dotpsfpath)
        xa_arcmin, ya_arcmin = focal_plane_arcmin(ccd_id, pos_arr)
        delta3 = evaluate_chromatic_3_from_header(
            hdr, b_ln, v_dcr, c_valid, xa_arcmin, ya_arcmin
        )
        if sf_weights is not None:
            sf_weights[:, :3] += delta3
        else:
            sf_weights = delta3
            sf_stamps = sf_stamps[:3]

    n_b = PSF_basis.shape[0]
    if sf_weights is not None:
        all_weights = np.concatenate((coeffs, sf_weights), axis=1)
        all_basis = np.concatenate(
            (PSF_basis.reshape(n_b, n_mod_y * n_mod_x), sf_stamps.reshape(sf_weights.shape[1], n_mod_y * n_mod_x)),
            axis=0,
        )
    else:
        all_weights = coeffs
        all_basis = PSF_basis.reshape(n_b, n_mod_y * n_mod_x)

    if sampling == 1 and offsets is None:
        return (all_weights @ all_basis).reshape(n_pos, n_mod_y, n_mod_x)

    # Chunk the model-stamp GEMM + banded Lanczos resampling to keep peak RAM modest.
    if n_pos <= 1024:
        PSFs = (all_weights @ all_basis).reshape(n_pos, n_mod_y, n_mod_x)
        return native_psf_stamps(PSFs, sampling, offsets, lanczos_a=lanczos_a)

    n_native = int(n_mod_x * sampling) | 1
    out = np.empty((n_pos, n_native, n_native), dtype=np.float64)
    offsets_c = None if offsets is None else np.ascontiguousarray(offsets, dtype=np.float64)
    chunk = 1024
    for start in range(0, n_pos, chunk):
        stop = min(start + chunk, n_pos)
        psfs_chunk = (all_weights[start:stop] @ all_basis).reshape(stop - start, n_mod_y, n_mod_x)
        off_chunk = None if offsets_c is None else offsets_c[start:stop]
        out[start:stop] = native_psf_stamps(psfs_chunk, sampling, off_chunk, lanczos_a=lanczos_a)
    return out


def evaluate_galaxy_psf(
    dotpsfpath,
    exp_name,
    ccd,
    pos,
    *,
    held_out=False,
    reference_flux=False,
    offsets=None,
    w_log=None,
    **settings,
):
    """Stamps of the PSF galaxies receive on one CCD, or the sentinel of a
    declining gate.

    The model at ``dotpsfpath`` in its :func:`galaxy_slot`, or the image
    simulation's input model (:func:`true_psf_path`) where the gates accept the
    one at ``dotpsfpath``. ``settings`` are :func:`evaluate_psfex`'s remaining
    arguments.
    """
    true_psf = bool(os.environ.get("SP_TRUE_PSF_DIR"))
    psfs = evaluate_psfex(
        dotpsfpath,
        pos,
        offsets=offsets,
        star_field_slot=(
            GALAXY_SLOT if true_psf else galaxy_slot(held_out, reference_flux)
        ),
        w_log=w_log,
        **settings,
    )
    if isinstance(psfs, str) or not true_psf:
        return psfs
    return evaluate_psfex(
        true_psf_path(exp_name, ccd),
        pos,
        star_thresh=0,
        chi2_thresh=np.inf,
        offsets=offsets,
        star_field_slot=galaxy_slot(reference_flux=reference_flux),
        w_log=w_log,
    )


