"""PSF STAR FIELD.

The grid on which a ``.psf`` file holds the correction to a CCD's PSF model that follows
the PSF between the stars:

``STAR_FIELD``
    The correction ``(dg1_fp, dg2_fp, dT/T)`` in the sky-aligned focal-plane frame, on a
    grid spanning the CCD in CCD-local ``(u_loc, v_loc)`` coordinates,
    ``(4, 3, GRID_NY, GRID_NX)``, one index per ``*_SLOT`` of
    :mod:`~tael.evaluate`. A fourth component is
    the brighter-fatter effect's own stamp.
``STAR_FIELD_STAMPS``
    The derivative of the CCD's model stamp with respect to each of them, rotated into the
    CCD's local pixel frame, ``(3, n_model, n_model)``.

Frame and pixel-indexing conventions
------------------------------------
- **Rotated chips (HSC CCDs 100–103):** On chips with ``rot90 in {0, 2}`` (all 40
  MegaCam CCDs and HSC CCDs 0–99), local and focal-plane spin-2 ellipticities coincide:
  ``(g1_loc, g2_loc) == (g1_fp, g2_fp)``. On chips rotated by ±90 deg
  (``rot90 in {1, 3}``, HSC CCDs 100–103), ``(g1_loc, g2_loc) == (-g1_fp, -g2_fp)``.
  Because ``STAR_FIELD_STAMPS`` holds ``rotate_stamp_to_local(dS_fp / dtheta_fp)``, the
  linear combination ``sum_k STAR_FIELD[slot, k] * STAR_FIELD_STAMPS[k]`` directly
  produces the exact CCD-local stamp perturbation on all four orientations. Callers
  reading ``STAR_FIELD[slot, :2]`` directly as local-frame ``(dg1, dg2)`` must negate
  those two channels on ``rot90 % 2 == 1`` chips.
- **Pixel indexing:** ``MEGACAM`` positions are 1-indexed SExtractor pixel coordinates
  (``XWIN_IMAGE`` in ``[1, 2048]``, ``YWIN_IMAGE`` in ``[1, 4612]``, center
  ``(1024.5, 2306.5)``); ``HSC`` positions are 0-indexed LSST/HSC pixel coordinates
  (``x`` in ``[0, 2047]``, ``y`` in ``[0, 4175]``, center ``(1023.5, 2087.5)``).

:func:`~tael.evaluate.star_field_stamps`
adds their product to the model stamps wherever the PSF is evaluated.
"""

import galsim
import numpy as np
from scipy.ndimage import map_coordinates

from tael import psfex_reg as reg
from tael.camera import MEGACAM, CameraGeometry

ARCMIN = 0.187 / 60  # arcmin per pixel
GRID_NX, GRID_NY = 9, 19  # nodes 0.8 arcmin apart, edges included


def moments(stamps, masks=None):
    """Adaptive moments ``(g1, g2, T)`` of stamps in the pixel frame, NaN where
    the measurement fails."""
    out = np.full((len(stamps), 3), np.nan)
    for i, stamp in enumerate(stamps):
        bad = None if masks is None else galsim.Image(masks[i].astype(np.int32))
        m = galsim.hsm.FindAdaptiveMom(
            galsim.Image(np.ascontiguousarray(stamp, dtype=float)),
            badpix=bad,
            strict=False,
        )
        if not m.error_message:
            shape = m.observed_shape
            out[i] = shape.g1, shape.g2, 2 * m.moments_sigma**2
    return out


def points(ccd, u, v, camera: CameraGeometry = MEGACAM):
    """Focal-plane geometry of points at ``u, v`` in [-1, 1] on a CCD, given in
    the CCD's own frame."""
    u_fp, v_fp = camera.local_uv_to_fp_uv(ccd, u, v)
    cx, cy = camera.ccd_center_fp(ccd)
    lx_fp, ly_fp = camera.ccd_half_size_fp(ccd)
    x, y = cx + u_fp * lx_fp, cy + v_fp * ly_fp
    return {
        "ccd": np.full(len(u_fp), ccd),
        "xy": np.column_stack([x, y]) * camera.arcmin_per_pix,
        "modes": reg.ortho_design(u_fp, v_fp),
        "poly": camera.focal_plane_poly(x, y) * camera.fp_poly_rms,
    }


def grid_nodes():
    """``(u, v)`` of the grid nodes, the v axis varying slowest."""
    v, u = np.meshgrid(
        np.linspace(-1, 1, GRID_NY), np.linspace(-1, 1, GRID_NX), indexing="ij"
    )
    return u.ravel(), v.ravel()


def on_ccd_grid(
    grid,
    pos,
    camera: CameraGeometry = MEGACAM,
    *,
    polzero: tuple[float, float] | None = None,
    polscal: tuple[float, float] | None = None,
):
    """Bilinear values ``(n, k)`` at pixel positions ``pos`` of ``k`` maps
    ``(k, ny, nx)`` whose nodes span the CCD edge to edge.

    ``pos`` uses ``camera``'s native pixel convention (1-indexed for ``MEGACAM``,
    0-indexed for ``HSC``). When ``polzero`` and ``polscal`` are provided (for
    example from FITS ``POLZERO{1,2}`` / ``POLSCAL{1,2}`` cards), they define
    ``(u, v) = ((x - polzero[0]) / polscal[0], (y - polzero[1]) / polscal[1])``
    directly instead of ``camera.ccd_coordinates(pos)``.
    """
    p = np.asarray(pos, dtype=float)
    if polzero is not None and polscal is not None:
        u = (p[:, 0] - float(polzero[0])) / float(polscal[0])
        v = (p[:, 1] - float(polzero[1])) / float(polscal[1])
    else:
        u, v = camera.ccd_coordinates(p)
    ny, nx = grid.shape[1:]
    at = [(v + 1) / 2 * (ny - 1), (u + 1) / 2 * (nx - 1)]
    return np.column_stack(
        [map_coordinates(g, at, order=1, mode="nearest") for g in grid]
    )
