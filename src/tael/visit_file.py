"""One file per visit for the PSF model of a whole camera.

:func:`write_visit_psf` stores what :func:`~tael.pipeline.jax_nonaffine_star_fields`
returns for all chips of a visit in one compressed ``.npz``; :func:`read_visit_psf`
gives each chip back with its arrays, shared visit parameters, per-chip ``meta``, and
visit-level ``visit``/``band``/``about`` metadata. Neither needs JAX.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import uuid

import numpy as np

PER_CHIP = ("B_loc", "grid", "stamps", "n_train", "chi2")
PER_VISIT = (
    "sampling", "lanczos_a", "fwhm_pix", "camera", "polzero1", "polscal1", "polzero2", "polscal2",
)
_EMPTY_VISIT_DEFAULTS = {
    "sampling": np.nan,
    "lanczos_a": 0,
    "fwhm_pix": np.nan,
    "camera": "",
    "polzero1": np.nan,
    "polscal1": np.nan,
    "polzero2": np.nan,
    "polscal2": np.nan,
}


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_visit_psf(path, visit, band, chips, **about):
    """Atomically write ``chips`` (``{chip: dict}``) of ``visit``; ``about`` is stored as JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    numbers = sorted(int(c) for c in chips)
    if numbers:
        first = chips[numbers[0]]
        arrays = {k: np.array([chips[c][k] for c in numbers]) for k in PER_CHIP}
        arrays = {k: a.astype(np.float32) if a.dtype == np.float64 else a for k, a in arrays.items()}
        shared = {k: first[k] for k in PER_VISIT}
        meta = {str(c): dict(chips[c].get("meta", {})) for c in numbers}
    else:
        arrays = {
            "B_loc": np.empty((0, 0, 0, 0), dtype=np.float32),
            "grid": np.empty((0, 0, 0, 0, 0), dtype=np.float32),
            "stamps": np.empty((0, 0, 0, 0), dtype=np.float32),
            "n_train": np.empty((0,), dtype=np.int64),
            "chi2": np.empty((0,), dtype=np.float32),
        }
        shared = dict(_EMPTY_VISIT_DEFAULTS)
        meta = {}

    partial = out_path.parent / f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part.npz"
    try:
        np.savez_compressed(
            partial,
            visit=visit,
            band=str(band),
            chip=np.array(numbers, dtype=np.int32),
            meta=json.dumps(meta, default=_json_default),
            about=json.dumps(about, default=_json_default),
            **shared,
            **arrays,
        )
        os.replace(partial, out_path)
    except BaseException:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass
        raise


def read_visit_psf_info(path) -> dict:
    """Read visit-level metadata (``visit``, ``band``, ``about``, ``chips``, ``meta``) without loading stamp arrays."""
    with np.load(path) as f:
        visit = f["visit"].item()
        band = str(f["band"].item())
        numbers = [int(c) for c in f["chip"].tolist()]
        raw_meta = json.loads(str(f["meta"].item())) if "meta" in f.files else {}
        meta = {int(k): v for k, v in raw_meta.items()}
        about = json.loads(str(f["about"].item())) if "about" in f.files else {}
        shared = {k: f[k].item() for k in PER_VISIT if k in f.files}
    return {
        "visit": visit,
        "band": band,
        "about": about,
        "chips": numbers,
        "meta": meta,
        **shared,
    }


def read_visit_psf(path, *, return_info: bool = False):
    """Read ``{chip: dict}`` with ``PER_CHIP``, ``PER_VISIT``, ``meta``, ``visit``, ``band``, and ``about``.

    When ``return_info=True``, returns ``(chips, info)`` where ``info`` carries visit-level
    ``visit``, ``band``, and ``about`` even if ``chips`` is empty.
    """
    with np.load(path) as f:
        visit = f["visit"].item()
        band = str(f["band"].item())
        numbers = [int(c) for c in f["chip"].tolist()]
        raw_meta = json.loads(str(f["meta"].item())) if "meta" in f.files else {}
        meta = {int(k): v for k, v in raw_meta.items()}
        about = json.loads(str(f["about"].item())) if "about" in f.files else {}
        if numbers:
            arrays = {k: f[k] for k in PER_CHIP}
            shared = {k: f[k].item() for k in PER_VISIT}
            chips = {
                c: {
                    **shared,
                    **{k: a[i] for k, a in arrays.items()},
                    "meta": meta.get(c, {}),
                    "visit": visit,
                    "band": band,
                    "about": dict(about),
                }
                for i, c in enumerate(numbers)
            }
        else:
            chips = {}
    if return_info:
        return chips, {"visit": visit, "band": band, "about": about}
    return chips


def evaluate_visit_psf(
    chip: dict,
    pos: np.ndarray,
    *,
    ccd: int | None = None,
    offsets: np.ndarray | None = None,
    slot: int = 0,
    chrom_sed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Evaluate native-pixel PSF stamps from one chip dict returned by :func:`read_visit_psf`.

    Evaluates the local degree-2 polynomial basis ``B_loc``, adds the Stage-2
    ``STAR_FIELD`` correction from ``grid[slot]`` using the chip's stored
    ``polzero{1,2}`` / ``polscal{1,2}`` scaling, optionally adds the camera- and
    band-parameterized chromatic shift from ``chip['meta']``, and resamples to
    native pixels via separable Lanczos interpolation without requiring JAX.
    """
    from tael.camera import get_camera
    from tael.colour_term import (
        focal_plane_arcmin,
        get_band_chromatic,
        hsc_chromatic_tensor,
        predict_physical_chromatic_moments,
    )
    from tael.evaluate import native_psf_stamps
    from tael.star_field import on_ccd_grid

    p = np.asarray(pos, dtype=np.float64)
    pz1, ps1 = float(chip["polzero1"]), float(chip["polscal1"])
    pz2, ps2 = float(chip["polzero2"]), float(chip["polscal2"])
    u = (p[:, 0] - pz1) / ps1
    v = (p[:, 1] - pz2) / ps2
    coeffs = np.column_stack([np.ones_like(u), u, u * u, v, u * v, v * v])
    stamps_mod = np.einsum("nm,mij->nij", coeffs, np.asarray(chip["B_loc"], dtype=np.float64))

    grid = np.asarray(chip["grid"][int(slot)], dtype=np.float64)
    stamps_deriv = np.asarray(chip["stamps"], dtype=np.float64)
    d_vals = on_ccd_grid(grid, p, polzero=(pz1, pz2), polscal=(ps1, ps2))
    stamps_mod = stamps_mod + np.einsum("nk,kij->nij", d_vals, stamps_deriv)

    if chrom_sed is not None:
        meta = chip.get("meta") or {}
        mode = str(meta.get("chrom_mode", "none")).strip().lower()
        if mode in ("", "none"):
            raise ValueError(
                f"Chromatic SED evaluation requested, but chip meta has chrom_mode={mode!r}"
            )
        b_ln, v_dcr, c_valid = chrom_sed
        b_arr = np.asarray(b_ln, dtype=np.float64)
        v_arr = np.asarray(v_dcr, dtype=np.float64)
        valid = np.asarray(c_valid, dtype=bool) & np.isfinite(b_arr) & np.isfinite(v_arr)
        if np.any(valid):
            cam_name = str(chip.get("camera", "megacam")).strip().lower()
            band = str(meta.get("chrom_band", chip.get("band", "r"))).strip().lower()
            if cam_name == "hsc":
                params = hsc_chromatic_tensor(
                    band,
                    dcr_size_scale=float(meta.get("dcr_size_scale", 0.03)),
                    dcr_ellip_scale=float(meta.get("dcr_ellip_scale", 0.03)),
                    m1_opt_arcsec2=float(meta.get("m1_opt_arcsec2", 0.0)),
                    m2_opt_arcsec2=float(meta.get("m2_opt_arcsec2", 0.0)),
                )
            else:
                params = get_band_chromatic(cam_name, band).tensor
            chip_id = ccd if ccd is not None else chip.get("ccd")
            if chip_id is not None:
                xa, ya = focal_plane_arcmin(int(chip_id), p, camera=get_camera(cam_name))
            else:
                xa = ya = np.zeros(len(p), dtype=np.float64)
            ref_b = float(meta["ref_b_ln"])
            ref_v = float(meta["ref_v_dcr"])
            g_psf = (
                np.array([float(meta["g1_ccd"]), float(meta["g2_ccd"])], dtype=np.float64)
                if ("g1_ccd" in meta and "g2_ccd" in meta)
                else None
            )
            d3 = predict_physical_chromatic_moments(
                np.where(valid, b_arr, ref_b),
                np.where(valid, v_arr, ref_v),
                float(meta.get("tan2_z", 0.0)),
                float(meta.get("dcr_u1", 0.0)),
                float(meta.get("dcr_u2", 0.0)),
                float(meta.get("T_psf", 0.20)),
                xa_arcmin=xa,
                ya_arcmin=ya,
                params=params,
                b_ln_ref=ref_b,
                v_dcr_ref=ref_v,
                g_psf=g_psf,
            )
            d3 = np.where(valid[:, None], d3, 0.0)
            stamps_mod = stamps_mod + np.einsum("ni,ijk->njk", d3, stamps_deriv[:3])

    return native_psf_stamps(
        stamps_mod,
        float(chip["sampling"]),
        offsets=offsets,
        lanczos_a=int(chip["lanczos_a"]),
    )
