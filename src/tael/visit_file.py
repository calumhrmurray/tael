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
