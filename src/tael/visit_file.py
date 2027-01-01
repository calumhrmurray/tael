"""One file per visit for the PSF model of a whole camera.

:func:`write_visit_psf` stores what :func:`~tael.pipeline.jax_nonaffine_star_fields`
returns for all chips of a visit in one compressed ``.npz``; :func:`read_visit_psf`
gives each chip back in the same form. Neither needs JAX.
"""

import json
import os

import numpy as np

PER_CHIP = ("B_loc", "grid", "stamps", "n_train", "chi2")
PER_VISIT = (
    "sampling", "lanczos_a", "fwhm_pix", "camera", "polzero1", "polscal1", "polzero2", "polscal2",
)


def write_visit_psf(path, visit, band, chips, **about):
    """Write ``chips`` (``{chip: dict}``) of ``visit``; ``about`` is kept as text."""
    numbers = sorted(chips)
    first = chips[numbers[0]]
    arrays = {k: np.array([chips[c][k] for c in numbers]) for k in PER_CHIP}
    arrays = {k: a.astype(np.float32) if a.dtype == np.float64 else a for k, a in arrays.items()}
    meta = {c: {k: v for k, v in chips[c].get("meta", {}).items()} for c in numbers}
    partial = f"{os.fspath(path)}.part.npz"
    np.savez_compressed(
        partial, visit=visit, band=band, chip=np.array(numbers),
        meta=json.dumps(meta, default=lambda v: v.item()), about=json.dumps(about),
        **{k: first[k] for k in PER_VISIT}, **arrays,
    )
    os.replace(partial, path)


def read_visit_psf(path):
    """``{chip: dict}`` with the keys of ``PER_CHIP`` and ``PER_VISIT``."""
    with np.load(path) as f:
        arrays = {k: f[k] for k in PER_CHIP}
        shared = {k: f[k].item() for k in PER_VISIT}
        numbers = f["chip"].tolist()
    return {
        c: {**shared, **{k: a[i] for k, a in arrays.items()}} for i, c in enumerate(numbers)
    }
