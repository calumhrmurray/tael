"""Multi-CCD chromatic pixel-PSF modelling and evaluation.

Extracted from ShapePipe (https://github.com/CosmoStat/shapepipe).
"""

from .chromatic import ChromaticConfig, resolve_exposure_chromatic
from .colour_term import (
    evaluate_chromatic_3_from_header,
    gaia_star_spectral_moments,
    galaxy_fallback_spectral_moments,
    predict_physical_chromatic_moments,
)
from .data import ExposureData, load_exposure_from_files, load_exposure_from_tar
from .evaluate import (
    compute_psf_shapes_batch,
    evaluate_galaxy_psf,
    evaluate_psfex,
    native_psf_stamps,
    star_field_stamps,
)
from .pipeline import (
    default_nonaffine_config,
    jax_nonaffine_star_fields,
    run_standalone_rung2_exposure,
)
from .pixel_field import Rung2NonAffineConfig, fit_rung2_nonaffine_exposure, fit_rung2_stage1

__all__ = [
    "ChromaticConfig",
    "ExposureData",
    "Rung2NonAffineConfig",
    "compute_psf_shapes_batch",
    "default_nonaffine_config",
    "evaluate_chromatic_3_from_header",
    "evaluate_galaxy_psf",
    "evaluate_psfex",
    "fit_rung2_nonaffine_exposure",
    "fit_rung2_stage1",
    "gaia_star_spectral_moments",
    "galaxy_fallback_spectral_moments",
    "jax_nonaffine_star_fields",
    "load_exposure_from_files",
    "load_exposure_from_tar",
    "native_psf_stamps",
    "predict_physical_chromatic_moments",
    "resolve_exposure_chromatic",
    "run_standalone_rung2_exposure",
    "star_field_stamps",
]
