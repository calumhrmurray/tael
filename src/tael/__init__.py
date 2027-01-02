"""Multi-CCD chromatic pixel-PSF modelling and evaluation.

Top-level attributes are loaded lazily so lightweight submodules (such as
``tael.evaluate``, ``tael.colour_term``, and ``tael.psfex_reg``) can be
imported without initialising JAX.
"""

import importlib

_EXPORTS = {
    "BandChromaticSpec": ("tael.colour_term", "BandChromaticSpec"),
    "ChromaticConfig": ("tael.chromatic", "ChromaticConfig"),
    "ExposureData": ("tael.data", "ExposureData"),
    "Rung2NonAffineConfig": ("tael.pixel_field", "Rung2NonAffineConfig"),
    "compute_psf_shapes_batch": ("tael.evaluate", "compute_psf_shapes_batch"),
    "default_nonaffine_config": ("tael.pipeline", "default_nonaffine_config"),
    "evaluate_chromatic_3_from_header": (
        "tael.colour_term",
        "evaluate_chromatic_3_from_header",
    ),
    "evaluate_galaxy_psf": ("tael.evaluate", "evaluate_galaxy_psf"),
    "evaluate_psfex": ("tael.evaluate", "evaluate_psfex"),
    "evaluate_visit_psf": ("tael.visit_file", "evaluate_visit_psf"),
    "fit_rung2_nonaffine_exposure": (
        "tael.pixel_field",
        "fit_rung2_nonaffine_exposure",
    ),
    "fit_rung2_stage1": ("tael.pixel_field", "fit_rung2_stage1"),
    "gaia_star_spectral_moments": (
        "tael.colour_term",
        "gaia_star_spectral_moments",
    ),
    "galaxy_fallback_spectral_moments": (
        "tael.colour_term",
        "galaxy_fallback_spectral_moments",
    ),
    "get_band_chromatic": ("tael.colour_term", "get_band_chromatic"),
    "get_camera": ("tael.camera", "get_camera"),
    "hsc_nonaffine_config": ("tael.pipeline", "hsc_nonaffine_config"),
    "jax_nonaffine_star_fields": ("tael.pipeline", "jax_nonaffine_star_fields"),
    "load_exposure_from_files": ("tael.data", "load_exposure_from_files"),
    "load_exposure_from_tar": ("tael.data", "load_exposure_from_tar"),
    "load_visit_stars_npz": ("tael.visit_stream", "load_visit_stars_npz"),
    "native_psf_stamps": ("tael.evaluate", "native_psf_stamps"),
    "predict_physical_chromatic_moments": (
        "tael.colour_term",
        "predict_physical_chromatic_moments",
    ),
    "read_visit_psf": ("tael.visit_file", "read_visit_psf"),
    "read_visit_psf_info": ("tael.visit_file", "read_visit_psf_info"),
    "resolve_exposure_chromatic": (
        "tael.chromatic",
        "resolve_exposure_chromatic",
    ),
    "run_standalone_rung2_exposure": (
        "tael.pipeline",
        "run_standalone_rung2_exposure",
    ),
    "star_field_stamps": ("tael.evaluate", "star_field_stamps"),
    "stream_visit_psf": ("tael.visit_stream", "stream_visit_psf"),
    "write_visit_psf": ("tael.visit_file", "write_visit_psf"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
