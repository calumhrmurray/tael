# tael

Multi-CCD chromatic pixel-PSF modelling and evaluation for astronomical exposures.

Extracted from [ShapePipe](https://github.com/CosmoStat/shapepipe) (`modules/jax_psf_package/`, `modules/psfex_reg_package/`, and the evaluation core of `modules/psfex_interp_package/`) with full git history preserved. Almost all of the PSF model, Gaussian process residual field, brighter-fatter term, and chromatic evaluation were written by **Cail Daley**, building on earlier ShapePipe / CosmoStat PSF infrastructure by **Martin Kilbinger**, **Morgan Schmitz**, **Axel Guinot**, **Sacha Guerrini**, **Samuel Farrens**, and **Calum Murray**.

## What it does

`tael` models the point spread function (PSF) of an exposure from its stars across all CCDs and evaluates that PSF at each galaxy, accounting for position, brightness, and colour. **It does not measure galaxy shapes.**

1. **Joint multi-CCD pixel basis (`pixel_field.py`)**: fits one shared exposure mean PSF `P0` (at 0.7-pixel oversampling) plus 6 second-order polynomial modes per CCD, coupled across the focal plane by an eighth-order prior and per-CCD steps via preconditioned conjugate gradients in JAX.
2. **Anisotropic Gaussian process residuals (`gp_kernel.py`, `render.py`)**: interpolates per-star `(e1, e2, size)` residuals across the focal plane with an exponential kernel whose scale and anisotropy are fitted per exposure, and maps them back to pixels via derivative images.
3. **Brightness and colour (`colour_term.py`, `chromatic.py`)**: fits a linear brighter-fatter size slope per exposure (evaluated at zero flux for galaxies) and applies a physical chromatic PSF shift parameterized by each object's `(b_ln, V_DCR)` spectral moments.
4. **Leave-one-out diagnostics and evaluation (`star_fit.py`, `star_field.py`, `evaluate.py`)**: stores leave-one-star-out model perturbations alongside the `.psf` file and evaluates native-pixel PSF stamps and adaptive moments at arbitrary galaxy positions.

## Installation

```bash
pip install .
# With GalSim (adaptive moments) and Gaia HDF5 support:
pip install ".[hsm,gaia]"
```

## Full-CCD forward model example

Run [`examples/simulated_psf.py`](examples/simulated_psf.py) to generate a full-CCD (`2048 × 4612` px) component-separation map showing how `tael` decomposes the PSF into its base mean stamp `P0`, Stage-1 smooth optics polynomial, Stage-2 anisotropic Gaussian process atmosphere, brighter-fatter flux term, and physical chromatic shift (seeing + optics + DCR):

![tael full-CCD component separation](assets/tael_components.png)

```python
import tael

cfg = tael.default_nonaffine_config()
result = tael.fit_rung2_nonaffine_exposure(exposure_data, cfg)
```

## License and attribution

MIT License — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff). Originally developed as part of ShapePipe (CosmoStat).
