![tael — multi-CCD chromatic pixel-PSF modelling](assets/tael_banner.png)

Written by Calum Murray and Cail Daley.

`tael` models the point spread function (PSF) of an exposure from its stars across all CCDs (MegaCam's 40, or the 104 of Subaru's Hyper Suprime-Cam) and evaluates it at each galaxy, accounting for position, brightness, and colour. **It does not measure galaxy shapes.**

1. **Joint multi-CCD pixel basis (`pixel_field.py`)**: fits one shared exposure mean PSF `P0` (at 0.7-pixel oversampling) plus 6 second-order polynomial modes per CCD, coupled across the focal plane by an eighth-order prior and per-CCD steps in JAX.
2. **Anisotropic Gaussian process residuals (`gp_kernel.py`, `render.py`)**: interpolates per-star `(e1, e2, size)` residuals across the focal plane with a wind-stretched exponential kernel and maps them back to pixels via derivative images.
3. **Brightness and colour (`colour_term.py`, `chromatic.py`)**: fits a linear brighter-fatter size slope per exposure (evaluated at zero flux for galaxies) and applies a physical chromatic shift parameterized by `(b_ln, V_DCR)`.
4. **Leave-one-out diagnostics and evaluation (`star_fit.py`, `star_field.py`, `evaluate.py`)**: stores leave-one-star-out perturbations alongside the `.psf` file and evaluates native-pixel PSF stamps and moments at arbitrary galaxy positions.

## Full 40-CCD forward model example

Run [`examples/simulated_psf.py`](examples/simulated_psf.py) to generate a full 40-CCD MegaCam component-separation map showing how the PSF decomposes into optics, anisotropic atmosphere, chip steps, and colour:

![tael 40-CCD component separation](assets/tael_components.png)

```python
import tael

cfg = tael.default_nonaffine_config()
result = tael.fit_rung2_nonaffine_exposure(exposure_data, cfg)
```

## Hyper Suprime-Cam

`tael.data.build_camera_exposure` takes star cutouts in each chip's own frame, and one file holds the model of all 104 chips of a visit:

```python
cfg = tael.hsc_nonaffine_config("g", chromatic_mode="none")
chips = tael.jax_nonaffine_star_fields(exposure, cfg)
tael.write_visit_psf("261150.npz", 261150, "g", chips)
```

## Installation

```bash
pip install .
# With GalSim (adaptive moments) and Gaia HDF5 support:
pip install ".[hsm,gaia]"
```

## Acknowledgments

We couldn't have written `tael` without the scientists and developers whose packages we build on, benchmark against, and take inspiration from — in particular PSFEx, Piff, MCCD, ShapePipe, JAX, NumPy, SciPy, Numba, Astropy, and GalSim.

License: MIT.
