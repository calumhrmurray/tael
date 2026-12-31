"""Minimal standalone example: render a simulated oversampled PSF and evaluate its chromatic shift."""

import numpy as np
from astropy.io import fits

from tael.colour_term import evaluate_chromatic_3_from_header
from tael.evaluate import native_psf_stamps


def main():
    # Build a synthetic oversampled Gaussian PSF (0.7 px sampling, 73x73)
    n_mod = 73
    sampling = 0.7
    yy, xx = np.mgrid[:n_mod, :n_mod]
    c = n_mod // 2
    sig = 2.0 / sampling
    p0 = np.exp(-0.5 * ((xx - c) ** 2 + (yy - c) ** 2) / sig**2)
    p0 /= p0.sum() * sampling**2  # native-pixel flux units

    # Resample 4 sub-pixel-offset PSF stamps onto the native 51x51 pixel grid
    psfs = np.repeat(p0[None, ...], 4, axis=0)
    offsets = np.array([[0.0, 0.0], [0.25, -0.15], [-0.30, 0.20], [0.10, 0.40]])
    stamps = native_psf_stamps(psfs, sampling=sampling, offsets=offsets, lanczos_a=7)
    print(f"Rendered {len(stamps)} native PSF stamps of shape {stamps.shape[1:]}")
    print(f"Stamp sums: {np.round(stamps.sum(axis=(1, 2)), 6)}")

    # Evaluate physical chromatic shift for a red vs blue galaxy
    hdr = fits.Header(
        dict(
            JPSF_CM="phys_prior",
            JPSF_ZE=25.0,
            JPSF_PA=30.0,
            JPSF_RBL=0.0,
            JPSF_RVD=0.0,
            JPSF_S0=0.75,
        )
    )
    b_ln = np.array([0.04, -0.04])
    v_dcr = np.array([-10e-4, 10e-4])
    valid = np.array([True, True])
    xa = np.array([5.0, 5.0])
    ya = np.array([-3.0, -3.0])
    shifts = evaluate_chromatic_3_from_header(hdr, b_ln, v_dcr, valid, xa, ya)
    print(f"Red galaxy chromatic shift:  dg1={shifts[0,0]:+.5f}, dg2={shifts[0,1]:+.5f}, dlnT={shifts[0,2]:+.5f}")
    print(f"Blue galaxy chromatic shift: dg1={shifts[1,0]:+.5f}, dg2={shifts[1,1]:+.5f}, dlnT={shifts[1,2]:+.5f}")


if __name__ == "__main__":
    main()
