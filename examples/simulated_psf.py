"""Full 40-CCD focal-plane component-separation forward model for ``tael``.

Demonstrates how ``tael`` models the PSF across all 40 MegaCam CCDs as a sum of
physical components:
  Total 40-CCD PSF = Optics (smooth focal-plane field)
                   + Atmosphere (anisotropic wind-stretched GP)
                   + Chip steps (per-CCD focus/height offsets)
                   + Chromatic shift (seeing + optics + DCR via ``colour_term``)

Saves the figure to ``assets/tael_components.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.patches import Rectangle

from tael.colour_term import V_DCR_REF_ARCSEC2, evaluate_chromatic_3_from_header
from tael.psfex_reg import CCD_NX, CCD_NY, ccd_center_fp

ARCMIN_PER_PIX = 0.187 / 60.0


def build_40ccd_grid(nx_sub=4, ny_sub=8):
    """Return per-CCD grids ``(ccd, gx, gy, extent)`` in global focal-plane pixels."""
    chips = []
    for ccd in range(40):
        xc, yc = ccd_center_fp(ccd)
        x0, x1 = xc - 0.5 * CCD_NX, xc + 0.5 * CCD_NX
        y0, y1 = yc - 0.5 * CCD_NY, yc + 0.5 * CCD_NY
        xs = np.linspace(x0 + 0.5 * CCD_NX / nx_sub, x1 - 0.5 * CCD_NX / nx_sub, nx_sub)
        ys = np.linspace(y0 + 0.5 * CCD_NY / ny_sub, y1 - 0.5 * CCD_NY / ny_sub, ny_sub)
        gx, gy = np.meshgrid(xs, ys)
        chips.append((ccd, gx, gy, (x0, x1, y0, y1)))
    return chips


def sample_fp_gp(all_x, all_y, rng, ell_par=9500.0, ell_perp=2800.0, angle_deg=34.0, amp=0.028):
    """Draw a correlated anisotropic exponential GP across the 40-CCD focal plane."""
    # Evaluate on a 28x28 focal-plane lattice and bilinearly interpolate for speed
    xmin, xmax = all_x.min() - 500.0, all_x.max() + 500.0
    ymin, ymax = all_y.min() - 500.0, all_y.max() + 500.0
    lx = np.linspace(xmin, xmax, 28)
    ly = np.linspace(ymin, ymax, 28)
    gx, gy = np.meshgrid(lx, ly)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])
    pr = pts @ rot.T
    dx = (pr[:, None, 0] - pr[None, :, 0]) / ell_par
    dy = (pr[:, None, 1] - pr[None, :, 1]) / ell_perp
    cov = (amp**2) * np.exp(-np.hypot(dx, dy)) + 1e-10 * np.eye(len(pts))
    L = np.linalg.cholesky(cov)
    field = (L @ rng.normal(size=len(pts))).reshape(gx.shape)

    # Bilinear interpolation onto (all_x, all_y)
    fx = (all_x - xmin) / (xmax - xmin) * (len(lx) - 1)
    fy = (all_y - ymin) / (ymax - ymin) * (len(ly) - 1)
    ix = np.clip(np.floor(fx).astype(int), 0, len(lx) - 2)
    iy = np.clip(np.floor(fy).astype(int), 0, len(ly) - 2)
    tx, ty = fx - ix, fy - iy
    return (
        (1 - tx) * (1 - ty) * field[iy, ix]
        + tx * (1 - ty) * field[iy, ix + 1]
        + (1 - tx) * ty * field[iy + 1, ix]
        + tx * ty * field[iy + 1, ix + 1]
    )


def plot_focal_plane(ax, chips, vals_t, vals_e1, vals_e2, *, vmax=0.065, whisker_scale=28000.0, title=""):
    """Render a 40-CCD MegaCam mosaic of ΔT/T with ellipticity whiskers."""
    cmap = plt.get_cmap("RdBu_r")
    im = None
    for idx, (ccd, gx, gy, (x0, x1, y0, y1)) in enumerate(chips):
        im = ax.imshow(
            vals_t[idx],
            origin="lower",
            extent=[x0, x1, y0, y1],
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#2c3440", lw=0.45, alpha=0.75)
        )
        # Draw 2 whiskers per CCD (upper and lower half) for clean readability
        for r_idx in (2, 5):
            wx = float(gx[r_idx, 1:3].mean())
            wy = float(gy[r_idx, 1:3].mean())
            g1 = float(vals_e1[idx][r_idx, 1:3].mean())
            g2 = float(vals_e2[idx][r_idx, 1:3].mean())
            mag = np.hypot(g1, g2)
            ang = 0.5 * np.arctan2(g2, g1)
            dx = 0.5 * whisker_scale * mag * np.cos(ang)
            dy = 0.5 * whisker_scale * mag * np.sin(ang)
            ax.plot([wx - dx, wx + dx], [wy - dy, wy + dy], color="#1d2733", lw=0.7, alpha=0.8)

    ax.set_facecolor("#fbfaf7")
    ax.set_aspect("equal")
    ax.set_xlim(-12600, 14600)
    ax.set_ylim(-12800, 11800)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10.0, fontweight="bold", color="#1d2733", pad=8)
    return im


def main():
    rng = np.random.default_rng(7)
    chips = build_40ccd_grid(nx_sub=4, ny_sub=8)

    # Concatenate all grid points to evaluate fields cleanly
    shapes = [gx.shape for _, gx, _, _ in chips]
    all_x = np.concatenate([gx.ravel() for _, gx, _, _ in chips])
    all_y = np.concatenate([gy.ravel() for _, _, gy, _ in chips])

    # Normalize focal-plane radius r in [0, ~1.2]
    x_mid, y_mid = 0.5 * (all_x.min() + all_x.max()), 0.5 * (all_y.min() + all_y.max())
    rx = (all_x - x_mid) / 11500.0
    ry = (all_y - y_mid) / 11500.0
    r2 = rx * rx + ry * ry

    # 1. Smooth optical field (defocus + radial astigmatism across the 1 deg^2 focal plane)
    opt_t = -0.022 + 0.048 * r2 + 0.008 * rx - 0.006 * ry
    opt_e1 = 0.028 * (rx * rx - ry * ry) + 0.008
    opt_e2 = 0.056 * (rx * ry) - 0.005

    # 2. Wind-stretched anisotropic GP atmosphere across all 40 CCDs
    atm_t = sample_fp_gp(all_x, all_y, rng, ell_par=9500.0, ell_perp=2800.0, angle_deg=34.0, amp=0.024)
    atm_e1 = sample_fp_gp(all_x, all_y, rng, ell_par=9500.0, ell_perp=2800.0, angle_deg=34.0, amp=0.015)
    atm_e2 = sample_fp_gp(all_x, all_y, rng, ell_par=9500.0, ell_perp=2800.0, angle_deg=34.0, amp=0.015)

    # 3. Per-chip height/focus steps (40 CCDs) + physical chromatic shift via tael.colour_term
    zenith_rad = np.deg2rad(30.0)
    parang_rad = np.deg2rad(35.0)
    fwhm_arcsec = 0.72
    t_psf_arcsec2 = 2.0 * (fwhm_arcsec / 2.3548200450309493) ** 2
    hdr = fits.Header(
        dict(
            JPSF_CM="phys_prior",
            JPSF_TZ2=float(np.tan(zenith_rad) ** 2),
            JPSF_DU1=float(-np.cos(2.0 * parang_rad)),
            JPSF_DU2=float(-np.sin(2.0 * parang_rad)),
            JPSF_TPS=float(t_psf_arcsec2),
            JPSF_RBL=0.0,
            JPSF_RVD=V_DCR_REF_ARCSEC2,
        )
    )
    xa = (all_x - x_mid) * ARCMIN_PER_PIX
    ya = (all_y - y_mid) * ARCMIN_PER_PIX
    chrom = evaluate_chromatic_3_from_header(
        hdr,
        np.full(len(all_x), +0.025),
        np.full(len(all_x), V_DCR_REF_ARCSEC2 + 6e-4),
        np.ones(len(all_x), dtype=bool),
        xa,
        ya,
    )
    chip_step_t = rng.normal(0.0, 0.016, 40)
    chip_step_e1 = rng.normal(0.0, 0.008, 40)
    chip_step_e2 = rng.normal(0.0, 0.008, 40)

    # Split flat arrays back into 40 per-CCD 2D arrays
    def split40(arr, add_chip=None):
        out, pos = [], 0
        for ccd, sh in enumerate(shapes):
            n = sh[0] * sh[1]
            blk = arr[pos : pos + n].reshape(sh)
            if add_chip is not None:
                blk = blk + add_chip[ccd]
            out.append(blk)
            pos += n
        return out

    opt_t40, opt_e140, opt_e240 = split40(opt_t), split40(opt_e1), split40(opt_e2)
    atm_t40, atm_e140, atm_e240 = split40(atm_t), split40(atm_e1), split40(atm_e2)
    chp_t40 = split40(chrom[:, 2], add_chip=chip_step_t)
    chp_e140 = split40(chrom[:, 0], add_chip=chip_step_e1)
    chp_e240 = split40(chrom[:, 1], add_chip=chip_step_e2)

    tot_t40 = [a + b + c for a, b, c in zip(opt_t40, atm_t40, chp_t40)]
    tot_e140 = [a + b + c for a, b, c in zip(opt_e140, atm_e140, chp_e140)]
    tot_e240 = [a + b + c for a, b, c in zip(opt_e240, atm_e240, chp_e240)]

    # Plot 1x4 CMB-style component-separation row across all 40 MegaCam CCDs
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5})
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.3), dpi=170, facecolor="#fbfaf7")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.18, wspace=0.14)

    im = plot_focal_plane(axes[0], chips, tot_t40, tot_e140, tot_e240, title="Total 40-CCD PSF")
    plot_focal_plane(axes[1], chips, opt_t40, opt_e140, opt_e240, title="Optics (focal-plane poly)")
    plot_focal_plane(axes[2], chips, atm_t40, atm_e140, atm_e240, title="Atmosphere (aniso. GP)")
    plot_focal_plane(axes[3], chips, chp_t40, chp_e140, chp_e240, title="Chip steps + colour")

    fig.canvas.draw()
    for idx, sym in enumerate(["=", "+", "+"]):
        b0, b1 = axes[idx].get_position(), axes[idx + 1].get_position()
        fig.text(
            0.5 * (b0.x1 + b1.x0),
            0.5 * (b0.y0 + b0.y1),
            sym,
            fontsize=22 if sym == "=" else 18,
            fontweight="bold",
            color="#8b4a2a" if sym == "=" else "#6b675f",
            ha="center",
            va="center",
        )

    cbar_ax = fig.add_axes([0.22, 0.08, 0.56, 0.032])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cb.set_label("Fractional PSF size shift ΔT / T across all 40 CCDs  (whiskers show e1, e2)", fontsize=8.8)
    cb.ax.tick_params(labelsize=8)

    out_path = Path(__file__).resolve().parents[1] / "assets" / "tael_components.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
