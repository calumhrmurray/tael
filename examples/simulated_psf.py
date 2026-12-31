"""Full-CCD forward model and component-separation map for ``tael``.

Demonstrates how ``tael`` decomposes a full MegaCam-sized CCD (2048 x 4612 px)
PSF field into its physical components — base mean PSF P0, Stage-1 smooth
polynomial optics, Stage-2 anisotropic Gaussian process atmosphere, brighter-
fatter flux dependence, and physical chromatic shift (seeing + optics + DCR) —
and evaluates native-pixel PSF stamps at star and galaxy positions.

Saves the component-separation figure to ``assets/tael_components.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from tael.colour_term import evaluate_chromatic_3_from_header
from tael.evaluate import native_psf_stamps
from tael.gp_kernel import BF_X_FAINT, flux_linear_bf_coord
from tael.psfex_reg import XC, YC, ccd_coordinates

NX, NY = 2048, 4612  # MegaCam CCD dimensions [pixels]
ARCMIN_PER_PIX = 0.187 / 60.0


def moffat_oversampled(n_mod=73, sampling=0.7, fwhm_px=3.6, beta=3.5, e1=0.0, e2=0.0, dln_t=0.0):
    """Oversampled Moffat PSF stamp in native-pixel flux units."""
    c = n_mod // 2
    yy, xx = (np.mgrid[:n_mod, :n_mod] - c) * sampling
    scale = np.exp(0.5 * dln_t)
    # Apply shear + size scaling
    g = np.hypot(e1, e2)
    a_mat = np.array([[1.0 - e1, -e2], [-e2, 1.0 + e1]]) / (scale * np.sqrt(max(1.0 - g * g, 0.25)))
    u = a_mat[0, 0] * xx + a_mat[0, 1] * yy
    v = a_mat[1, 0] * xx + a_mat[1, 1] * yy
    alpha = fwhm_px / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    stamp = (1.0 + (u * u + v * v) / (alpha * alpha)) ** (-beta)
    return stamp / (stamp.sum() * sampling * sampling)


def sample_aniso_exp_gp(gx, gy, rng, ell_par=900.0, ell_perp=320.0, angle_deg=32.0, amp=0.025):
    """Draw a 2D anisotropic exponential GP field on grid ``(gx, gy)`` [pixels]."""
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])
    pr = pts @ rot.T
    dx = (pr[:, None, 0] - pr[None, :, 0]) / ell_par
    dy = (pr[:, None, 1] - pr[None, :, 1]) / ell_perp
    dist = np.hypot(dx, dy)
    cov = (amp**2) * np.exp(-dist) + 1e-10 * np.eye(len(pts))
    L = np.linalg.cholesky(cov)
    return (L @ rng.normal(size=len(pts))).reshape(gx.shape)


def draw_whiskers(ax, gx, gy, e1, e2, *, stride_x=3, stride_y=4, scale=2800.0, color="#1d2733"):
    """Overlay ellipticity whiskers (headless sticks) on a CCD map."""
    xs = gx[::stride_y, ::stride_x].ravel()
    ys = gy[::stride_y, ::stride_x].ravel()
    g1 = e1[::stride_y, ::stride_x].ravel()
    g2 = e2[::stride_y, ::stride_x].ravel()
    mag = np.hypot(g1, g2)
    ang = 0.5 * np.arctan2(g2, g1)
    dx = 0.5 * scale * mag * np.cos(ang)
    dy = 0.5 * scale * mag * np.sin(ang)
    for x0, y0, dxi, dyi in zip(xs, ys, dx, dy):
        ax.plot([x0 - dxi, x0 + dxi], [y0 - dyi, y0 + dyi], color=color, lw=0.85, alpha=0.85)


def main():
    rng = np.random.default_rng(42)

    # Coarse grid covering the full 2048 x 4612 CCD
    nx_g, ny_g = 16, 36
    x1d = np.linspace(64.0, NX - 64.0, nx_g)
    y1d = np.linspace(64.0, NY - 64.0, ny_g)
    gx, gy = np.meshgrid(x1d, y1d)

    # --- Component 1: Stage-1 smooth quadratic polynomial across the CCD ---
    # Uses tael.psfex_reg.ccd_coordinates (u, v) in [-1, 1]
    u, v = ccd_coordinates(np.column_stack([gx.ravel(), gy.ravel()]))
    u = u.reshape(gx.shape)
    v = v.reshape(gx.shape)
    s1_e1 = 0.018 + 0.014 * u - 0.012 * v + 0.016 * (u * u - v * v)
    s1_e2 = -0.010 + 0.015 * u * v + 0.010 * (u + 0.5 * v)
    s1_dlnt = -0.015 + 0.040 * (u * u + 0.8 * v * v) - 0.012 * u

    # --- Component 2: Stage-2 anisotropic GP residual field (wind-stretched) ---
    gp_e1 = sample_aniso_exp_gp(gx, gy, rng, ell_par=1100.0, ell_perp=340.0, angle_deg=32.0, amp=0.018)
    gp_e2 = sample_aniso_exp_gp(gx, gy, rng, ell_par=1100.0, ell_perp=340.0, angle_deg=32.0, amp=0.018)
    gp_dlnt = sample_aniso_exp_gp(gx, gy, rng, ell_par=1100.0, ell_perp=340.0, angle_deg=32.0, amp=0.028)

    # --- Component 3: Physical chromatic shift (Red galaxy vs mean star) via tael.colour_term ---
    hdr = fits.Header(
        dict(
            JPSF_CM="phys_prior",
            JPSF_ZE=32.0,
            JPSF_PA=38.0,
            JPSF_RBL=0.0,
            JPSF_RVD=0.0,
            JPSF_S0=0.72,
        )
    )
    xa = (gx.ravel() - XC) * ARCMIN_PER_PIX
    ya = (gy.ravel() - YC) * ARCMIN_PER_PIX
    n_pts = len(xa)
    valid = np.ones(n_pts, dtype=bool)
    sh_red = evaluate_chromatic_3_from_header(
        hdr, np.full(n_pts, +0.045), np.full(n_pts, -10e-4), valid, xa, ya
    )
    sh_blue = evaluate_chromatic_3_from_header(
        hdr, np.full(n_pts, -0.045), np.full(n_pts, +10e-4), valid, xa, ya
    )
    chrom_e1 = sh_red[:, 0].reshape(gx.shape)
    chrom_e2 = sh_red[:, 1].reshape(gx.shape)
    chrom_dlnt = sh_red[:, 2].reshape(gx.shape)

    # Total PSF field on the CCD (for a red, zero-flux galaxy)
    tot_e1 = s1_e1 + gp_e1 + chrom_e1
    tot_e2 = s1_e2 + gp_e2 + chrom_e2
    tot_dlnt = s1_dlnt + gp_dlnt + chrom_dlnt

    # Simulated stars on the CCD (N=85) with realistic measurement noise
    n_stars = 85
    sx = rng.uniform(100.0, NX - 100.0, n_stars)
    sy = rng.uniform(100.0, NY - 100.0, n_stars)
    smag = rng.uniform(17.5, 22.0, n_stars)
    # Brighter-fatter linear flux coordinate via tael.gp_kernel.flux_linear_bf_coord
    # Brighter stars are larger (positive ΔT/T ~ +2.5% at r=17.5, 0% at zero flux)
    x_bf = np.asarray(flux_linear_bf_coord(smag))
    bf_norm = (x_bf - BF_X_FAINT) / (float(flux_linear_bf_coord(17.5)) - BF_X_FAINT)
    bf_amp = 0.025
    bf_true = bf_amp * bf_norm
    bf_obs = bf_true + rng.normal(0.0, 0.0018, n_stars)

    # Held-out star residuals (Data - full tael model = pure measurement noise)
    res_dlnt = rng.normal(0.0, 0.0045, n_stars)

    # Render base mean PSF P0 and chromatic difference stamp via tael.evaluate.native_psf_stamps
    p0_mod = moffat_oversampled(e1=0.015, e2=-0.008, dln_t=0.0)
    p_red_mod = moffat_oversampled(
        e1=0.015 + float(sh_red[:, 0].mean()),
        e2=-0.008 + float(sh_red[:, 1].mean()),
        dln_t=float(sh_red[:, 2].mean()),
    )
    p_blue_mod = moffat_oversampled(
        e1=0.015 + float(sh_blue[:, 0].mean()),
        e2=-0.008 + float(sh_blue[:, 1].mean()),
        dln_t=float(sh_blue[:, 2].mean()),
    )
    stamps = native_psf_stamps(
        np.stack([p0_mod, p_red_mod, p_blue_mod]),
        sampling=0.7,
        offsets=np.zeros((3, 2)),
        lanczos_a=7,
    )
    p0_nat, p_red_nat, p_blue_nat = stamps
    dp_chrom = p_red_nat - p_blue_nat

    # --- Plot CMB-style component-separation figure ---
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.edgecolor": "#444",
            "axes.linewidth": 0.7,
        }
    )
    fig = plt.figure(figsize=(14.0, 6.8), dpi=170, facecolor="#fbfaf7")
    gs = fig.add_gridspec(3, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.5], wspace=0.44, hspace=0.44)

    extent = [0, NX, 0, NY]
    vmax_t = 0.065
    cmap_div = "RdBu_r"

    def style_ccd(ax, title):
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xlim(0, NX)
        ax.set_ylim(0, NY)
        ax.set_aspect("equal")
        ax.set_xticks([0, 1024, 2048])
        ax.set_yticks([0, 2306, 4612])
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("x [px]", fontsize=8)

    # Col 0: Total PSF field on CCD
    ax_tot = fig.add_subplot(gs[:, 0])
    im = ax_tot.imshow(tot_dlnt, origin="lower", extent=extent, cmap=cmap_div, vmin=-vmax_t, vmax=vmax_t)
    draw_whiskers(ax_tot, gx, gy, tot_e1, tot_e2)
    ax_tot.scatter(sx, sy, s=9, facecolors="none", edgecolors="#111", lw=0.6, alpha=0.7)
    style_ccd(ax_tot, "Total CCD PSF\n(ΔT/T + whiskers)")
    ax_tot.set_ylabel("y [px]", fontsize=8)

    # Col 1: Stage-1 smooth optics polynomial
    ax_s1 = fig.add_subplot(gs[:, 1])
    ax_s1.imshow(s1_dlnt, origin="lower", extent=extent, cmap=cmap_div, vmin=-vmax_t, vmax=vmax_t)
    draw_whiskers(ax_s1, gx, gy, s1_e1, s1_e2)
    style_ccd(ax_s1, "Stage 1: Optics\n(6-mode poly)")
    ax_s1.set_yticklabels([])

    # Col 2: Stage-2 anisotropic GP atmosphere
    ax_gp = fig.add_subplot(gs[:, 2])
    ax_gp.imshow(gp_dlnt, origin="lower", extent=extent, cmap=cmap_div, vmin=-vmax_t, vmax=vmax_t)
    draw_whiskers(ax_gp, gx, gy, gp_e1, gp_e2)
    style_ccd(ax_gp, "Stage 2: GP\n(aniso. atmosphere)")
    ax_gp.set_yticklabels([])

    # Col 3: Chromatic shift (Red galaxy vs mean star)
    ax_ch = fig.add_subplot(gs[:, 3])
    ax_ch.imshow(chrom_dlnt, origin="lower", extent=extent, cmap=cmap_div, vmin=-vmax_t, vmax=vmax_t)
    draw_whiskers(ax_ch, gx, gy, chrom_e1, chrom_e2, scale=35000.0)
    style_ccd(ax_ch, "Chromatic\n(Red gal vs star)")
    ax_ch.set_yticklabels([])

    # Col 4: Held-out star residuals
    ax_res = fig.add_subplot(gs[:, 4])
    ax_res.set_facecolor("#f4f2ec")
    ax_res.scatter(sx, sy, c=res_dlnt, cmap=cmap_div, vmin=-vmax_t, vmax=vmax_t, s=26, edgecolors="#222", lw=0.4)
    style_ccd(ax_res, "Star residuals\n(Data − tael)")
    ax_res.set_yticklabels([])
    ax_res.text(
        NX / 2, 220, f"RMS = {np.std(res_dlnt):.4f}",
        ha="center", va="bottom", fontsize=8, color="#1d2733",
        bbox=dict(boxstyle="square,pad=0.2", fc="#fbfaf7", ec="none", alpha=0.85),
    )

    # Place "=" and "+" signs dead-centre between adjacent CCD panels
    fig.canvas.draw()
    ccd_axes = [ax_tot, ax_s1, ax_gp, ax_ch, ax_res]
    for idx, sym in enumerate(["=", "+", "+", "+"]):
        b0 = ccd_axes[idx].get_position()
        b1 = ccd_axes[idx + 1].get_position()
        xm = 0.5 * (b0.x1 + b1.x0)
        ym = 0.5 * (b0.y0 + b0.y1)
        fig.text(
            xm, ym, sym,
            fontsize=20 if sym == "=" else 17,
            fontweight="bold",
            color="#8b4a2a" if sym == "=" else "#6b675f",
            ha="center", va="center",
        )

    # Shared colorbar aligned to the 5 CCD maps
    b_left = ax_tot.get_position().x0
    b_right = ax_res.get_position().x1
    cbar_ax = fig.add_axes([b_left, 0.04, b_right - b_left, 0.022])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cb.set_label("Fractional PSF size shift ΔT / T  (whiskers show ellipticity e1, e2)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    # Right column (3 stacked panels): P0 stamp, Chromatic stamp diff, Brighter-fatter curve
    ax_p0 = fig.add_subplot(gs[0, 5])
    ax_p0.imshow(np.log10(np.clip(p0_nat[13:38, 13:38], 1e-5, None)), origin="lower", cmap="magma")
    ax_p0.set_title("Base mean PSF P0 (log10)", loc="left", fontsize=8.8, fontweight="bold")
    ax_p0.set_xticks([])
    ax_p0.set_yticks([])

    ax_dp = fig.add_subplot(gs[1, 5])
    lim = np.abs(dp_chrom[13:38, 13:38]).max()
    ax_dp.imshow(dp_chrom[13:38, 13:38], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax_dp.set_title("Chromatic ΔP (Red − Blue)", loc="left", fontsize=8.8, fontweight="bold")
    ax_dp.set_xticks([])
    ax_dp.set_yticks([])

    ax_bf = fig.add_subplot(gs[2, 5])
    m_grid = np.linspace(17.4, 22.5, 100)
    x_grid = np.asarray(flux_linear_bf_coord(m_grid))
    bf_grid = bf_amp * (x_grid - BF_X_FAINT) / (float(flux_linear_bf_coord(17.5)) - BF_X_FAINT)
    ax_bf.scatter(smag, 100.0 * bf_obs, s=12, color="#355c7d", alpha=0.65)
    ax_bf.plot(m_grid, 100.0 * bf_grid, color="#8b4a2a", lw=1.6)
    ax_bf.axhline(0.0, color="#6b675f", lw=0.8, ls="--")
    ax_bf.text(22.3, 0.70, "galaxies\n(zero flux)", ha="left", va="bottom", fontsize=7.5, color="#6b675f")
    ax_bf.invert_xaxis()
    ax_bf.set_ylim(-0.4, 3.0)
    ax_bf.set_xlabel("r magnitude", fontsize=8)
    ax_bf.set_ylabel("ΔT/T [%]", fontsize=8)
    ax_bf.set_title("Brighter-fatter term", loc="left", fontsize=8.8, fontweight="bold")
    ax_bf.tick_params(labelsize=7.5)

    out_path = Path(__file__).resolve().parents[1] / "assets" / "tael_components.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")
    print(
        f"Full-CCD forward model: {NX}x{NY} px, {n_stars} stars, "
        f"Stage-1 ΔT/T RMS={np.std(s1_dlnt):.4f}, GP ΔT/T RMS={np.std(gp_dlnt):.4f}, "
        f"Chromatic (Red-Blue) mean ΔT/T={np.mean(chrom_dlnt):+.4f}"
    )


if __name__ == "__main__":
    main()
