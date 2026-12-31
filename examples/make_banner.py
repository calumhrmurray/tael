"""Generate the ``tael`` README banner from an actual simulated 40-CCD ``tael`` PSF field.

Left side: the full 40-CCD MegaCam focal plane (9 + 11 + 11 + 9 chips, exact
``tael.psfex_reg.ccd_center_fp`` geometry) showing the simulated anisotropic
atmosphere, smooth optical field, and chip steps in soft watercolour-like tones
with ellipticity whiskers.
Right side: serif wordmark and subtitle on warm paper (no rainbow bar).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from tael.psfex_reg import CCD_NX, CCD_NY, ccd_center_fp


def build_40ccd_grid(nx_sub=6, ny_sub=12):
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


def sample_fp_gp(all_x, all_y, rng, ell_par=10500.0, ell_perp=2600.0, angle_deg=32.0, amp=0.028):
    xmin, xmax = all_x.min() - 500.0, all_x.max() + 500.0
    ymin, ymax = all_y.min() - 500.0, all_y.max() + 500.0
    lx = np.linspace(xmin, xmax, 32)
    ly = np.linspace(ymin, ymax, 32)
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


def main():
    rng = np.random.default_rng(14)
    chips = build_40ccd_grid()
    shapes = [gx.shape for _, gx, _, _ in chips]
    all_x = np.concatenate([gx.ravel() for _, gx, _, _ in chips])
    all_y = np.concatenate([gy.ravel() for _, _, gy, _ in chips])

    x_mid, y_mid = 0.5 * (all_x.min() + all_x.max()), 0.5 * (all_y.min() + all_y.max())
    rx = (all_x - x_mid) / 11500.0
    ry = (all_y - y_mid) / 11500.0
    r2 = rx * rx + ry * ry

    # Smooth optical field + wind-stretched anisotropic GP atmosphere + subtle chip steps
    opt_t = -0.018 + 0.036 * r2
    opt_e1 = 0.022 * (rx * rx - ry * ry) + 0.006
    opt_e2 = 0.044 * (rx * ry)

    atm_t = sample_fp_gp(all_x, all_y, rng, ell_par=10500.0, ell_perp=2500.0, angle_deg=32.0, amp=0.032)
    atm_e1 = sample_fp_gp(all_x, all_y, rng, ell_par=10500.0, ell_perp=2500.0, angle_deg=32.0, amp=0.018)
    atm_e2 = sample_fp_gp(all_x, all_y, rng, ell_par=10500.0, ell_perp=2500.0, angle_deg=32.0, amp=0.018)
    chip_step = rng.normal(0.0, 0.008, 40)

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

    tot_t = split40(opt_t + atm_t, add_chip=chip_step)
    tot_e1 = split40(opt_e1 + atm_e1)
    tot_e2 = split40(opt_e2 + atm_e2)

    # Soft watercolour-inspired diverging palette (slate-indigo -> warm cream -> dusty terracotta/rose)
    wc_cmap = LinearSegmentedColormap.from_list(
        "tael_watercolour",
        ["#2f4c6e", "#5b859e", "#a9c5ce", "#f3eee4", "#e3b996", "#c67b63", "#8b4a42"],
    )

    fig = plt.figure(figsize=(13.5, 5.4), dpi=180, facecolor="#f6f4ef")

    # Subtle paper texture across full banner
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    rng_bg = np.random.default_rng(9)
    grain = rng_bg.normal(0.0, 0.008, (180, 450))
    bg_ax.imshow(grain, cmap="gray", vmin=-0.12, vmax=0.12, alpha=0.06, aspect="auto")
    bg_ax.axis("off")

    # Left: full 40-CCD MegaCam focal plane with real simulated atmosphere + optics + whiskers
    ax = fig.add_axes([0.04, 0.07, 0.43, 0.86], zorder=2)
    ax.set_facecolor("none")
    vmax = 0.068
    whisker_scale = 26000.0
    for idx, (ccd, gx, gy, (x0, x1, y0, y1)) in enumerate(chips):
        ax.imshow(
            tot_t[idx],
            origin="lower",
            extent=[x0, x1, y0, y1],
            cmap=wc_cmap,
            vmin=-vmax,
            vmax=vmax,
            interpolation="bicubic",
            alpha=0.92,
        )
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#2d3b54", lw=0.75, alpha=0.82)
        )
        for r_idx in (3, 8):
            wx = float(gx[r_idx, 2:4].mean())
            wy = float(gy[r_idx, 2:4].mean())
            g1 = float(tot_e1[idx][r_idx, 2:4].mean())
            g2 = float(tot_e2[idx][r_idx, 2:4].mean())
            mag = np.hypot(g1, g2)
            ang = 0.5 * np.arctan2(g2, g1)
            dx = 0.5 * whisker_scale * mag * np.cos(ang)
            dy = 0.5 * whisker_scale * mag * np.sin(ang)
            ax.plot([wx - dx, wx + dx], [wy - dy, wy + dy], color="#1f2a38", lw=0.85, alpha=0.78)

    ax.set_aspect("equal")
    ax.set_xlim(-12600, 14600)
    ax.set_ylim(-12800, 11800)
    ax.axis("off")

    # Right side: crisp serif wordmark + italic subtitle (NO rainbow bar)
    fig.text(
        0.525,
        0.56,
        "tael",
        fontsize=60,
        fontfamily="serif",
        color="#2d3b54",
        va="center",
        ha="left",
    )
    fig.text(
        0.528,
        0.39,
        "multi-CCD chromatic pixel-PSF modelling",
        fontsize=16.5,
        fontfamily="serif",
        style="italic",
        color="#3d4045",
        va="center",
        ha="left",
    )

    out_path = Path(__file__).resolve().parents[1] / "assets" / "tael_banner.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor="#f6f4ef")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
