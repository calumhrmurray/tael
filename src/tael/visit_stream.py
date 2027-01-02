"""Single-visit streaming workflow for multi-CCD camera PSF fitting (e.g. Subaru HSC).

Fetches one visit's star cutouts into an isolated temporary working directory via a
pluggable fetch hook, fits the multi-CCD pixel PSF model, atomically writes one compact
compressed ``visit_<id>.npz`` file (with full metadata and empty-visit safety), and
deletes the raw cutouts unconditionally on exit.

CLI usage::

    python -m tael.visit_stream --visit 262188 --band g --out visit_262188.npz \\
        --input /path/to/262188_stars.npz [--chromatic-mode phys_prior] [--backend auto]

    python -m tael.visit_stream --visit 262188 --band g --out visit_262188.npz \\
        --fetch-cmd "cp /staged/{visit}_stars.npz {dest}"
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable, Optional

import numpy as np
from astropy.io import fits

from tael.camera import HSC, CameraGeometry, get_camera
from tael.colour_term import (
    exposure_geometry_from_header,
    gaia_star_spectral_moments,
    get_band_chromatic,
    load_exposure_gaia_colours,
)
from tael.data import EmptyExposureError, ExposureData, build_camera_exposure
from tael.visit_file import write_visit_psf


FetchHook = Callable[[int, str, Path], str | os.PathLike]


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return int(total)


def _extract_obs_geom_from_npz(data) -> dict[str, float]:
    """Parse observing geometry (airmass, zenith angle, parallactic angle) from stored visit header."""
    raw_hdr = None
    if "header" in data.files:
        raw_hdr = data["header"].item()
    elif "header_json" in data.files:
        raw_hdr = data["header_json"].item()
    if raw_hdr is None:
        return {}
    if isinstance(raw_hdr, bytes):
        raw_hdr = raw_hdr.decode("utf-8", errors="ignore")
    if isinstance(raw_hdr, dict):
        return exposure_geometry_from_header(raw_hdr)
    text = str(raw_hdr).strip()
    if not text:
        return {}
    if text.startswith("{"):
        try:
            return exposure_geometry_from_header(json.loads(text))
        except (ValueError, TypeError):
            return {}
    try:
        hdr = fits.Header.fromstring(text, sep="\n")
        return exposure_geometry_from_header(hdr)
    except Exception:
        return {}


def load_visit_stars_npz(
    path: str | os.PathLike,
    *,
    visit: Optional[int] = None,
    band: Optional[str] = None,
    camera: CameraGeometry | str = HSC,
    gaia_cat: str | os.PathLike = "",
    chromatic_mode: str = "phys_prior",
    reserve_mask: Optional[np.ndarray] = None,
    prefix: Optional[str] = None,
) -> tuple[ExposureData, dict]:
    """Load one visit's star cutouts ``.npz`` into an :class:`ExposureData`.

    Supports both the standard ``*_stars.npz`` layout (``vignet``, ``good``, ``pos``,
    ``offset``, ``sky_std``, ``gain``, ``snr``, ``mag``, ``ccd``, ``ra``, ``dec``,
    optional ``bp_rp``) and the ``g_``-prefixed cutout archive layout (``g_vig``,
    ``g_msk``, ``g_pos``, ``g_off``, ``g_sky``, ``g_gain``, ``g_snr``, ``g_mag``,
    ``g_ccd``, ``g_ra``, ``g_dec``, optional ``g_bprp``).
    """
    cam = get_camera(camera) if isinstance(camera, str) else camera
    with np.load(path, allow_pickle=False) as raw:
        files = set(raw.files)
        visit_id = int(visit) if visit is not None else int(raw["visit"].item()) if "visit" in files else 0
        band_val = (
            str(band).strip().lower()
            if band is not None
            else str(raw["band"].item()).strip().lower()
            if "band" in files
            else "g"
        )
        obs_geom = _extract_obs_geom_from_npz(raw)

        if prefix is None:
            use_g_prefix = ("vignet" not in files) and ("g_vig" in files)
        else:
            use_g_prefix = bool(prefix)

        if use_g_prefix:
            p = prefix if prefix else "g_"
            ccd = np.asarray(raw[f"{p}ccd"])
            vig = np.asarray(raw[f"{p}vig"])
            msk = np.asarray(raw[f"{p}msk"])
            pos = np.asarray(raw[f"{p}pos"])
            off = np.asarray(raw[f"{p}off"])
            sky_std = np.asarray(raw[f"{p}sky"])
            gain = np.asarray(raw[f"{p}gain"])
            snr = np.asarray(raw[f"{p}snr"])
            mag = np.asarray(raw[f"{p}mag"])
            ra = np.asarray(raw[f"{p}ra"]) if f"{p}ra" in files else None
            dec = np.asarray(raw[f"{p}dec"]) if f"{p}dec" in files else None
            bp_rp = np.asarray(raw[f"{p}bprp"], dtype=np.float64) if f"{p}bprp" in files else None
        else:
            ccd = np.asarray(raw["ccd"])
            vig = np.asarray(raw["vignet"])
            msk = np.asarray(raw["good"])
            pos = np.asarray(raw["pos"])
            off = np.asarray(raw["offset"])
            sky_std = np.asarray(raw["sky_std"])
            gain = np.asarray(raw["gain"])
            snr = np.asarray(raw["snr"])
            mag = np.asarray(raw["mag"])
            ra = np.asarray(raw["ra"]) if "ra" in files else None
            dec = np.asarray(raw["dec"]) if "dec" in files else None
            bp_rp = np.asarray(raw["bp_rp"], dtype=np.float64) if "bp_rp" in files else None

    b_ln = v_dcr = c_valid = None
    star_colour_table = ""
    if chromatic_mode != "none":
        if bp_rp is None and gaia_cat and ra is not None and dec is not None and len(ccd) > 0:
            bp_rp = load_exposure_gaia_colours(gaia_cat, ra, dec)
        if bp_rp is not None and len(ccd) > 0:
            spec = get_band_chromatic(cam.name, band_val)
            b_ln, v_dcr, c_valid = gaia_star_spectral_moments(
                bp_rp, mag_r=mag, camera=spec.camera, band=spec.band
            )
            star_colour_table = spec.star_colour_table

    exp = build_camera_exposure(
        visit_id,
        ccd=ccd,
        vignets_local=vig,
        masks_local=msk,
        pos_ccd=pos,
        offsets_local=off,
        sky_std=sky_std,
        gain=gain,
        snr=snr,
        mag=mag,
        ra=ra,
        dec=dec,
        reserve=reserve_mask,
        b_ln=b_ln,
        v_dcr_45=v_dcr,
        chrom_valid=c_valid,
        obs_geom=obs_geom,
        camera=cam,
    )
    info = {
        "visit": visit_id,
        "band": band_val,
        "camera": cam.name,
        "n_stars": exp.n_stars,
        "n_chrom_valid": int(np.sum(c_valid)) if c_valid is not None else 0,
        "star_colour_table": star_colour_table,
    }
    return exp, info


def local_file_fetcher(
    source_path: str | os.PathLike,
    *,
    stage_copy: bool = True,
) -> FetchHook:
    """Return a fetch hook staging a local ``.npz`` cutout file into ``work_dir``."""
    src = Path(source_path)

    def _fetch(visit: int, band: str, work_dir: Path) -> Path:
        if not src.exists():
            raise FileNotFoundError(f"Visit cutout source not found: {src}")
        if not stage_copy:
            return src
        dst = work_dir / src.name
        shutil.copy2(src, dst)
        return dst

    return _fetch


def shell_command_fetcher(
    cmd_template: str,
    *,
    timeout: Optional[float] = None,
) -> FetchHook:
    """Return a fetch hook running ``cmd_template`` formatted with ``{visit}``, ``{band}``, ``{dest}``, ``{work_dir}``."""

    def _fetch(visit: int, band: str, work_dir: Path) -> Path:
        dest = work_dir / f"visit_{visit}_{band}_stars.npz"
        cmd = cmd_template.format(
            visit=visit,
            band=band,
            dest=os.fspath(dest),
            work_dir=os.fspath(work_dir),
        )
        subprocess.run(cmd, shell=True, check=True, timeout=timeout)
        if not dest.exists():
            candidates = sorted(work_dir.glob("*.npz"))
            if len(candidates) == 1:
                return candidates[0]
            raise FileNotFoundError(
                f"Fetch command did not create {dest} (found {[p.name for p in candidates]})"
            )
        return dest

    return _fetch


def stream_visit_psf(
    visit: int,
    band: str,
    out_path: str | os.PathLike,
    *,
    fetch_fn: FetchHook,
    cfg=None,
    chromatic_mode: str = "phys_prior",
    gaia_cat: str | os.PathLike = "",
    backend: str = "auto",
    scratch_dir: str | os.PathLike | None = None,
    keep_raw: bool = False,
    overwrite: bool = False,
    about: Optional[dict] = None,
) -> dict:
    """Fetch one visit into a temp dir, fit its PSF, atomically write ``out_path``, and delete raw cutouts."""
    t_wall0 = time.time()
    out_p = Path(out_path)
    band_norm = str(band).strip().lower()
    visit_id = int(visit)

    if out_p.exists() and not overwrite:
        return {
            "status": "exists",
            "visit": visit_id,
            "band": band_norm,
            "out_path": os.fspath(out_p),
            "out_bytes": int(out_p.stat().st_size),
            "peak_scratch_bytes": 0,
            "wall_seconds": round(time.time() - t_wall0, 3),
            "raw_deleted": True,
        }

    from tael.pipeline import (
        hsc_nonaffine_config,
        jax_nonaffine_star_fields,
        resolve_jax_device,
    )
    import jax

    fit_cfg = cfg if cfg is not None else hsc_nonaffine_config(band_norm, chromatic_mode=chromatic_mode)
    resolved_backend, dev = resolve_jax_device(backend)

    scratch_root = Path(scratch_dir) if scratch_dir is not None else Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    scratch_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"tael_visit_{visit_id}_", dir=scratch_root))

    peak_scratch_bytes = 0
    raw_deleted = False
    try:
        t_fetch0 = time.time()
        raw_path = Path(fetch_fn(visit_id, band_norm, work_dir))
        fetch_seconds = time.time() - t_fetch0
        peak_scratch_bytes = max(_dir_size_bytes(work_dir), _dir_size_bytes(raw_path))

        try:
            exp, load_info = load_visit_stars_npz(
                raw_path,
                visit=visit_id,
                band=band_norm,
                camera=fit_cfg.camera,
                gaia_cat=gaia_cat,
                chromatic_mode=fit_cfg.chromatic.mode,
            )
        except EmptyExposureError:
            exp = None
            load_info = {
                "visit": visit_id,
                "band": band_norm,
                "camera": fit_cfg.camera.name,
                "n_stars": 0,
                "n_chrom_valid": 0,
                "star_colour_table": "",
            }

        t_fit0 = time.time()
        if exp is None:
            chips = {}
        else:
            with jax.default_device(dev):
                chips = jax_nonaffine_star_fields(
                    exp, fit_cfg, star_colour_table=load_info["star_colour_table"]
                )
        fit_seconds = time.time() - t_fit0
        status = "ok" if chips else "empty"

        visit_about = {
            "status": status,
            "camera": fit_cfg.camera.name,
            "chromatic_mode": fit_cfg.chromatic.mode,
            "n_stars": load_info["n_stars"],
            "n_chips": len(chips),
            "n_chrom_valid": load_info["n_chrom_valid"],
            "star_colour_table": load_info["star_colour_table"] or "none",
            "backend": resolved_backend,
            "fetch_seconds": round(fetch_seconds, 3),
            "fit_seconds": round(fit_seconds, 3),
            "peak_scratch_bytes": int(peak_scratch_bytes),
        }
        if about:
            visit_about.update(about)

        write_visit_psf(out_p, visit_id, band_norm, chips, **visit_about)
    finally:
        if not keep_raw:
            shutil.rmtree(work_dir, ignore_errors=True)
            raw_deleted = not work_dir.exists()

    return {
        "status": status,
        "visit": visit_id,
        "band": band_norm,
        "camera": fit_cfg.camera.name,
        "chromatic_mode": fit_cfg.chromatic.mode,
        "backend": resolved_backend,
        "out_path": os.fspath(out_p),
        "out_bytes": int(out_p.stat().st_size) if out_p.exists() else 0,
        "peak_scratch_bytes": int(peak_scratch_bytes),
        "n_stars": int(load_info["n_stars"]),
        "n_chips": int(len(chips)),
        "n_chrom_valid": int(load_info["n_chrom_valid"]),
        "fetch_seconds": round(fetch_seconds, 3),
        "fit_seconds": round(fit_seconds, 3),
        "wall_seconds": round(time.time() - t_wall0, 3),
        "raw_deleted": bool(raw_deleted),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream a single Subaru HSC visit: fetch -> fit -> atomic visit_<id>.npz -> delete cutouts."
    )
    parser.add_argument("--visit", type=int, required=True, help="Numeric visit id")
    parser.add_argument("--band", required=True, help="Photometric band (e.g. 'g' or 'z')")
    parser.add_argument("--out", type=Path, required=True, help="Output visit PSF .npz path")
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--input", type=Path, help="Local staged visit cutout .npz file")
    src_grp.add_argument(
        "--fetch-cmd",
        type=str,
        help="Shell command fetching the visit cutouts into {dest} (supports {visit}, {band}, {dest}, {work_dir})",
    )
    parser.add_argument(
        "--chromatic-mode",
        choices=("phys_prior", "none"),
        default="phys_prior",
        help="Chromatic PSF mode (default: phys_prior)",
    )
    parser.add_argument("--gaia-cat", default="", help="Optional Gaia HDF5/NPZ colour catalogue")
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--scratch", type=Path, default=None, help="Temporary directory for staged cutouts")
    parser.add_argument("--keep-raw", action="store_true", help="Keep staged temp cutouts after fitting")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output .npz")
    args = parser.parse_args(argv)

    fetch_fn = (
        local_file_fetcher(args.input, stage_copy=True)
        if args.input is not None
        else shell_command_fetcher(args.fetch_cmd)
    )
    summary = stream_visit_psf(
        args.visit,
        args.band,
        args.out,
        fetch_fn=fetch_fn,
        chromatic_mode=args.chromatic_mode,
        gaia_cat=args.gaia_cat,
        backend=args.backend,
        scratch_dir=args.scratch,
        keep_raw=args.keep_raw,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
