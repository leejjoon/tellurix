#!/usr/bin/env python
"""Download one night of ESPRESSO Phase 3 spectra and co-add them in groups, in the telluric frame.

For the high-altitude position test (scripts/survey_telluric_sequences.py): the
products are ESO's S1D spectra (``WAVE`` vacuum, ``SPECSYS = BARYCENT``), so each
frame's wavelengths are taken back to the observatory frame with its own BERV
(``ESO QC BERV``) *before* frames are added -- the BERV drifts through a night, and a
co-add made in the barycentric frame would smear the telluric lines at the level the
test measures. A frame's barycentric wavelength is its topocentric one times
(1 + BERV/c); a wrong sign leaves the telluric lines 2 BERV off, which the fit's
velocity (bounded at +-5 km/s) would show as about -2 BERV rather than ~0.

A group is ``--group-size`` consecutive frames, short enough that the air mass is one
number (each group records its range). Pixels with QUAL != 0 in any frame are left out
of that group's co-add. Each group is written as an npz the batch driver reads with
``fit_fts_batch.py --echelle``: ascending vacuum wavenumber, flux, uncertainty, the air
mass at start and end, and the provenance of every frame.

    UV_CACHE_DIR=.uv-cache uv run python scripts/prepare_espresso_sequence.py download \\
        --target "zet Oph" --night 60471 --groups 8 --group-size 20 --directory data/espresso/zet_oph
    UV_CACHE_DIR=.uv-cache uv run python scripts/prepare_espresso_sequence.py coadd \\
        --directory data/espresso/zet_oph --night 60471 --groups 8 --group-size 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ESO_TAP = "https://archive.eso.org/tap_obs/sync"
DATAPORTAL = "https://dataportal.eso.org/dataPortal/file/{}"
C_KMS = 299792.458
# Only the red end carries what the test needs: the 0.72 um H2O band and the O2 A and B
# bands, with the weak 0.65 um H2O band. ESPRESSO stops at 7900 A.
WAVE_RANGE_A = (6400.0, 7900.0)


def frames_of_night(target: str, night: int):
    """Phase 3 products of ``target`` whose start falls in the night labelled ``night``.

    A night is labelled as scripts/survey_telluric_sequences.py labels it in Chile:
    floor(MJD + 0.25), local noon to local noon.
    """
    query = ("SELECT dp_id, t_min, t_exptime, snr, em_res_power FROM ivoa.ObsCore "
             f"WHERE instrument_name='ESPRESSO' AND target_name='{target}' "
             f"AND t_min >= {night - 0.25} AND t_min < {night + 0.75} ORDER BY t_min")
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                   "QUERY": query}).encode()
    with urllib.request.urlopen(urllib.request.Request(ESO_TAP, data=data), timeout=600) as response:
        lines = response.read().decode().strip().splitlines()
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","))) for line in lines[1:]]


def chosen_groups(frames: list, groups: int, group_size: int) -> list[list]:
    """``groups`` runs of ``group_size`` consecutive frames, spread evenly over the night."""
    if len(frames) < group_size:
        raise SystemExit(f"only {len(frames)} frames")
    starts = np.unique(np.linspace(0, len(frames) - group_size, groups).round().astype(int))
    return [frames[s:s + group_size] for s in starts]


def download(args) -> None:
    frames = frames_of_night(args.target, args.night)
    selected = chosen_groups(frames, args.groups, args.group_size)
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / f"night_{args.night}_frames.json").write_text(json.dumps(frames, indent=1) + "\n")
    picked = [selected[k] for k in args.only] if args.only else selected
    wanted = [f["dp_id"] for group in picked for f in group]
    print(f"{args.target} night {args.night}: {len(frames)} frames, downloading {len(wanted)}")
    for i, dp_id in enumerate(wanted, 1):
        path = args.directory / f"{dp_id}.fits"
        if path.exists() and path.stat().st_size > 1_000_000:
            continue
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(DATAPORTAL.format(dp_id), timeout=1800) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 22):
                out.write(chunk)
        partial.rename(path)
        print(f"[{i}/{len(wanted)}] {path.name}", flush=True)


def read_frame(path: Path) -> dict:
    from astropy.io import fits

    with fits.open(path) as hdul:
        header = hdul[0].header
        if header.get("SPECSYS") != "BARYCENT":
            raise ValueError(f"{path.name}: SPECSYS {header.get('SPECSYS')!r}, expected BARYCENT")
        table = hdul[1].data
        wave = np.asarray(table["WAVE"][0], float)
        keep = (wave >= WAVE_RANGE_A[0]) & (wave <= WAVE_RANGE_A[1])
        telescope = header["TELESCOP"].split("-")[-1].replace("U", "")  # ESO-VLT-U1 -> 1
        tel = f"ESO TEL{telescope}"
        berv = float(header["ESO QC BERV"])
        return dict(
            name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            mjd=float(header["MJD-OBS"]), exptime_s=float(header["EXPTIME"]), berv_kms=berv,
            resolving_power=float(header["SPEC_RES"]),
            airmass=(float(header[f"{tel} AIRM START"]), float(header[f"{tel} AIRM END"])),
            pressure_hpa=float(header[f"{tel} AMBI PRES START"]),
            iwv_mm=float(header.get(f"{tel} AMBI IWV START", np.nan)),
            site=(float(header[f"{tel} GEOLAT"]), float(header[f"{tel} GEOLON"]), float(header[f"{tel} GEOELEV"])),
            # Back to the observatory frame: barycentric = topocentric * (1 + BERV/c).
            wave_topo=wave[keep] / (1.0 + berv / C_KMS),
            flux=np.asarray(table["FLUX"][0], float)[keep],
            err=np.asarray(table["ERR"][0], float)[keep],
            good=np.asarray(table["QUAL"][0])[keep] == 0)


def coadd_group(paths: list[Path]) -> dict:
    frames = [read_frame(p) for p in paths]
    grid = frames[0]["wave_topo"]
    # Each frame is on its own topocentric grid now; the shifts between frames of a
    # group are a few m/s, far below the 0.27 km/s sampling, so linear is enough.
    flux = np.array([np.interp(grid, f["wave_topo"], f["flux"], left=np.nan, right=np.nan) for f in frames])
    variance = np.array([np.interp(grid, f["wave_topo"], f["err"] ** 2, left=np.nan, right=np.nan)
                         for f in frames])
    good = np.all([np.interp(grid, f["wave_topo"], f["good"].astype(float), left=0.0, right=0.0) > 0.999
                   for f in frames], axis=0)
    # A pixel one frame alone has wrong (a cosmic ray, a dead column QUAL missed: one
    # such pixel at 12691 cm-1 took a page's rms to 35x the noise) is replaced by the
    # group's median there, scaled to that frame's level. Telluric depth changes by well
    # under 6 sigma within a group.
    level = np.nanmedian(flux, axis=1, keepdims=True)
    scaled = flux / level
    median = np.nanmedian(scaled, axis=0)
    spread = np.sqrt(variance) / level
    outlier = np.abs(scaled - median) > 6.0 * spread
    flux = np.where(outlier, median * level, flux)
    total = flux.sum(axis=0)
    variance = variance.sum(axis=0)
    good &= np.isfinite(total) & (total > 0.0) & np.isfinite(variance) & (outlier.sum(axis=0) <= 2)
    replaced = int(outlier.sum())
    flux = np.where(good, total, np.nan)
    sigma = np.where(good, np.sqrt(variance), np.nan)
    nu = 1.0e8 / grid
    order = np.argsort(nu)
    airmass = [a for f in frames for a in f["airmass"]]
    return dict(
        wavenumber_vacuum_cm1=nu[order], flux=flux[order], uncertainty=sigma[order],
        airmass_start=frames[0]["airmass"][0], airmass_stop=frames[-1]["airmass"][1],
        airmass_min=min(airmass), airmass_max=max(airmass),
        mjd_start=frames[0]["mjd"], mjd_stop=frames[-1]["mjd"] + frames[-1]["exptime_s"] / 86400.0,
        resolving_power=frames[0]["resolving_power"],
        pressure_hpa=float(np.median([f["pressure_hpa"] for f in frames])),
        iwv_mm=float(np.nanmedian([f["iwv_mm"] for f in frames])),
        site_lat_lon_elev_m=np.array(frames[0]["site"]),
        berv_kms=np.array([f["berv_kms"] for f in frames]), replaced_pixels=replaced,
        frames=json.dumps([{k: f[k] for k in ("name", "sha256", "mjd", "exptime_s", "berv_kms", "airmass")}
                           for f in frames]))


def coadd(args) -> None:
    frames = json.loads((args.directory / f"night_{args.night}_frames.json").read_text())
    out = args.directory / "coadd"
    out.mkdir(exist_ok=True)
    for k, group in enumerate(chosen_groups(frames, args.groups, args.group_size)):
        if args.only and k not in args.only:
            continue
        result = coadd_group([args.directory / f"{f['dp_id']}.fits" for f in group])
        path = out / f"espresso_{args.directory.name}_{args.night}_g{k:02d}.npz"
        np.savez_compressed(path, **result)
        good = np.isfinite(result["flux"])
        print(f"{path.name}: {len(group)} frames, air mass {result['airmass_min']:.3f}-{result['airmass_max']:.3f}, "
              f"BERV {result['berv_kms'].min():+.3f} to {result['berv_kms'].max():+.3f} km/s, "
              f"{good.mean():.1%} pixels kept, {int(result['replaced_pixels'])} frame pixels replaced, {result['pressure_hpa']:.1f} hPa, IWV {result['iwv_mm']:.2f} mm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("download", "coadd"))
    parser.add_argument("--target", default="zet Oph")
    parser.add_argument("--night", type=int, required=True, help="floor(MJD + 0.25) of the night")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=20)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--only", type=int, nargs="*", default=None, help="just these groups, by index")
    args = parser.parse_args()
    args.directory = args.directory if args.directory.is_absolute() else ROOT / args.directory
    download(args) if args.step == "download" else coadd(args)


if __name__ == "__main__":
    main()
