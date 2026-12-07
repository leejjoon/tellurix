#!/usr/bin/env python
"""Download one night of SPIRou extracted spectra (CADC) and co-add them per order and group.

The Maunakea half of the high-altitude position test, while KOA serves no reduced KPF
spectra for the KELT-9 nights (scripts/survey_telluric_sequences.py). SPIRou's ``e.fits``
(APERO ``EXT_E2DS_FF``) hold 49 orders of flux, wavelength (nm, vacuum) and blaze. Their
wavelengths are the night's calibration and are *not* barycentric: the BERV is a header
value (``BERV``), applied only in later products. So frames of one night add pixel by
pixel, provided they share one wavelength solution (``WAVEFILE``), which is checked.
The fit's telluric velocity, bounded at +-5 km/s, tests that: it should be ~0, not the
BERV.

Each group of ``--group-size`` consecutive frames is written as one npz per order, in the
format ``fit_fts_batch.py --echelle`` reads, flux divided by the blaze. Orders are kept
separate because neighbouring orders overlap and a merged grid would not be monotonic.

    UV_CACHE_DIR=.uv-cache uv run python scripts/prepare_spirou_sequence.py download \\
        --target "WASP 33" --night 60575 --directory data/spirou/wasp33
    UV_CACHE_DIR=.uv-cache uv run python scripts/prepare_spirou_sequence.py coadd \\
        --target "WASP 33" --night 60575 --directory data/spirou/wasp33 --group-size 3 --orders 0-11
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
CADC_TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
CADC_DATA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/{}"
# SPIRou's nominal resolving power; the fit's free Gaussian width takes up the rest.
RESOLVING_POWER = 70000.0


def frames_of_night(target: str, night: int) -> list[dict]:
    """Extracted frames of ``target`` in the night labelled floor(MJD) (Hawaii: UT noon is local 2 am)."""
    query = ("SELECT o.observationID, p.time_bounds_lower, a.uri, a.contentLength FROM caom2.Observation AS o "
             "JOIN caom2.Plane AS p ON o.obsID=p.obsID JOIN caom2.Artifact AS a ON a.planeID=p.planeID "
             f"WHERE o.instrument_name='SPIRou' AND o.target_name='{target}' AND p.calibrationLevel=2 "
             f"AND p.time_bounds_lower >= {night} AND p.time_bounds_lower < {night + 1} "
             "AND a.uri LIKE '%e.fits' ORDER BY p.time_bounds_lower")
    data = urllib.parse.urlencode({"LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    with urllib.request.urlopen(urllib.request.Request(CADC_TAP, data=data), timeout=900) as response:
        lines = response.read().decode().strip().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, line.split(","))) for line in lines[1:]]
    return [dict(name=r["uri"].split("/")[-1], mjd=float(r["time_bounds_lower"])) for r in rows]


def download(args) -> None:
    frames = frames_of_night(args.target, args.night)
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / f"night_{args.night}_frames.json").write_text(json.dumps(frames, indent=1) + "\n")
    print(f"{args.target} night {args.night}: {len(frames)} frames")
    for i, frame in enumerate(frames, 1):
        path = args.directory / frame["name"]
        if path.exists() and path.stat().st_size > 1_000_000:
            continue
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(CADC_DATA.format(frame["name"]), timeout=1800) as response, \
                partial.open("wb") as out:
            while chunk := response.read(1 << 22):
                out.write(chunk)
        partial.rename(path)
        print(f"[{i}/{len(frames)}] {path.name}", flush=True)


def read_frame(path: Path) -> dict:
    from astropy.io import fits

    with fits.open(path) as hdul:
        header = hdul["FluxAB"].header
        return dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    mjd=float(header["MJD-OBS"]), mjd_end=float(header["MJDEND"]),
                    airmass=float(header["AIRMASS"]), pressure_hpa=float(header["PRESSURE"]),
                    berv_kms=float(header["BERV"]), wavefile=str(header["WAVEFILE"]),
                    flux=np.asarray(hdul["FluxAB"].data, float), wave_nm=np.asarray(hdul["WaveAB"].data, float),
                    blaze=np.asarray(hdul["BlazeAB"].data, float))


def coadd(args) -> None:
    frames = json.loads((args.directory / f"night_{args.night}_frames.json").read_text())
    out = args.directory / "coadd"
    out.mkdir(exist_ok=True)
    groups = [frames[i:i + args.group_size] for i in range(0, len(frames) - args.group_size + 1, args.group_size)]
    low, _, high = args.orders.partition("-")
    orders = range(int(low), int(high or low) + 1)
    stem = args.target.lower().replace(" ", "").replace("-", "")
    for k, group in enumerate(groups):
        read = [read_frame(args.directory / f["name"]) for f in group]
        if len({f["wavefile"] for f in read}) != 1:
            raise SystemExit(f"group {k}: frames carry different wavelength solutions; interpolate first")
        total = np.sum([f["flux"] for f in read], axis=0)
        for order in orders:
            wave = read[0]["wave_nm"][order]
            blaze = read[0]["blaze"][order]
            flux = total[order] / blaze
            good = np.isfinite(flux) & np.isfinite(wave) & (blaze > 0.1 * np.nanmax(blaze))
            nu = 1.0e7 / wave
            sort = np.argsort(nu)
            path = out / f"spirou_{stem}_{args.night}_g{k:02d}_o{order:02d}.npz"
            np.savez_compressed(
                path, wavenumber_vacuum_cm1=nu[sort], flux=np.where(good, flux, np.nan)[sort],
                uncertainty=np.where(good, np.sqrt(np.abs(total[order])) / blaze, np.nan)[sort],
                airmass_start=read[0]["airmass"], airmass_stop=read[-1]["airmass"],
                airmass_min=min(f["airmass"] for f in read), airmass_max=max(f["airmass"] for f in read),
                mjd_start=read[0]["mjd"], mjd_stop=read[-1]["mjd_end"], resolving_power=RESOLVING_POWER,
                pressure_hpa=float(np.median([f["pressure_hpa"] for f in read])),
                berv_kms=np.array([f["berv_kms"] for f in read]), order=order,
                frames=json.dumps([{key: f[key] for key in ("name", "sha256", "mjd", "airmass", "berv_kms")}
                                   for f in read]))
        print(f"group {k}: {len(read)} frames, air mass {read[0]['airmass']:.3f}-{read[-1]['airmass']:.3f}, "
              f"BERV {read[0]['berv_kms']:+.2f} km/s, {np.median([f['pressure_hpa'] for f in read]):.1f} hPa, "
              f"orders {orders.start}-{orders.stop - 1}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("download", "coadd"))
    parser.add_argument("--target", default="WASP 33")
    parser.add_argument("--night", type=int, required=True, help="floor(MJD) of the night")
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--orders", default="0-11", help="order indices, e.g. 0-11 (8700-10460 cm-1)")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    args.directory = args.directory if args.directory.is_absolute() else ROOT / args.directory
    download(args) if args.step == "download" else coadd(args)


if __name__ == "__main__":
    main()
