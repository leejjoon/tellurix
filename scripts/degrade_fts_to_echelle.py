#!/usr/bin/env python
"""A raw Kitt Peak FTS spectrum degraded to an echelle's resolution and sampling, as an echelle co-add.

The control of the high-altitude position test (scripts/measure_echelle_offsets.py). The
offsets' slope on the table depends on more than the site: two Kitt Peak FTS sets, measured
the same way, give 0.96 and 0.74. A lower resolution blends a feature with its neighbours
and can pull the slope too. So the same Kitt Peak spectrum is degraded to each echelle's
resolving power and pixel spacing and fitted through the same echelle path: the slope
it gives at Kitt Peak's pressure is what a site with no pressure effect would show at
that resolution.

The spectrum is convolved with a Gaussian whose width adds, in quadrature, to the FTS's own
(FWHM ``--fts-fwhm-cm1``) to make R = ``--resolving-power`` at each chunk's centre, then
sampled on a grid uniform in log wavenumber, ``--pixel-kms`` apart. No noise is added.

    UV_CACHE_DIR=.uv-cache uv run python scripts/degrade_fts_to_echelle.py \\
        --spectrum /path/to/ftsspec_830626_2.txt --fts-fwhm-cm1 0.04167 \\
        --resolving-power 59000 --pixel-kms 2.0 --v1 8770 --v2 10500 \\
        --output data/corrected/echelle/control/kittpeak_830626_2_spirou.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
C_KMS = 299792.458
CHUNK_CM1 = 50.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--fts-fwhm-cm1", type=float, required=True)
    parser.add_argument("--resolving-power", type=float, required=True)
    parser.add_argument("--pixel-kms", type=float, required=True)
    parser.add_argument("--v1", type=float, required=True)
    parser.add_argument("--v2", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tellurix_fts import read_solar_spectrum

    spectrum = read_solar_spectrum(args.spectrum)
    nu, flux = spectrum.wavenumber_vacuum_cm1, spectrum.flux
    step = float(np.median(np.diff(nu)))
    grid = np.exp(np.arange(np.log(args.v1), np.log(args.v2), args.pixel_kms / C_KMS))
    out = np.full(grid.size, np.nan)
    for lo in np.arange(args.v1, args.v2, CHUNK_CM1):
        centre = lo + 0.5 * CHUNK_CM1
        fwhm = np.sqrt(max((centre / args.resolving_power) ** 2 - args.fts_fwhm_cm1 ** 2, 0.0))
        pad = (nu > lo - 2.0) & (nu < lo + CHUNK_CM1 + 2.0)
        smoothed = gaussian_filter1d(flux[pad], fwhm / 2.3548 / step)
        inside = (grid >= lo) & (grid < lo + CHUNK_CM1)
        out[inside] = np.interp(grid[inside], nu[pad], smoothed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    airmass = float(spectrum.airmass_mean)
    np.savez_compressed(
        args.output, wavenumber_vacuum_cm1=grid, flux=out, uncertainty=np.full(grid.size, np.nan),
        airmass_start=airmass, airmass_stop=airmass, airmass_min=airmass, airmass_max=airmass,
        mjd_start=0.0, mjd_stop=0.0, resolving_power=args.resolving_power,
        frames=json.dumps([{"name": args.spectrum.name, "sha256": spectrum.sha256,
                            "fts_fwhm_cm1": args.fts_fwhm_cm1, "pixel_kms": args.pixel_kms}]))
    print(f"{args.output}: {grid.size} pixels, {args.v1}-{args.v2} cm-1, R {args.resolving_power:.0f}, "
          f"air mass {airmass:.2f}")


if __name__ == "__main__":
    main()
