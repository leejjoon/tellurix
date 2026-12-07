#!/usr/bin/env python
"""Fit a list of echelle co-adds one after another, each with the ERA5 profile nearest its time.

The co-adds are prepare_espresso_sequence.py's or prepare_spirou_sequence.py's npz files;
each is fitted by ``fit_fts_batch.py --echelle`` (a subprocess: scripts do not import one
another), with ``--profile`` the ``<profile-prefix>_<YYYYMMDD>_<HH>00_era5.csv`` whose hour
is nearest the co-add's mid-time (scripts/era5_site_profile.py writes them). Arguments
after ``--`` go to the batch driver unchanged.

    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 \\
    UV_CACHE_DIR=.uv-cache uv run python scripts/run_echelle_fits.py \\
        --profile-prefix data/profiles/paranal --resolving-power 190000 --samples-per-resolution 16 \\
        --output-dir data/corrected/echelle/zet_oph_60471 \\
        data/espresso/zet_oph/coadd/espresso_zet_oph_60471_g0[0-3].npz \\
        -- --line-strength-table step3_iter1 --o2-cia
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MJD0 = datetime(1858, 11, 17)


def nearest_profile(prefix: str, mjd: float) -> Path:
    when = MJD0 + timedelta(days=mjd)
    hour = (when + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    path = ROOT / f"{prefix}_{hour:%Y%m%d}_{hour:%H}00_era5.csv"
    if not path.exists():
        raise SystemExit(f"no profile {path.relative_to(ROOT)}; make it with scripts/era5_site_profile.py")
    return path


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("coadds", nargs="+", type=Path)
    parser.add_argument("--profile-prefix", required=True)
    parser.add_argument("--resolving-power", type=float, required=True)
    parser.add_argument("--samples-per-resolution", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for coadd in args.coadds:
        with np.load(coadd) as data:
            mid = 0.5 * (float(data["mjd_start"]) + float(data["mjd_stop"]))
        profile = nearest_profile(args.profile_prefix, mid)
        command = [sys.executable, str(ROOT / "scripts/fit_fts_batch.py"),
                   "--echelle", str(coadd.resolve().relative_to(ROOT)),
                   "--resolving-power", str(args.resolving_power),
                   "--samples-per-resolution", str(args.samples_per_resolution),
                   "--profile", str(profile.relative_to(ROOT)), "--output-dir", str(args.output_dir), *extra]
        print(f"== {coadd.name} with {profile.name}", flush=True)
        subprocess.run(command, cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
