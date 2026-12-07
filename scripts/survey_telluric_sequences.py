#!/usr/bin/env python
"""Long single-night echelle sequences of nearly line-free stars, from the public archives.

For the high-altitude position test (docs/line_intensity_corrections.md, "H2O positions:
a held-out table"; Paper II plan, WP3 option): a feature whose offset is a *position*
error is the same at every site, a *pressure-shift* error scales with pressure. Kitt Peak
(~790 hPa, where the table was measured) against Paranal (742-746 hPa, CRIRES+ headers)
and Maunakea (615-622 hPa, KPF headers) is the lever arm, and an early-type or fast-rotating
star is a telluric source with almost no narrow lines of its own.

``fetch`` writes the raw listings to data/archive_survey/ (gitignored):

* ESO TAP: ESPRESSO and CRIRES+ raw science frames (``dbo.raw``) and ESPRESSO Phase 3
  spectra (``ivoa.ObsCore``);
* KOA TAP: KPF science frames (``koa_kpf``; level 0 only -- reduced products are not in it);
* Gemini archive: MAROON-X frames of the named hot-Jupiter hosts (raw only);
* CADC TAP: reduced SPIRou observations;
* NASA Exoplanet Archive: host Teff and v sin i (SIMBAD was unavailable when this was
  first run, 2026-12-06, and the hosts table covers the targets that matter).

``table`` groups each listing into nights (``--min-hours``, ``--min-frames``), matches the
targets to hosts by position (30 arcsec) or name, and writes docs/telluric_sequence_survey.csv
with Teff, v sin i, frame count, length, air-mass range, site pressure where the header
has it, programme and release date.

    UV_CACHE_DIR=.uv-cache uv run python scripts/survey_telluric_sequences.py fetch
    UV_CACHE_DIR=.uv-cache uv run python scripts/survey_telluric_sequences.py table
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/archive_survey"
OUTPUT = ROOT / "docs/telluric_sequence_survey.csv"
ESO_TAP = "https://archive.eso.org/tap_obs/sync"
KOA_TAP = "https://koa.ipac.caltech.edu/TAP/sync"
CADC_TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
NASA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
GEMINI = "https://archive.gemini.edu/jsonsummary/MAROON-X/science/object={}"
# MAROON-X has no positional search here; these are the early-type hosts with long
# transit sequences elsewhere, by the names the archive files them under.
MAROONX_TARGETS = ("KELT-9", "KELT-20", "MASCARA-2", "WASP-189", "WASP-33", "TOI-1518", "MASCARA-1",
                   "WASP-178", "KELT-26", "HAT-P-70", "TOI-2109", "WASP-12", "MASCARA-4", "KELT-17",
                   "WASP-121", "WASP-76")
HOT_TEFF_K = 6800.0
FAST_VSINI_KMS = 60.0


def tap(url: str, query: str, **extra) -> str:
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                   "QUERY": query, "query": query, "format": "csv", **extra}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=1800) as response:
        text = response.read().decode()
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"{url}: {text[:400]}")
    return text


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for instrument, name in (("ESPRESSO", "raw_ESPRESSO.csv"), ("CRIRES", "raw_CRIRES.csv")):
        # CRIRES before MJD 58300 is the old instrument, decommissioned in 2014.
        (RAW / name).write_text(tap(ESO_TAP, (
            "SELECT object AS target_name, mjd_obs AS t_min, mjd_obs+exposure/86400.0 AS t_max, "
            "exposure AS t_exptime, ra AS s_ra, dec AS s_dec, tel_airm_start AS airmass, "
            "prog_id AS proposal_id, release_date AS obs_release_date, ins_mode, prog_title, "
            f"tel_ambi_pres_start AS pres FROM dbo.raw WHERE instrument='{instrument}' "
            "AND dp_cat='SCIENCE' AND mjd_obs > 58300"), MAXREC="2000000"))
    (RAW / "espresso_phase3.csv").write_text(tap(ESO_TAP, (
        "SELECT dp_id, target_name, t_min, t_max, t_exptime, s_ra, s_dec, snr, em_res_power, "
        "access_estsize, proposal_id, obs_release_date FROM ivoa.ObsCore "
        "WHERE instrument_name='ESPRESSO' AND dataproduct_type='spectrum'"), MAXREC="2000000"))
    (RAW / "kpf.csv").write_text(tap(KOA_TAP, (
        "select object, targname, mjd_obs, elaptime, ra, dec, airmass, progid, propint, koaimtyp, "
        "wxpress, date_obs, filehand from koa_kpf where koaimtyp='object'")))
    (RAW / "spirou.csv").write_text(tap(CADC_TAP, (
        "SELECT o.target_name, p.time_bounds_lower AS t0, p.time_bounds_upper AS t1, "
        "p.time_exposure AS texp, p.dataRelease AS rel, o.proposal_id FROM caom2.Observation AS o "
        "JOIN caom2.Plane AS p ON o.obsID=p.obsID WHERE o.instrument_name='SPIRou' "
        "AND o.type='OBJECT' AND p.calibrationLevel=2")))
    (RAW / "hosts.csv").write_text(tap(NASA_TAP, (
        "select hostname, ra, dec, st_teff, st_vsin, st_spectype, sy_vmag from pscomppars")))
    rows = []
    for target in MAROONX_TARGETS:
        with urllib.request.urlopen(GEMINI.format(target), timeout=600) as response:
            for r in json.load(response):
                rows.append(dict(target_name=r["object"], ut=r["ut_datetime"], texp=r["exposure_time"],
                                 airmass=r["airmass"], rel=r["release"], proposal_id=r["program_id"],
                                 processing=r["processing"], ra=r["ra"], dec=r["dec"]))
    pd.DataFrame(rows).to_csv(RAW / "maroonx.csv", index=False)
    print(f"wrote {RAW}")


def nights(frame: pd.DataFrame, instrument: str, site: str, start: str, stop: str, night_offset: float,
           extra: dict) -> pd.DataFrame:
    """One row per target and night: frames, span, air mass, pressure."""
    frame = frame.dropna(subset=[start]).copy()
    frame["target_name"] = frame["target_name"].astype(str).str.strip()
    # Nights split at local noon: MJD + 0.25 is noon in Chile, MJD itself in Hawaii.
    frame["night"] = np.floor(frame[start] + night_offset).astype(int)
    for column in ("obs_release_date", "rel"):
        if column in frame:
            frame[column] = frame[column].astype(str).str[:10]
    aggregate = {"frames": (start, "size"), "t0": (start, "min"), "t1": (stop, "max"), **extra}
    out = frame.groupby(["target_name", "night"]).agg(**aggregate).reset_index()
    out["hours"] = (out.t1 - out.t0) * 24.0
    out.insert(0, "site", site)
    out.insert(0, "instrument", instrument)
    return out


def match_hosts(table: pd.DataFrame, hosts: pd.DataFrame) -> pd.DataFrame:
    norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
    by_name = {norm(h): i for i, h in enumerate(hosts.hostname)}
    found = []
    for row in table.itertuples():
        i = None
        ra, dec = getattr(row, "ra", np.nan), getattr(row, "dec", np.nan)
        if np.isfinite(ra) and np.isfinite(dec):
            sep = np.hypot((hosts.ra - ra) * np.cos(np.radians(dec)), hosts.dec - dec) * 3600.0
            if sep.min() < 30.0:
                i = int(sep.idxmin())
        if i is None:
            i = by_name.get(norm(row.target_name))
        found.append((None, np.nan, np.nan) if i is None else
                     (hosts.hostname[i], hosts.st_teff[i], hosts.st_vsin[i]))
    table[["host", "teff_k", "vsini_kms"]] = pd.DataFrame(found, index=table.index)
    return table


def build_table(min_hours: float, min_frames: int) -> pd.DataFrame:
    hosts = pd.read_csv(RAW / "hosts.csv")
    parts = []
    for name, instrument in (("raw_ESPRESSO.csv", "ESPRESSO"), ("raw_CRIRES.csv", "CRIRES+")):
        d = pd.read_csv(RAW / name, low_memory=False)
        parts.append(nights(d, instrument, "Paranal", "t_min", "t_max", 0.25, dict(
            airmass_min=("airmass", "min"), airmass_max=("airmass", "max"), pressure_hpa=("pres", "median"),
            mode=("ins_mode", "first"), programme=("proposal_id", "first"),
            release=("obs_release_date", "max"), ra=("s_ra", "median"), dec=("s_dec", "median"))))
    d = pd.read_csv(RAW / "kpf.csv", low_memory=False).rename(columns={"object": "target_name"})
    d["t_max"] = d.mjd_obs + d.elaptime / 86400.0
    d["ra"] = pd.to_numeric(d.ra, errors="coerce")
    d["dec"] = pd.to_numeric(d.dec, errors="coerce")
    parts.append(nights(d, "KPF", "Maunakea", "mjd_obs", "t_max", 0.0, dict(
        airmass_min=("airmass", "min"), airmass_max=("airmass", "max"), pressure_hpa=("wxpress", "median"),
        programme=("progid", "first"), ra=("ra", "median"), dec=("dec", "median"))))
    d = pd.read_csv(RAW / "spirou.csv").drop_duplicates(["target_name", "t0"])
    parts.append(nights(d, "SPIRou", "Maunakea", "t0", "t1", 0.0, dict(
        programme=("proposal_id", "first"), release=("rel", "max"))))
    d = pd.read_csv(RAW / "maroonx.csv")
    d["t"] = pd.to_datetime(d.ut).map(lambda t: t.to_julian_date() - 2400000.5)
    d["t_end"] = d.t + d.texp / 86400.0
    parts.append(nights(d, "MAROON-X", "Maunakea", "t", "t_end", 0.0, dict(
        airmass_min=("airmass", "min"), airmass_max=("airmass", "max"), programme=("proposal_id", "first"),
        release=("rel", "max"), ra=("ra", "median"), dec=("dec", "median"))))
    table = pd.concat(parts, ignore_index=True)
    table = table[(table.hours >= min_hours) & (table.frames >= min_frames)].copy()
    table = match_hosts(table, hosts)
    table["line_free"] = (table.teff_k >= HOT_TEFF_K) | (table.vsini_kms >= FAST_VSINI_KMS)
    columns = ["instrument", "site", "target_name", "host", "teff_k", "vsini_kms", "line_free", "night",
               "frames", "hours", "airmass_min", "airmass_max", "pressure_hpa", "mode", "programme", "release"]
    return table[columns].sort_values(["line_free", "instrument", "hours"], ascending=[False, True, False])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "table"))
    parser.add_argument("--min-hours", type=float, default=3.0)
    parser.add_argument("--min-frames", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.step == "fetch":
        fetch()
        return
    table = build_table(args.min_hours, args.min_frames)
    table.to_csv(args.output, index=False, float_format="%.4g")
    print(f"{args.output}: {len(table)} sequences, {int(table.line_free.sum())} on line-free stars")
    print(table[table.line_free].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
