#!/usr/bin/env python
"""Fit every window of an NSO FTS solar spectrum, species computed per window.

The scaling-up of `fit_fts_window.py`: both run `tellurix_fts.window.fit_window`
rather than each carrying an implementation. The Arcturus batch driver carries its own copy of the page fit;
that was affordable there because the species list was a six-molecule constant,
and it is not affordable here, because the species list is a per-window result
and a second implementation would be free to compute it differently.

Two costs, and they are paid on different schedules.

**The scan** ranks every absorber AER ships against the window and the
atmosphere, at about six minutes a window. It depends on no spectrum, so one
scan serves file 4 and file 5 and every later refit; `tellurix.cached_scan`
keeps them under `--scan-cache` and re-runs only what is missing. Across ~225
windows that is a one-time ~22 hours, or half that split over two GPUs.

**The fit** is per window *and* per file, and costs about a minute. It is the
cheap half, which is the opposite of the arrangement the plan assumed.

*Failures are recorded, not fatal.* One window that will not converge must not
stop the run, and a resumed run must not repeat completed work. The record is
assembled at the end from the per-window `.npz` files rather than from memory,
so an interrupted run that is resumed still writes a **complete** record --
unlike the Arcturus driver, whose summary drops the per-row record block and so
writes a record covering only the windows of its final pass.

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py \\
        --spectrum .../ftsspec_901218_5.txt --v1 4300 --v2 4420

**photatl** is the same instrument configuration, so it runs through the same
window fit: pass the directory of ``wnNNNN`` pages as ``--spectrum`` and each
page becomes one window, its own 29 cm-1 with the 4 cm-1 its neighbours share.
The overlaps are kept, as in the full-coverage Arcturus record, and are a
consistency check rather than duplicates to average. The atlas records no air
mass, so ``--airmass`` or ``--zenith-angle-deg`` is required. **niratl** pages
(``phNNNNN``) run the same way.

**Wallace 2011** (Kitt Peak flux atlas #2) is disc-integrated flux, read by
``tellurix_fts.flux_atlas``: ``--wallace2011-region 1`` or ``2`` fits that region's
observed column at the air mass and sinc carried there, tiled like a raw file, with
the solar lines broadened by ``--vsini-kms`` (1.9 for the Sun as a star).

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py \\
        --wallace2011-region 1 --vsini-kms 1.9 --profile data/profiles/kitt_peak_19891013_era5.csv

Region 3's water lines are too weak to set the atmosphere window by window, so it was
fitted with the values its 571 nm band measured held fixed:

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py \\
        --wallace2011-region 3 --vsini-kms 1.9 --profile data/profiles/kitt_peak_19891001_era5.csv \\
        --scan-profile data/profiles/kitt_peak_19830626_file3.csv --scan-fwhm-cm1 0.04167 --o2-cia \\
        --pin H2O=0.035 --pin velocity_kms=-0.36 --pin lsf_sigma_kms=0.43 --v1 17410

**IAG** (Reiners et al. 2016, VIS setting) is flux too, but a co-add of nine days with
no air mass: ``--iag`` fits it at the effective air mass ``IAG_EFFECTIVE_AIRMASS``,
from 9400 cm-1 (the 1983 pair's tiling, whose scans it reuses) to MT_CKD's 20000, with
the grid at 2.2 samples per 0.0145 cm-1, as fine as Payne Zero's sampling allows at 20000.

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py --iag --vsini-kms 1.9 \\
        --profile data/profiles/goettingen_20140417_era5.csv \\
        --scan-profile data/profiles/kitt_peak_19830626_file3.csv --scan-fwhm-cm1 0.04167 --o2-cia \\
        --telluric-from-clean-pixels --line-strength-table data/line_strength/step3_iter1.npz

``--iag nir`` is the NIR setting (``spnir``, 1000-2300 nm), a co-add of six other days
at a 0.00295 cm-1 sinc. It fits from 4366 cm-1 on file 5's tiling, whose species scans
it reuses, to the atlas's 10000, on solar bands of its own (``data/stellar/iag_nir``):

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py --iag nir --vsini-kms 1.9 \\
        --coadd data/profiles/iag2014/coadd_nir.json --scan-column-ratio \\
        --profile data/profiles/iag2014/goettingen_20140606T1100.csv \\
        --scan-profile data/profiles/kitt_peak_19901218_era5_afgl.csv --scan-fwhm-cm1 0.01753 \\
        --o2-cia --line-coupling --telluric-from-clean-pixels \\
        --line-strength-table data/line_strength/step3_iter1.npz

``--fluxatl SCAN`` fits one scan's stretch of the Kurucz et al. 1984 flux atlas (109, 111,
113, 115; `tellurix_fts.flux_atlas.FLUXATL_SCANS`), a co-add over that scan's two hours
(`make_fluxatl_coadd.py`), on the visible runs' tiling to 19990 cm-1. Scan 109's water is
pinned at its 571 nm band's values (docs/solar_fit_plan.md section 4u):

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py --fluxatl 113 --vsini-kms 1.9 \\
        --coadd data/profiles/fluxatl1981/coadd_scan113.json --scan-column-ratio \\
        --profile data/profiles/fluxatl1981/kitt_peak_19810325T2100.csv \\
        --scan-profile data/profiles/kitt_peak_19830626_file3.csv --scan-fwhm-cm1 0.04167 \\
        --o2-cia --line-coupling --telluric-from-clean-pixels \\
        --line-strength-table data/line_strength/step3_iter1.npz --output-dir data/corrected/solar/fluxatl

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py \\
        --spectrum .../nso/photatl --airmass 2.0

``--arcturus`` fits the Hinkle, Wallace & Livingston 1995 Arcturus IR atlas through the same
window fit: a window per page, both epochs, the observed column masked where the authors'
telluric column is (`arcturus_as_fts_spectrum`). The atlas is a compilation at constant
resolving power, so each window's sinc is ``--sinc-resolving-power`` (115,700, the atlas-wide
law of the measured MOPD) at its own centre, and it is fitted at zenith 0 with the air mass in
the column scales. The source is one Payne Zero spectrum for every page, broadened by
Arcturus's vsini and macroturbulence, and each epoch's stellar velocity starts at its
readme.dat value. ``--epoch-profile`` gives each epoch its own atmosphere. The
promoted run (docs/arcturus_fit.md, "The solar-era refit"), into data/corrected/atlas
by default, with ab2119_'s 26-sigma continuum let through:

    UV_CACHE_DIR=.uv-cache uv run python scripts/fit_fts_batch.py --arcturus \\
        --epoch-profile summer=data/profiles/kitt_peak_1994_spring_afgl.csv \\
        --epoch-profile winter=data/profiles/kitt_peak_1994_winter_afgl.csv \\
        --profile data/profiles/kitt_peak_1994_spring_afgl.csv \\
        --scan-profile data/profiles/kitt_peak_1994_spring_afgl.csv \\
        --o2-cia --line-coupling --telluric-from-clean-pixels \\
        --line-strength-table data/line_strength/step3_iter1.npz --minimum-snr 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np

from tellurix import (  # noqa: E402
    AER_MOLECULE_IDS, ScanIdentity, cached_scan, file_sha256, line_strength_provenance,
    load_atmosphere_csv, species_above,
)
from tellurix.line_position import line_position_provenance  # noqa: E402
from tellurix_fts import arcturus_as_fts_spectrum, read_arcturus_page, read_solar_spectrum  # noqa: E402
from tellurix_fts.flux_atlas import (  # noqa: E402
    FLUXATL_SCANS, IAG_NIR, IAG_VIS, WALLACE2011_REGIONS, read_flux_atlas,
)
from tellurix_fts.nso import FTSSpectrum, MEASURED_FWHM_CM1, is_atlas_page, window_continuum_snr  # noqa: E402

from tellurix.download import DataPaths  # noqa: E402
from tellurix_fts.window import WindowSettings, fit_window  # noqa: E402

WALLACE2011 = Path("/home/jjlee/work/differentiable_stellar_spectroscopy/data/atlases/nso/wallace2011_flux")
IAG = Path("data/databases/iag")
FLUXATL = Path("/home/jjlee/work/differentiable_stellar_spectroscopy/data/atlases/nso/fluxatl")
ARCTURUS = Path("/home/jjlee/work/differentiable_stellar_spectroscopy/data/atlases/arcturus/ir")
# What the Arcturus atlas fits take that the Sun does not: the source, its broadening
# (docs/arcturus_fit.md), and the resolving power of the measured sincs' atlas-wide law.
ARCTURUS_FIT = {
    "stellar": "data/stellar/arcturus_payne_zero_full.npz",
    "vsini_kms": 2.0,
    "macroturbulence_kms": 2.15,
    "sinc_resolving_power": 115_700.0,
}
LINE_ROOT = Path("data/lblrtm/AER_Line_File/aer_v_3.9/line_files_By_Molecule")

# Everything about the fit that is the same for every window. Named here and
# read from here, so the summary records what ran rather than a second
# description of it that can drift.
PHYSICS = {
    "accuracy_mode": "mt_ckd",
    "opacity_method": "direct_sparse",
    "pressure_shift": True,
    "mixed_precision": True,
    "vectorize_layers": True,
    "pixel_integration": "point",
    "instrument": "boxcar FTS sinc",
    "fwhm_cm1": MEASURED_FWHM_CM1,
    # Recorded because anything rebuilding this model needs it, and a default
    # supplied downstream would be a guess about what was fitted.
    "max_lsf_sigma_kms": 4.0,
    "vsini_kms": 0.0,
    "macroturbulence_kms": 1.5,
    "stages": "continuum,velocity,columns,stellar",
    "species": "computed per window by the scan",
}


def read_echelle_coadd(path: Path) -> FTSSpectrum:
    """An echelle co-add (scripts/prepare_espresso_sequence.py) in the shape the FTS fit reads.

    Experimental, for the high-altitude position test. The co-add is already in the
    telluric frame and in vacuum wavenumber; what it shares with an FTS spectrum is only
    what the window fit consumes: the grid, the flux and the air mass.
    """

    with np.load(path) as data:
        nu, flux = np.asarray(data["wavenumber_vacuum_cm1"]), np.asarray(data["flux"])
        return FTSSpectrum(
            path=path, sha256=file_sha256(path), source_name=f"echelle co-add {path.name}",
            comment=f"MJD {float(data['mjd_start']):.5f}-{float(data['mjd_stop']):.5f}",
            date_mst="", julian_day=0, universal_time_start="", universal_time_stop="",
            airmass_start=float(data["airmass_start"]), airmass_stop=float(data["airmass_stop"]),
            stated_resolution_cm1=float(np.median(nu)) / float(data["resolving_power"]),
            transform_samples=0, point_of_center=0, wavenumber_vacuum_cm1=nu, flux=flux,
            grid_residual_cm1=0.0)


def window_edges(spectrum, v1: float, v2: float, width_cm1: float,
                 minimum_snr: float) -> list[dict]:
    """Tile the requested range, keeping only windows the file actually measured.

    These files are one transform over 1630-9510 cm-1, but the instrument's
    filters pass a fraction of that; outside them the "spectrum" is noise, whose
    99th percentile still looks like a continuum. `window_continuum_snr` is the
    same test the ILS measurement uses, for the same reason.
    """

    nu = spectrum.wavenumber_vacuum_cm1
    edges = np.arange(v1, v2 + 0.5 * width_cm1, width_cm1)
    windows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # An echelle co-add leaves NaN where a frame flagged a pixel; FTS files have none.
        inside = (nu >= lo) & (nu < hi) & np.isfinite(spectrum.flux)
        if inside.sum() < 100:
            continue
        snr = window_continuum_snr(spectrum.flux[inside])
        if snr < minimum_snr:
            continue
        windows.append({"v1": float(lo), "v2": float(hi), "continuum_snr": round(snr, 1)})
    return windows


def atlas_pages(directory: Path, v1: float | None, v2: float | None,
                  minimum_snr: float, names=None) -> tuple[list[dict], dict]:
    """One window per page, spanning the whole page.

    Returns the jobs and the pages read, keyed by path, so a window's fit is
    handed the spectrum rather than re-reading it.
    """

    # wnNNNN (photatl) or phNNNNN (niratl); both prefixes are two letters.
    paths = sorted((p for p in directory.iterdir() if is_atlas_page(p)),
                   key=lambda p: int(p.name[2:]))
    if not paths:
        raise SystemExit(f"no atlas pages (wnNNNN or phNNNNN) under {directory}")
    if names:
        missing = set(names) - {p.name for p in paths}
        if missing:
            raise SystemExit(f"no such pages: {', '.join(sorted(missing))}")
        paths = [p for p in paths if p.name in set(names)]
    jobs, spectra = [], {}
    for path in paths:
        spectrum = read_solar_spectrum(path)
        nu = spectrum.wavenumber_vacuum_cm1
        lo, hi = float(nu[0]), float(nu[-1])
        if (v1 is not None and hi <= v1) or (v2 is not None and lo >= v2):
            continue
        snr = window_continuum_snr(spectrum.flux)
        if snr < minimum_snr:
            continue
        spectra[str(path)] = spectrum
        jobs.append({"v1": lo, "v2": hi, "continuum_snr": round(snr, 1),
                     "file": str(path), "spectrum_sha256": spectrum.sha256})
    return jobs, spectra


def arcturus_pages(directory: Path, epochs, v1: float | None, v2: float | None,
                   minimum_snr: float, names=None) -> tuple[list[dict], dict]:
    """One window per page and epoch, spanning the whole page, as `atlas_pages`.

    Both epochs of a page share its window, so a job is keyed by window and epoch,
    and the spectra by path and epoch.
    """

    paths = sorted((p for p in directory.iterdir()
                    if p.name.startswith("ab") and p.name.endswith("_") and p.name[2:-1].isdigit()),
                   key=lambda p: int(p.name[2:-1]))
    if names:
        missing = set(names) - {p.name for p in paths}
        if missing:
            raise SystemExit(f"no such pages: {', '.join(sorted(missing))}")
        paths = [p for p in paths if p.name in set(names)]
    jobs, spectra = [], {}
    for path in paths:
        for epoch in epochs:
            spectrum = arcturus_as_fts_spectrum(read_arcturus_page(path, epoch))
            nu = spectrum.wavenumber_vacuum_cm1
            lo, hi = float(nu[0]), float(nu[-1])
            if (v1 is not None and hi <= v1) or (v2 is not None and lo >= v2):
                continue
            # The summer epoch has no data below 2014 cm-1: those pages ship zeros.
            if not np.isfinite(spectrum.flux).any():
                continue
            snr = window_continuum_snr(spectrum.flux)
            if snr < minimum_snr:
                continue
            key = f"{path}#{epoch}"
            spectra[key] = spectrum
            jobs.append({"v1": lo, "v2": hi, "continuum_snr": round(snr, 1), "file": str(path),
                         "epoch": epoch, "spectrum_key": key, "spectrum_sha256": spectrum.sha256})
    return jobs, spectra


def job_key(row) -> tuple:
    """What a resumed run recognises a finished job by: its window, and its epoch if any."""

    return (round(row["v1"], 3), row.get("epoch"))


def run_identity(spectra: dict) -> SimpleNamespace:
    """One sha256 for a run over many files: of their names and their hashes."""

    digest = hashlib.sha256()
    for key in sorted(spectra):
        digest.update(f"{Path(key).name}:{spectra[key].sha256}\n".encode())
    return SimpleNamespace(sha256=digest.hexdigest())


def input_hashes(root: Path, args, spectrum, species) -> dict:
    """Identify the files a run consumed, not just where they were.

    A silently changed line list or profile is exactly what a record exists to
    catch, and a path cannot catch it. The solar record's first version carried
    only the spectrum and the profile, which left the line lists -- the input
    most likely to move underneath a run -- unrecorded.
    """

    line_root = root / LINE_ROOT
    entries = {
        "spectrum": str(args.spectrum), "spectrum_sha256": spectrum.sha256,
        "profile": str(root / args.profile),
        "profile_sha256": file_sha256(root / args.profile),
        "mt_ckd": str(root / "data/lblrtm/LBLRTM/data/absco-ref_wv-mt-ckd.nc"),
        "aer_line_root": str(line_root), "aer_version": "3.9",
        "scan_cache": str(args.scan_cache),
    }
    # Each epoch's own atmosphere, when the epochs have one each.
    for epoch, path in sorted((getattr(args, "epoch_profiles", None) or {}).items()):
        entries[f"profile_{epoch}"] = str(root / path)
        entries[f"profile_{epoch}_sha256"] = file_sha256(root / path)
    # "flat" and "auto" name no file: the flat source, or the Payne Zero band for each window.
    if getattr(args, "stellar", None) is not None and str(args.stellar) not in ("flat", "auto"):
        entries["stellar"] = str(root / args.stellar)
        entries["stellar_sha256"] = file_sha256(root / args.stellar)
    if getattr(args, "coadd", None):
        entries["coadd"] = str(root / args.coadd)
        entries["coadd_sha256"] = file_sha256(root / args.coadd)
        for item in json.loads((root / args.coadd).read_text())["components"]:
            entries[f"coadd_profile_{item['label']}_sha256"] = file_sha256(root / item["profile"])
    if getattr(args, "scan_profile", None):
        entries["scan_profile"] = str(root / args.scan_profile)
        entries["scan_profile_sha256"] = file_sha256(root / args.scan_profile)
    if args.accuracy_mode == "fast":
        # Not consumed: a record must not name an input the run never read.
        del entries["mt_ckd"]
    elif Path(entries["mt_ckd"]).exists():
        entries["mt_ckd_sha256"] = file_sha256(Path(entries["mt_ckd"]))
    for name in sorted(species):
        stem = f"{AER_MOLECULE_IDS[name]:02d}_{name}"
        candidate = line_root / stem / stem
        if candidate.exists():
            entries[f"aer_{name}_sha256"] = file_sha256(candidate)
    if getattr(args, "h2o_pressure_shift", "aer") == "hitran" and "H2O" in species:
        table = DataPaths.bootstrapped(root).h2o_pressure_shift
        entries["hitran_h2o_pressure_shift"] = str(table)
        entries["hitran_h2o_pressure_shift_sha256"] = file_sha256(table)
    if getattr(args, "line_coupling", False):
        coupling = line_root.parent / "lncpl_lines"
        entries["aer_line_coupling"] = str(coupling)
        entries["aer_line_coupling_sha256"] = file_sha256(coupling)
    return entries


def physics_record(root: Path, fwhm_cm1: float, accuracy_mode: str = "mt_ckd",
                   o2_cia: bool = False, line_coupling: bool = False,
                   stellar_broadening: bool = False, h2o_pressure_shift: str = "aer",
                   pressure_width_scale: float = 1.0, pressure_width_species: str = "H2O,O2",
                   line_strength_table: Path | None = None,
                   line_position_table: Path | None = None,
                   telluric_from_clean_pixels: bool = False,
                   clean_solar_depth: float = 0.01, clean_max_masked: float = 0.6,
                   clean_envelope: str = "max", vsini_kms: float = 0.0, pin=(),
                   coadd: Path | None = None, arcturus: dict | None = None,
                   lower_column_species: str = "", lower_column_depth_km: float = 1.0,
                   echelle: dict | None = None) -> dict:
    """What produced these numbers: the fixed physics and the code that ran it.

    The hashes of this driver and of the module that fits, because this one
    delegates the fit and a change in either changes the result.
    """

    try:
        from importlib.metadata import version
    except ImportError:  # pragma: no cover
        version = None
    import tellurix_fts.window

    driver = Path(__file__).resolve()
    fitter = Path(tellurix_fts.window.__file__).resolve()
    return {
        **PHYSICS,
        # What this run used, not the photatl default PHYSICS carries: niratl
        # runs at 0.01859, and a record that named 0.01753 would rebuild every
        # window on the wrong grid (export_transmission_hdf5 reads this).
        "fwhm_cm1": float(fwhm_cm1),
        # The Arcturus atlas holds R, not the FWHM, fixed: each window's sinc is
        # sinc_resolving_power at its centre, so no one FWHM describes the run.
        **(arcturus or {}),
        # An echelle co-add: a Gaussian LSF at a fixed R, a flat source, no sinc.
        **(echelle or {}),
        # Disc centre is fitted at 0; a flux atlas carries the Sun's rotation.
        "vsini_kms": float(vsini_kms),
        "accuracy_mode": accuracy_mode,
        # A record without the key predates the option and had no O2 continuum.
        "o2_cia": bool(o2_cia),
        # Likewise: a record without it fitted uncoupled lines. This is what was
        # asked for; the record's per-row `line_coupling` is what each window used.
        "line_coupling": bool(line_coupling),
        # Likewise: without it the only free width was lsf_sigma_kms.
        "stellar_broadening": bool(stellar_broadening),
        # Likewise: without it the H2O pressure shifts were AER's.
        "h2o_pressure_shift": h2o_pressure_shift,
        # Likewise: without these the widths were AER's and every pixel set the
        # telluric parameters. Each row says whether the clean-pixel fit was used.
        "pressure_width_scale": float(pressure_width_scale),
        "pressure_width_species": pressure_width_species,
        # Likewise: without these the strengths were AER's.
        **line_strength_provenance(None if line_strength_table is None else root / line_strength_table),
        # Likewise: without these the positions were the line list's.
        **line_position_provenance(None if line_position_table is None else root / line_position_table),
        "telluric_from_clean_pixels": bool(telluric_from_clean_pixels),
        # A record without clean_envelope used the running maximum.
        **({"clean_solar_depth": float(clean_solar_depth), "clean_max_masked": float(clean_max_masked),
            "clean_envelope": clean_envelope}
           if telluric_from_clean_pixels else {}),
        # A record without pin fitted every window's telluric parameters itself.
        # One string: a record's physics are HDF5 attributes, which hold no dict.
        **({"pin": ",".join(sorted(pin))} if pin else {}),
        # A record without these fitted one scale per species over the whole column.
        **({"lower_column_species": lower_column_species,
            "lower_column_depth_km": float(lower_column_depth_km)} if lower_column_species else {}),
        # A record without coadd fitted one atmosphere at the stated zenith angle.
        **({"coadd": str(coadd), "coadd_sha256": file_sha256(root / coadd)} if coadd else {}),
        "driver": driver.name,
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "fitter": f"{fitter.parent.name}/{fitter.name}",
        "fitter_sha256": hashlib.sha256(fitter.read_bytes()).hexdigest(),
        "tellurix": version("tellurix") if version else None,
    }


def physics_of(root: Path, args) -> dict:
    return physics_record(
        root, args.fwhm_cm1, args.accuracy_mode, args.o2_cia, args.line_coupling,
        args.stellar_broadening, args.h2o_pressure_shift,
        pressure_width_scale=args.pressure_width_scale,
        pressure_width_species=args.pressure_width_species,
        line_strength_table=args.line_strength_table,
        line_position_table=args.line_position_table,
        telluric_from_clean_pixels=args.telluric_from_clean_pixels,
        clean_solar_depth=args.clean_solar_depth, clean_max_masked=args.clean_max_masked,
        clean_envelope=args.clean_envelope, vsini_kms=args.vsini_kms, pin=args.pin,
        coadd=args.coadd, arcturus=arcturus_physics(args),
        lower_column_species=args.lower_column_species,
        lower_column_depth_km=args.lower_column_depth_km,
        echelle=({"instrument": "Gaussian LSF (echelle)", "resolving_power": float(args.resolving_power),
                  "stellar": str(args.stellar), "fwhm_cm1": 0.0}
                 if getattr(args, "echelle", None) is not None else None))


def arcturus_physics(args) -> dict | None:
    """The Arcturus fit's own physics, for the record; None for the Sun."""

    if not args.arcturus:
        return None
    return {
        "fwhm_cm1": 0.0,
        "sinc_resolving_power": float(args.sinc_resolving_power),
        "stellar": str(args.stellar), "vsini_kms": float(args.vsini_kms),
        "macroturbulence_kms": float(args.macroturbulence_kms),
        "normalize_stellar_source": False,
        "zenith_angle_deg": 0.0,
        "epochs": ",".join(args.epochs),
        # One string: a record's physics are HDF5 attributes, which hold no dict.
        **({"epoch_profiles": ",".join(f"{k}={v}" for k, v in sorted(args.epoch_profiles.items()))}
           if args.epoch_profiles else {}),
    }


def scan_column_ratios(root: Path, args, scan_profile) -> dict:
    """Per species, the fitted atmosphere's column over the scan profile's.

    For a co-add the fitted column is the node-weighted mean of each day's
    column times that node's air mass, and the cut's own air mass is then 1
    (the driver sets it so); otherwise the fit profile's vertical column.
    """

    def columns(profile):
        return {name: float(np.sum(profile.air_column_cm2 * np.asarray(vmr)))
                for name, vmr in profile.vmr.items()}

    scan = columns(scan_profile)
    if args.coadd:
        spec = json.loads((root / args.coadd).read_text())
        total = sum(node["weight"] for item in spec["components"] for node in item["nodes"])
        fitted = {}
        for item in spec["components"]:
            day = columns(load_atmosphere_csv(root / item["profile"]))
            for node in item["nodes"]:
                share = node["weight"] / total / np.cos(np.radians(node["zenith_angle_deg"]))
                for name, value in day.items():
                    fitted[name] = fitted.get(name, 0.0) + share * value
    else:
        fitted = columns(load_atmosphere_csv(root / args.profile))
    return {name: fitted[name] / scan[name] for name in scan if name in fitted and scan[name] > 0.0}


def scan_species(entry, args, root, profile, airmass: float) -> dict:
    """The window's species list, from the cache when it is already there.

    The scan ranks the vertical column at a low floor; the cut this fit applies
    is `--species-threshold` along **this** file's path. That separation is what
    lets one scan serve file 4 at air mass 4.7 and file 5 at 2.0, which is the
    whole reason a six-minute scan is affordable.
    """

    identity = ScanIdentity.for_profile(
        root / (args.scan_profile or args.profile), (entry["v1"], entry["v2"]),
        threshold=args.scan_threshold, line_budget=args.scan_line_budget,
        margin_cm1=args.margin_cm1, fwhm_cm1=entry.get("fwhm_cm1", args.scan_fwhm_cm1),
        samples_per_resolution=args.scan_samples_per_resolution)
    cached = cached_scan(
        args.scan_cache, identity, profile, root / LINE_ROOT,
        layer_chunk_size=args.layer_chunk_size,
        progress=(lambda line: print(line, flush=True)) if args.verbose_scan else None)
    ratio = getattr(args, "scan_column_ratios", None)
    species = species_above(cached, args.species_threshold, airmass=airmass, column_ratio=ratio)
    return {"species": species, "scan": identity.path(args.scan_cache).name,
            "scan_airmass": airmass, **({"scan_column_ratio": ratio} if ratio else {}),
            "scan_below_cut": [row["species"] for row in [*cached["fit"], *cached["rejected"]]
                               if row["species"] not in species],
            "scan_headroom": cached["headroom"]}


def run_one(entry, args, root, scan_profile, airmass: float, spectrum) -> dict:
    """Scan, fit and export one window."""

    started = time.time()
    scan = scan_species(entry, args, root, scan_profile, airmass)
    if not scan["species"]:
        # Nothing absorbs here at the scan's threshold. That is a result, not a
        # failure: record it and do not spend a fit proving it.
        return {**entry, **scan, "negligible_telluric": True,
                "seconds": round(time.time() - started, 1)}

    epoch = entry.get("epoch")
    settings = WindowSettings(
        spectrum=Path(entry["file"]), v1=entry["v1"], v2=entry["v2"],
        margin_cm1=args.margin_cm1, grid_margin_cm1=args.grid_margin_cm1,
        samples_per_resolution=args.samples_per_resolution,
        fwhm_cm1=entry.get("fwhm_cm1", args.fwhm_cm1),
        profile=(args.epoch_profiles or {}).get(epoch, args.profile),
        species=",".join(scan["species"]),
        stellar=str(args.stellar) if args.stellar is not None else "auto", vsini_kms=args.vsini_kms,
        macroturbulence_kms=args.macroturbulence_kms, epoch=epoch,
        source_continuum=False, normalize_source=False,
        continuum_degree=args.continuum_degree, stages=PHYSICS["stages"], pin=tuple(args.pin),
        # A co-add's nodes carry the geometry; --airmass then sets only the species cut.
        zenith_angle_deg=None if args.coadd else args.zenith_angle_deg,
        accuracy_mode=args.accuracy_mode, correction=None, gaussian_ils=args.echelle is not None,
        o2_cia=args.o2_cia, line_coupling=args.line_coupling,
        stellar_broadening=args.stellar_broadening, h2o_pressure_shift=args.h2o_pressure_shift,
        pressure_width_scale=args.pressure_width_scale,
        pressure_width_species=args.pressure_width_species,
        lower_column_species=args.lower_column_species,
        lower_column_depth_km=args.lower_column_depth_km,
        line_strength_table=args.line_strength_table,
        line_position_table=args.line_position_table,
        telluric_from_clean_pixels=args.telluric_from_clean_pixels,
        clean_solar_depth=args.clean_solar_depth, clean_max_masked=args.clean_max_masked,
        clean_envelope=args.clean_envelope, minimum_continuum_snr=args.minimum_snr,
        vectorize_layers=True, mixed_precision=True,
        precompute_opacity=args.precompute_opacity, self_broadening=args.self_broadening,
        layer_chunk_size=args.layer_chunk_size, coadd=args.coadd,
    )
    report, arrays = fit_window(settings, DataPaths.bootstrapped(root),
                                stellar_directory=root / args.stellar_directory, base=root,
                                spectrum=spectrum)

    mask = arrays["mask"]
    observed = arrays["observed_raw"]
    model_flux = arrays["model_flux"]
    star = arrays["stellar_only_pixels"]
    continuum = arrays["continuum"]
    transmission = arrays["transmission_pixels"]
    reliable = mask & (transmission >= args.min_transmission)
    # No pixel with usable transmission means the continuum and the columns are
    # exactly degenerate: their product still fits the data, the residual looks
    # ordinary, and `continuum_0` runs to its bound. Ten windows of 445 are like
    # this. They stay in the summary and the review bundle, where the flag is
    # worth seeing, and out of the HDF5 record, which is what a consumer reads.
    opaque = not bool(reliable.any())
    corrected = (observed / np.maximum(model_flux, 1e-6)) * star
    # Where the correction's level ends up. The fitted continuum cancels out of
    # that ratio, so on a window with no telluric-free pixel the continuum and
    # the column are degenerate: their product still fits the data, the residual
    # looks fine, and the ratio used for the correction is off by the whole
    # degenerate factor. Comparing the two where the star itself is unabsorbed
    # turns that into a number instead of leaving it implicit.
    star_flat = star / np.maximum(continuum, 1e-12)
    clean = reliable & np.isfinite(corrected) & (star_flat > 0.98) & (star > 1e-6)
    level = float(np.median(corrected[clean] / star[clean])) if clean.sum() >= 20 else float("nan")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz = args.output_dir / (f"{Path(entry['file']).name}_{epoch}.npz" if epoch else
                             f"{args.window_stem or Path(entry['file']).stem}_{entry['v1']:.0f}.npz")
    np.savez_compressed(
        npz, corrected=corrected,
        corrected_normalized=corrected / np.maximum(continuum, 1e-12),
        reliable=reliable, **arrays)

    parameters = report["parameters"]
    sigma = float(report["spectrum"]["uncertainty"])
    return {
        **entry, **scan,
        "npz": npz.name,
        "negligible_telluric": False,
        "opaque": opaque,
        "pixels": report["spectrum"]["pixels"],
        "masked": report["spectrum"]["masked"],
        "reliable": int(reliable.sum()),
        "grid_points": report["grid"]["points"],
        "mopd_cm": report["physics"]["mopd_cm"],
        "zenith_angle_deg": report["physics"]["zenith_angle_deg"],
        "airmass": report["physics"]["airmass_used"],
        "stellar_source": Path(report["stellar"]["source"]).name,
        # Per window: a coupled run refits a window without coupling when its
        # coupled opacity goes too negative (tellurix_fts.window.fit_window).
        "line_coupling": bool(report["physics"]["line_coupling"]),
        "line_coupling_refused": report["physics"].get("line_coupling_refused"),
        "line_coupling_trial": report["physics"].get("line_coupling_trial"),
        "telluric_from_clean_pixels": report["physics"].get("telluric_from_clean_pixels"),
        "parameters": parameters,
        "parameter_names": [str(n) for n in arrays["parameter_names"]],
        "at_bound": report["at_bound"],
        "all_stages_converged": report["all_stages_converged"],
        "condition_number": report["condition_number"],
        "pixel_sigma": sigma,
        "residual_rms": report["residuals"]["rms"],
        "residual_rms_over_noise": report["residuals"]["rms"] / sigma,
        "reduced_chi2": report["residuals"]["reduced_chi2"],
        "jitter_over_uncertainty": report["residuals"]["jitter_over_uncertainty"],
        "median_transmission": report["median_transmission"],
        # The exact check, made on the model grid where the identity holds. The
        # export carries a pixel-level figure too, but that one measures the
        # interpolation, not the split.
        "species_split_drift": report["species_split_drift"],
        "continuum_level": None if level != level else round(level, 4),
        "continuum_level_pixels": int(clean.sum()),
        "stages": report["stages"],
        "seconds": round(time.time() - started, 1),
    }


def record_row(row, npz_dir: Path, spectrum_sha: str) -> dict:
    """One record row, assembled from the summary and the window's own arrays.

    Read back from disk rather than carried in memory, so a run that was
    interrupted and resumed still writes a record covering every window.
    """

    with np.load(npz_dir / row["npz"]) as arrays:
        parameters = row["parameters"]
        species = [n for n in row["parameter_names"]
                   if n not in ("velocity_kms", "stellar_velocity_kms", "lsf_sigma_kms",
                                "stellar_broadening_kms",
                                "wavelength_stretch", "log_jitter")
                   and not n.startswith("continuum_") and not n.endswith("_LOW")]
        # An Arcturus row is a page and an epoch, keyed as the atlas record always was.
        key = ({"page": Path(row["file"]).name, "epoch": row["epoch"]} if row.get("epoch") else
               {"file": Path(row["file"]).name, "window": f"{row['v1']:.0f}-{row['v2']:.0f}"})
        return {
            **key,
            "page_sha256": row.get("spectrum_sha256", spectrum_sha),
            "log_column_scales": {s: float(parameters[s]) for s in species},
            "continuum_coeffs": np.asarray(parameters["continuum_coeffs"], dtype=float),
            "v1": row["v1"], "v2": row["v2"], "mopd_cm": row["mopd_cm"],
            "pixels": row["pixels"], "grid_points": row["grid_points"],
            "reliable": row["reliable"],
            "velocity_kms": parameters["velocity_kms"],
            "stellar_velocity_kms": parameters["stellar_velocity_kms"],
            "wavelength_stretch": 0.0,
            "lsf_sigma_kms": parameters["lsf_sigma_kms"],
            "log_jitter": parameters["log_jitter"],
            "pixel_sigma": row["pixel_sigma"],
            "residual_rms": row["residual_rms"],
            "residual_rms_over_noise": row["residual_rms_over_noise"],
            "reduced_chi2": row["reduced_chi2"],
            "median_transmission": row["median_transmission"],
            "continuum_level": row["continuum_level"] or 0.0,
            "continuum_level_pixels": row["continuum_level_pixels"],
            "condition_number": row["condition_number"],
            "all_stages_converged": row["all_stages_converged"],
            "negligible_telluric": row["negligible_telluric"],
            "airmass": row["airmass"], "zenith_angle_deg": row["zenith_angle_deg"],
            # A row written before the fallback existed used the run's setting.
            "line_coupling": int(row.get("line_coupling", False)),
            # Whether the telluric parameters came from the clean pixels; a row
            # without the key, or one that fell back, fitted them on every pixel.
            "clean_pixels": int(bool((row.get("telluric_from_clean_pixels") or {}).get("used"))),
            "stellar_broadening_kms": float(parameters.get("stellar_broadening_kms", 0.0)),
            "free_species": "+".join(species),
            # A lower column is not a species: readers rebuild molecules from
            # `species` and `free_species`, so it has a column of its own.
            **{f"log_lower_column_{n[:-4]}": float(parameters[n])
               for n in row["parameter_names"] if n.endswith("_LOW")},
            "at_bound": "+".join(row["at_bound"]),
            "parameter_names": row["parameter_names"],
            "sigma": arrays["sigma"], "correlation": arrays["correlation"],
            "ils_velocity_kms": arrays["ils_velocity_kms"],
            "ils_profile": arrays["ils_profile"],
        }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spectrum", type=Path, default=None,
                        help="a raw FTS spectrum, or a directory of photatl or niratl pages")
    parser.add_argument("--wallace2011-region", type=int, choices=sorted(WALLACE2011_REGIONS),
                        default=None,
                        help="fit this region of the Wallace 2011 flux atlas instead of --spectrum; "
                             "its air mass and sinc FWHM are the defaults")
    parser.add_argument("--iag", nargs="?", const="vis", choices=("vis", "nir"), default=None,
                        help="fit the IAG flux atlas instead of --spectrum: its VIS setting, or "
                             "with 'nir' its NIR one")
    parser.add_argument("--fluxatl", type=int, choices=sorted(FLUXATL_SCANS), default=None,
                        help="fit this scan's stretch of the Kurucz et al. 1984 flux atlas instead "
                             "of --spectrum; its sinc FWHM is the default, and its air mass is "
                             "only the species cut's (fit it with --coadd)")
    parser.add_argument("--arcturus", action="store_true",
                        help="fit the Arcturus IR atlas instead of --spectrum: a window per page "
                             "and epoch, at zenith 0, with ARCTURUS_FIT's source and sinc")
    parser.add_argument("--epochs", default="summer,winter", help="--arcturus: which epochs")
    parser.add_argument("--epoch-profile", action="append", default=[], metavar="EPOCH=PATH",
                        help="--arcturus: this epoch's atmosphere, relative to the checkout; "
                             "an epoch without one takes --profile. Repeatable.")
    parser.add_argument("--sinc-resolving-power", type=float, default=None,
                        help="--arcturus: each window's sinc is this R at its centre "
                             "(default ARCTURUS_FIT's)")
    parser.add_argument("--stellar", type=Path, default=None,
                        help="the source npz: --arcturus's Payne Zero (default ARCTURUS_FIT's), or for the Sun an "
                             "observed one in place of the Payne Zero bands, such as ACE-FTS (GitHub #2; "
                             "pass --macroturbulence-kms 0, it is observed)")
    parser.add_argument("--macroturbulence-kms", type=float, default=None,
                        help="the source's macroturbulence: default 1.5 for the Sun, "
                             "ARCTURUS_FIT's for Arcturus")
    parser.add_argument("--stellar-directory", type=Path, default=None,
                        help="where the solar_payne_zero_* bands are, relative to the checkout; "
                             "default data/stellar, and data/stellar/iag_nir for --iag nir")
    parser.add_argument("--vsini-kms", type=float, default=None,
                        help="rotational broadening of the solar source: 0 for disc centre, "
                             "1.9 for a flux atlas")
    parser.add_argument("--v1", type=float, default=None,
                        help="default: 1876, the blue edge of the reddest solar source, for "
                             "a raw spectrum; every page for an atlas")
    parser.add_argument("--v2", type=float, default=None, help="default: 9091")
    parser.add_argument("--window-cm1", type=float, default=30.0)
    parser.add_argument("--minimum-snr", type=float, default=30.0,
                        help="continuum over noise below which the file measured nothing here")
    parser.add_argument("--profile", type=Path,
                        default=Path("data/profiles/kitt_peak_19901218_era5_afgl.csv"))
    parser.add_argument("--zenith-angle-deg", type=float, default=None,
                        help="default: the air mass in the file's own header")
    parser.add_argument("--airmass", type=float, default=None,
                        help="the same as --zenith-angle-deg, stated as an air mass; "
                             "atlas pages record none, so they need one or the other")
    parser.add_argument("--fwhm-cm1", type=float, default=MEASURED_FWHM_CM1)
    parser.add_argument("--samples-per-resolution", type=float, default=4.0)
    parser.add_argument("--margin-cm1", type=float, default=25.0)
    parser.add_argument("--grid-margin-cm1", type=float, default=5.0)
    parser.add_argument("--continuum-degree", type=int, default=3)
    parser.add_argument("--min-transmission", type=float, default=0.15)
    parser.add_argument("--precompute-opacity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--self-broadening", choices=("linear", "frozen"), default="linear")
    parser.add_argument("--layer-chunk-size", type=int, default=0)
    parser.add_argument("--scan-cache", type=Path, default=root / "data/scans")
    parser.add_argument("--scan-threshold", type=float, default=2.0e-4,
                        help="the floor a scan evaluates down to, on the VERTICAL column. "
                             "It must sit below --species-threshold divided by the largest "
                             "air mass any file will ask for (4.73 for ftsspec_901218_4), "
                             "because rejecting on the bound is the one cut a scan cannot "
                             "undo. Lowering it makes scans slower, not wrong.")
    parser.add_argument("--species-threshold", type=float, default=1.0e-2,
                        help="peak optical depth ALONG THIS FILE'S PATH below which a "
                             "species is not worth a free parameter. Raised from 1e-3 "
                             "after measuring what a barely-detectable species does: "
                             "below tau 3e-3 a species rails at a column bound 38%% of the "
                             "time, and a free parameter the data cannot constrain absorbs "
                             "error from elsewhere -- at 5926-5956 CO2 and N2O both went to "
                             "their minimum soaking up a solar-model mismatch. The rate "
                             "falls to 3%% above tau 0.1 and to zero above 1.")
    parser.add_argument("--scan-line-budget", type=float, default=1.0e-6,
                        help="optical depth discarded by dropping weak lines; two orders "
                             "below --scan-threshold so it cannot move a species across it")
    parser.add_argument("--scan-samples-per-resolution", type=float, default=2.0)
    parser.add_argument("--o2-cia", action=argparse.BooleanOptionalAction, default=False,
                        help="add LBLRTM's O2 collision-induced continua (1.27 um, 1.06 um, "
                             "A-band, visible; tellurix.o2_cia). Off by default so a rerun "
                             "reproduces the records written before it existed.")
    parser.add_argument("--line-coupling", action=argparse.BooleanOptionalAction, default=False,
                        help="apply AER's first-order line coupling (CO2, CH4, O2), as LBLRTM "
                             "does. Off by default so a rerun reproduces earlier records.")
    parser.add_argument("--stellar-broadening", action=argparse.BooleanOptionalAction, default=False,
                        help="fit a Gaussian broadening of the solar source alone, so the solar "
                             "lines' extra width stops reaching the telluric lines through "
                             "lsf_sigma_kms. Off by default so a rerun reproduces earlier records.")
    parser.add_argument("--h2o-pressure-shift", choices=("hitran", "aer"), default="hitran",
                        help="whose H2O air pressure shifts: HITRAN's (default; built by "
                             "`tellurix-download-data hitran-h2o`) or AER's, as LBLRTM uses. AER "
                             "gives some 0.8-1.1 um lines a shift of the wrong sign.")
    parser.add_argument("--pressure-width-scale", type=float, default=1.0,
                        help="multiply gamma_air and gamma_self of --pressure-width-species: "
                             "Kitt Peak's lines are 5-11%% broader than AER's (1.11 for niratl; "
                             "docs/solar_fit_plan.md §4r). 1.0 reproduces earlier records.")
    parser.add_argument("--pressure-width-species", default="H2O,O2")
    parser.add_argument("--lower-column-species", default="",
                        help="species whose lowest layers get a second free column scale, "
                             "<SPECIES>_LOW (e.g. H2O): one ERA5 profile shape fitted files 4 and "
                             "5 of 1990-12-18 with too much boundary-layer water. Off by default.")
    parser.add_argument("--lower-column-depth-km", type=float, default=1.0,
                        help="layers whose centre lies within this of the lowest layer's centre "
                             "take the lower column (1.0 km: the lowest three of the Kitt Peak "
                             "ERA5 profiles, below 680 hPa)")
    parser.add_argument("--line-strength-table", type=Path, default=None,
                        help="per-line strength factors: a packaged table's name (step3_iter1) or a "
                             "path relative to the checkout (build_line_strength_table.py); without it AER's strengths")
    parser.add_argument("--line-position-table", type=Path, default=None,
                        help="experimental: per-line position shifts, a path relative to the checkout "
                             "(build_line_position_table.py); without it the line list's positions")
    parser.add_argument("--telluric-from-clean-pixels", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="fit columns, velocity and lsf_sigma_kms on pixels clear of solar "
                             "lines, then the rest with them pinned (tellurix_fts.window.fit_window)."
                             " Three fits a window. Off by default so a rerun reproduces earlier "
                             "records.")
    parser.add_argument("--clean-solar-depth", type=float, default=0.01)
    parser.add_argument("--clean-max-masked", type=float, default=0.6)
    parser.add_argument("--clean-envelope", choices=("max", "closing"), default="max",
                        help="what solar-line depth is measured below (WindowSettings.clean_envelope)")
    parser.add_argument("--pin", action="append", default=[], metavar="NAME=VALUE",
                        help="hold a parameter fixed in every window (WindowSettings.pin), for a "
                             "spectrum whose telluric lines are too weak to set it window by "
                             "window; measure it from the windows that can. Repeatable.")
    parser.add_argument("--coadd", type=Path, default=None,
                        help="a co-add description (scripts/make_iag_coadd.py), relative to the "
                             "checkout: fit the spectrum as a mean over several atmospheres "
                             "(tellurix.CoaddedTelluricModel); --airmass then sets only the species cut")
    parser.add_argument("--echelle", type=Path, default=None,
                        help="experimental: an echelle co-add npz (scripts/prepare_espresso_sequence.py) instead of "
                             "--spectrum, fitted with a Gaussian LSF at --resolving-power and, by default, a flat source")
    parser.add_argument("--resolving-power", type=float, default=None,
                        help="--echelle: R of the Gaussian LSF; each window's grid is sized from it at its centre")
    parser.add_argument("--accuracy-mode", choices=("mt_ckd", "fast"), default="mt_ckd",
                        help="'fast' drops the water continuum: only for windows past the end "
                             "of the MT_CKD table at 20000 cm-1, and as its own run with its "
                             "own record, so no record mixes the two physics.")
    parser.add_argument("--scan-fwhm-cm1", type=float, default=None,
                        help="the resolution the scan samples at; default --fwhm-cm1. Two "
                             "files of one campaign whose sincs differ by a percent (the 1983 "
                             "pair: 0.04167 and 0.04102) rank the same molecules, so one scan "
                             "can serve both while each is still fitted with its own sinc.")
    parser.add_argument("--scan-profile", type=Path, default=None,
                        help="the profile the scan ranks species with; default --profile. "
                             "Another date at the same site ranks the same molecules, so its "
                             "scans can serve (Wallace 2011 reuses the 1983 pair's), while the "
                             "fit still uses --profile.")
    parser.add_argument("--scan-column-ratio", action="store_true",
                        help="with --scan-profile from another site: scale each species' cut by "
                             "its column in the fitted atmosphere over the scan profile's "
                             "(species_above's column_ratio), not by air mass alone. Off by "
                             "default so a rerun cuts as its record did.")
    parser.add_argument("--verbose-scan", action="store_true")
    parser.add_argument("--stride", type=int, default=1, help="take every Nth window")
    parser.add_argument("--shard", default=None, metavar="I/N",
                        help="take every Nth window starting at I, for one GPU of N. "
                             "Interleaved rather than split by range, because the scan's "
                             "cost is concentrated in the line-rich red end and a "
                             "contiguous split would leave one worker idle for hours.")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many windows")
    parser.add_argument("--pages", default=None, metavar="wnNNNN,...",
                        help="atlas pages only (photatl, niratl): fit just these pages")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: data/corrected/solar, or data/corrected/atlas with --arcturus")
    parser.add_argument("--summary", type=Path, default=None,
                        help="default: <output-dir>/<spectrum stem>_summary.json")
    parser.add_argument("--record", type=Path, default=None,
                        help="default: <output-dir>/<spectrum stem>.h5")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compilation-cache", default=str(root / ".jax-cache"))
    parser.add_argument("--scan-only", action="store_true",
                        help="populate the scan cache and stop, which is the half that "
                             "is shared between files and worth running once")
    args = parser.parse_args()

    region = None
    args.window_stem = None
    args.epochs = [e.strip() for e in args.epochs.split(",") if e.strip()]
    args.epoch_profiles = {}
    for item in args.epoch_profile:
        epoch, _, path = item.partition("=")
        if epoch.strip() not in ("summer", "winter") or not path:
            raise SystemExit(f"--epoch-profile expects summer=PATH or winter=PATH, got {item!r}")
        args.epoch_profiles[epoch.strip()] = Path(path)
    if args.arcturus:
        if args.spectrum is not None:
            raise SystemExit("pass --spectrum or --arcturus, not both")
        args.spectrum = ARCTURUS
        args.window_stem = "arcturus"
        args.stellar = Path(args.stellar or ARCTURUS_FIT["stellar"])
        args.sinc_resolving_power = args.sinc_resolving_power or ARCTURUS_FIT["sinc_resolving_power"]
        args.vsini_kms = ARCTURUS_FIT["vsini_kms"] if args.vsini_kms is None else args.vsini_kms
        if args.macroturbulence_kms is None:
            args.macroturbulence_kms = ARCTURUS_FIT["macroturbulence_kms"]
        # The atlas is a compilation over many nights: the air mass goes into the scales.
        if args.airmass is not None or args.zenith_angle_deg not in (None, 0.0):
            raise SystemExit("--arcturus fits at zenith 0")
        args.zenith_angle_deg = 0.0
    elif args.epoch_profiles or args.sinc_resolving_power:
        raise SystemExit("--epoch-profile and --sinc-resolving-power are --arcturus options")
    args.vsini_kms = 0.0 if args.vsini_kms is None else args.vsini_kms
    if args.macroturbulence_kms is None:
        args.macroturbulence_kms = PHYSICS["macroturbulence_kms"]
    if args.wallace2011_region is not None:
        if args.spectrum is not None:
            raise SystemExit("pass --spectrum or --wallace2011-region, not both")
        region = WALLACE2011_REGIONS[args.wallace2011_region]
        args.spectrum = WALLACE2011 / region["file"]
        # sptr.reg1 and sptr.reg2 share the stem "sptr".
        args.window_stem = f"wallace2011_reg{args.wallace2011_region}"
        if args.airmass is None and args.zenith_angle_deg is None:
            args.airmass = region["airmass"]
        if args.fwhm_cm1 == MEASURED_FWHM_CM1:
            args.fwhm_cm1 = region["fwhm_cm1"]
    elif args.iag:
        if args.spectrum is not None:
            raise SystemExit("pass --spectrum or --iag, not both")
        region = IAG_NIR if args.iag == "nir" else IAG_VIS
        args.spectrum = IAG / region["file"]
        args.window_stem = f"iag_{args.iag}"
        if args.airmass is None and args.zenith_angle_deg is None:
            args.airmass = region["airmass"]
        if args.fwhm_cm1 == MEASURED_FWHM_CM1:
            args.fwhm_cm1 = region["fwhm_cm1"]
    elif args.echelle is not None:
        if args.spectrum is not None:
            raise SystemExit("pass --spectrum or --echelle, not both")
        if args.resolving_power is None:
            raise SystemExit("--echelle needs --resolving-power")
        args.spectrum = args.echelle
        args.window_stem = args.echelle.stem
        args.stellar = Path("flat") if args.stellar is None else args.stellar
        args.echelle_spectrum = read_echelle_coadd(root / args.echelle)
        nu = args.echelle_spectrum.wavenumber_vacuum_cm1
        # The run's nominal FWHM, for the species scan and the record; each window's own
        # follows from its centre (below).
        args.fwhm_cm1 = float(np.median(nu)) / args.resolving_power
    elif args.fluxatl is not None:
        if args.spectrum is not None:
            raise SystemExit("pass --spectrum or --fluxatl, not both")
        region = {**FLUXATL_SCANS[args.fluxatl], "spectrum": f"scan {args.fluxatl}"}
        args.spectrum = FLUXATL
        args.window_stem = f"fluxatl_{args.fluxatl}"
        if args.airmass is None and args.zenith_angle_deg is None:
            args.airmass = region["mean_airmass"]
        if args.fwhm_cm1 == MEASURED_FWHM_CM1:
            args.fwhm_cm1 = region["fwhm_cm1"]
        # On the tiling every other visible run shares (v1 = 10 mod 30), so the 1983
        # pair's species scans serve above 8530 cm-1; MT_CKD's table ends at 20000.
        low, high = region["range_cm1"]
        args.v1 = float(np.floor((low - 10.0) / 30.0) * 30.0 + 10.0) if args.v1 is None else args.v1
        args.v2 = min(high, 19990.0) if args.v2 is None else args.v2
    if args.iag == "nir":
        # The grid's floor of 2 samples per 0.00295 cm-1 sinc, 0.0015 cm-1, is
        # finer than any band in data/stellar holds, so this setting has its own
        # (generate_payne_zero_solar.py --fwhm-cm1 0.00295 --samples-per-resolution
        # 1.4, within resample_stellar_source's 1.5x). The windows are file 5's
        # tiling, 1876 + 30k, so its species scans are reused below 9091 cm-1.
        if args.stellar_directory is None:
            args.stellar_directory = Path("data/stellar/iag_nir")
        if args.samples_per_resolution == 4.0:
            args.samples_per_resolution = 2.0
        args.v1 = 4366.0 if args.v1 is None else args.v1
        args.v2 = 10000.0 if args.v2 is None else args.v2
    elif args.iag:
        # Payne Zero's visible band is sampled at 0.146 km/s, and the source may be at
        # most 1.5x coarser than the grid (`resample_stellar_source`): 2.2 per 0.0145
        # cm-1 is 0.099 km/s at 20000 cm-1. The sinc needs a step under 0.012 cm-1
        # (its boxcar inside the grid's Nyquist), which 0.0066 is.
        if args.samples_per_resolution == 4.0:
            args.samples_per_resolution = 2.2
        args.v1 = 9400.0 if args.v1 is None else args.v1
        args.v2 = 20000.0 if args.v2 is None else args.v2
    elif args.spectrum is None:
        raise SystemExit("pass --spectrum, --wallace2011-region, --iag, --fluxatl or --arcturus")
    if args.stellar_directory is None:
        args.stellar_directory = Path("data/stellar")

    stem = args.window_stem or args.spectrum.stem
    args.output_dir = args.output_dir or root / ("data/corrected/atlas" if args.arcturus
                                                 else "data/corrected/solar")
    args.summary = args.summary or args.output_dir / f"{stem}_summary.json"
    # The Arcturus record keeps the name every reader of the atlas defaults to.
    args.record = args.record or args.output_dir / (
        "arcturus_atlas.h5" if args.arcturus else f"{stem}.h5")
    if args.compilation_cache:
        from tellurix.compiled import enable_compilation_cache

        enable_compilation_cache(Path(args.compilation_cache))

    if args.scan_fwhm_cm1 is None:
        args.scan_fwhm_cm1 = args.fwhm_cm1
    if args.airmass is not None:
        if args.zenith_angle_deg is not None:
            raise SystemExit("pass --airmass or --zenith-angle-deg, not both")
        if args.airmass < 1.0:
            raise SystemExit("--airmass must be at least 1")
        args.zenith_angle_deg = float(np.degrees(np.arccos(1.0 / args.airmass)))
    profile = load_atmosphere_csv(root / (args.scan_profile or args.profile))
    args.scan_column_ratios = (scan_column_ratios(root, args, profile)
                               if args.scan_column_ratio else None)
    if args.scan_column_ratios:
        print("species cut scaled by column ratio: " + ", ".join(
            f"{k} {v:.2f}" for k, v in sorted(args.scan_column_ratios.items())))
    if args.arcturus:
        jobs, spectra = arcturus_pages(args.spectrum, args.epochs, args.v1, args.v2, args.minimum_snr,
                                       names=args.pages.split(",") if args.pages else None)
        for entry in jobs:
            entry["fwhm_cm1"] = 0.5 * (entry["v1"] + entry["v2"]) / args.sinc_resolving_power
        spectrum = run_identity(spectra)
    elif args.spectrum.is_dir() and region is None:
        jobs, spectra = atlas_pages(args.spectrum, args.v1, args.v2, args.minimum_snr,
                                      names=args.pages.split(",") if args.pages else None)
        spectrum = run_identity(spectra)
        if args.zenith_angle_deg is None:
            raise SystemExit("an atlas page records no air mass; pass --airmass or --zenith-angle-deg")
    elif args.echelle is not None:
        spectrum = args.echelle_spectrum
        spectra = {str(args.spectrum): spectrum}
        nu = spectrum.wavenumber_vacuum_cm1
        jobs = window_edges(spectrum, float(np.ceil(nu.min() / 10.0) * 10.0) if args.v1 is None else args.v1,
                            float(nu.max()) if args.v2 is None else args.v2, args.window_cm1, args.minimum_snr)
        for entry in jobs:
            entry["fwhm_cm1"] = 0.5 * (entry["v1"] + entry["v2"]) / args.resolving_power
    else:
        if region is not None:
            # The whole file: the atlas's region edges are where its good data
            # ends, and the S/N test below drops anything past them.
            atlas = "iag" if args.iag else "fluxatl" if args.fluxatl is not None else "wallace2011"
            spectrum = read_flux_atlas(
                atlas, root / args.spectrum if args.iag else args.spectrum, (0.0, 1.0e6),
                cache_directory=root / f"data/databases/{atlas}",
                airmass=args.airmass, fwhm_cm1=args.fwhm_cm1,
                source_name={"iag": f"IAG solar flux atlas, {region['spectrum']}, normalised flux",
                             "fluxatl": f"Kitt Peak solar flux atlas (Kurucz et al. 1984), "
                                        f"{region['spectrum']}, pseudo-residual flux",
                             "wallace2011": f"Kitt Peak flux atlas #2, {region['spectrum']}, observed flux"}[atlas])
        else:
            spectrum = read_solar_spectrum(args.spectrum)
        spectra = {str(args.spectrum): spectrum}
        if args.zenith_angle_deg is None and spectrum.airmass_mean is None:
            raise SystemExit(f"{args.spectrum.name} has no air mass; pass --zenith-angle-deg")
        nu = spectrum.wavenumber_vacuum_cm1
        first, last = ((float(np.ceil(nu.min() / 10.0) * 10.0), float(nu.max())) if region is not None
                       else (1876.0, 9091.0))
        jobs = window_edges(spectrum, first if args.v1 is None else args.v1,
                            last if args.v2 is None else args.v2,
                            args.window_cm1, args.minimum_snr)
    airmass = (1.0 / np.cos(np.radians(args.zenith_angle_deg))
               if args.zenith_angle_deg is not None else float(spectrum.airmass_mean))
    if args.coadd and args.scan_column_ratios:
        # The ratios already hold each node's air mass.
        airmass = 1.0
    jobs = jobs[:: args.stride]
    if args.shard:
        index, _, count = args.shard.partition("/")
        if args.arcturus:
            # By page, so a page's epochs share one worker and its one scan.
            pages = sorted({entry["file"] for entry in jobs}, key=lambda f: int(Path(f).name[2:-1]))
            mine = set(pages[int(index):: int(count)])
            jobs = [entry for entry in jobs if entry["file"] in mine]
        else:
            jobs = jobs[int(index):: int(count)]
    if args.limit:
        jobs = jobs[: args.limit]

    done = {}
    if args.resume and args.summary.exists():
        for row in json.loads(args.summary.read_text())["results"]:
            done[job_key(row)] = row

    results = list(done.values())
    started = time.time()
    for index, entry in enumerate(jobs, 1):
        key = job_key(entry)
        if key in done:
            continue
        entry = {"file": str(args.spectrum), "spectrum_sha256": spectrum.sha256, **entry}
        if args.scan_only:
            row = {**entry, **scan_species(entry, args, root, profile, airmass)}
            status = "scan: " + (", ".join(row["species"]) or "nothing above threshold")
        else:
            try:
                row = run_one(entry, args, root, profile, airmass,
                              spectra[entry.get("spectrum_key", entry["file"])])
                status = ("negligible telluric" if row["negligible_telluric"] else
                          f"rms/noise {row['residual_rms_over_noise']:5.2f}  "
                          f"{'+'.join(row['species'])}")
            # SystemExit as well as Exception, in case anything below still
            # reports a user error the CLI way: SystemExit is a BaseException
            # and would otherwise take the whole run down. `fit_window` itself
            # raises ValueError -- the first window does, since 1876-1906 cm-1
            # reaches 5330.5 nm and the reddest Payne Zero band stops at 5330.0.
            except (Exception, SystemExit) as exc:  # a bad window must not stop the run
                row = {**entry, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}
                status = f"FAILED: {exc}"
        results.append(row)
        done[key] = row
        # Every window has its own grid size and species set, so nothing XLA
        # compiled for the last one can be reused for the next; left in place it
        # is retention, and it is what killed the scan pass three windows in.
        import jax

        jax.clear_caches()
        print(f"[{index}/{len(jobs)}] {entry['v1']:7.1f}-{entry['v2']:7.1f} {entry.get('epoch') or ''} "
              f" {status}   "
              f"({(time.time() - started)/60:.1f} min elapsed)", flush=True)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(
            {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "spectrum": str(args.spectrum), "spectrum_sha256": spectrum.sha256,
             "profile": str(args.profile),
             "physics": physics_of(root, args),
             "settings": {"window_cm1": args.window_cm1, "minimum_snr": args.minimum_snr,
                          "samples_per_resolution": args.samples_per_resolution,
                          "margin_cm1": args.margin_cm1,
                          "grid_margin_cm1": args.grid_margin_cm1,
                          "continuum_degree": args.continuum_degree,
                          "min_transmission": args.min_transmission,
                          "scan_threshold": args.scan_threshold, "scan_fwhm_cm1": args.scan_fwhm_cm1,
                          "scan_profile": str(args.scan_profile or args.profile),
                          "species_threshold": args.species_threshold,
                          "scan_line_budget": args.scan_line_budget,
                          "airmass": airmass},
             "results": sorted(results, key=lambda r: r["v1"])},
            indent=2) + "\n", encoding="utf-8")

    fitted = [r for r in results if r.get("npz")]
    usable = [r for r in fitted if not r.get("opaque")]
    if usable and not args.scan_only:
        from tellurix import write_record
        from tellurix.fit import _ParameterCodec

        species = sorted({s for r in usable for s in r["species"]})
        # A lower column (--lower-column-species) is a column parameter too, after
        # the species, present in the windows whose species carry one.
        lower = sorted({n for r in usable for n in r["parameter_names"] if n.endswith("_LOW")})
        # The fit's own layout: with --stellar-broadening every window carries
        # stellar_broadening_kms, and a codec without it cannot place the row.
        codec = _ParameterCodec([*species, *lower], args.continuum_degree + 1,
                                include_stellar_velocity=True,
                                include_stellar_broadening=args.stellar_broadening)
        position = {name: index for index, name in enumerate(codec.names)}
        rows = []
        for row in sorted(usable, key=lambda r: r["v1"]):
            entry = record_row(row, args.output_dir, spectrum.sha256)
            # A window's parameter vector is not the run's: which species are
            # present depends on the window, so each row's sigma and correlation
            # are remapped into the union rather than assumed to line up.
            local = entry.pop("parameter_names")
            where = np.array([position[name] for name in local])
            sigma = np.zeros(len(codec.names))
            correlation = np.zeros((len(codec.names), len(codec.names)))
            sigma[where] = entry["sigma"]
            correlation[np.ix_(where, where)] = entry["correlation"]
            entry["sigma"], entry["correlation"] = sigma, correlation
            rows.append(entry)
        args.record.parent.mkdir(parents=True, exist_ok=True)
        write_record(
            args.record,
            run={"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 **{k: v for k, v in physics_of(root, args).items()
                    if k in ("driver", "driver_sha256", "fitter", "fitter_sha256", "tellurix")}},
            config={"window_cm1": args.window_cm1, "minimum_snr": args.minimum_snr,
                    "samples_per_resolution": args.samples_per_resolution,
                    "margin_cm1": args.margin_cm1, "grid_margin_cm1": args.grid_margin_cm1,
                    "continuum_degree": args.continuum_degree,
                    "min_transmission": args.min_transmission,
                    "scan_threshold": args.scan_threshold, "scan_fwhm_cm1": args.scan_fwhm_cm1,
                    "scan_profile": str(args.scan_profile or args.profile),
                    "species_threshold": args.species_threshold,
                    "scan_line_budget": args.scan_line_budget, "airmass": airmass,
                    # The grid's R, which an Arcturus window's FWHM was derived from.
                    **({"resolving_power": args.sinc_resolving_power} if args.arcturus else {})},
            physics=physics_of(root, args),
            inputs=input_hashes(root, args, spectrum, species),
            parameter_names=codec.names, species=species, pages=rows,
            continuum_degree=args.continuum_degree,
            key_fields=("page", "epoch") if args.arcturus else ("file", "window"),
            extra_columns=(("airmass", "f8"), ("zenith_angle_deg", "f8"), ("line_coupling", "i1"),
                           ("stellar_broadening_kms", "f8"), ("clean_pixels", "i1"),
                           *((f"log_lower_column_{n[:-4]}", "f8") for n in lower)),
        )
        print(f"wrote {args.record} ({args.record.stat().st_size/1e6:.2f} MB)")

    ok = [r for r in results if "error" not in r]
    print(f"\n{len(ok)} of {len(results)} succeeded; wrote {args.summary}")
    opaque_rows = [r for r in fitted if r.get("opaque")]
    if opaque_rows:
        print(f"{len(opaque_rows)} windows have no pixel above the transmission floor and "
              f"are kept out of the record: "
              + ", ".join(f"{r['v1']:.0f}" for r in opaque_rows))
    if usable:
        rms = np.array([r["residual_rms_over_noise"] for r in usable])
        print(f"residual rms / noise: median {np.median(rms):.2f}, "
              f"worst {rms.max():.2f}, best {rms.min():.2f}")


if __name__ == "__main__":
    main()
