#!/usr/bin/env python
"""The H2O feature offset catalogue: one row per tabled feature, for publication.

Gathers what docs/line_intensity_corrections.md ("H2O positions") measured into one
machine-readable table (ECSV), ``docs/h2o_offset_catalogue.ecsv``:

* the feature: index, intensity-weighted centre, member lines, and its strongest line
  (AER v3.9 position, isotopologue, strength, E''), with that line's HITRAN2024 quanta,
  position and air shift and their uncertainty codes;
* the Kitt Peak offset (scripts/measure_line_offsets.py, the mean of the training fits
  j83_2, j83_3, niratl), its error (the per-fit noise from the same-day pair, over
  sqrt(fits)), and the shrunk value;
* its effective pressure (scripts/feature_effective_pressure.py): P_eff = the weighted
  mean of (P / 1 atm)(296 K / T), the factor the fits scale an air shift by, with the
  weighted pressure and temperature; the ``blended`` flag; the air-shift error the
  offset implies if it is all shift, and the position error if it is all position;
* the held-out measurements of the same feature: Wallace 2011 and the Kurucz flux atlas
  (Kitt Peak), IAG and Baker et al. 2020 (Goettingen), ESPRESSO (Paranal);
* ATM24 (Toon 2024-06-20) minus HITRAN2024 air shift, member-strength-weighted.

An offset is observed minus model, in m/s, positive when the observed line is at higher
wavenumber; each spectrum's page median is removed, so the offsets are relative.

    UV_CACHE_DIR=.uv-cache uv run python scripts/build_offset_catalogue.py \\
        --table data/line_offset/held_out_wallace.npz --output docs/h2o_offset_catalogue.ecsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C_MS = 299792458.0
H2O_PAR = ROOT / "data/databases/hitran/h2o_par"


def hitran_records(lo: float, hi: float) -> list[str]:
    """HITRAN2024 H2O records (160 characters) in [lo, hi]."""
    out = []
    for path in sorted(H2O_PAR.glob("H2O_*.par")):
        a, b = (float(x) for x in path.stem.split("_")[1:3])
        if b < lo or a > hi:
            continue
        for line in open(path):
            if len(line.rstrip("\n")) >= 160 and line[:2].strip() == "1" and lo <= float(line[3:15]) <= hi:
                out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, default=ROOT / "docs/line_offsets_heldout.json")
    parser.add_argument("--effective-pressure", type=Path, default=ROOT / "docs/feature_effective_pressure.json")
    parser.add_argument("--hitran-check", type=Path, default=ROOT / "docs/hitran2024_position_check.json")
    parser.add_argument("--echelle", type=Path, default=ROOT / "docs/echelle_position_offsets.json")
    parser.add_argument("--echelle-set", default="espresso_zetoph")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from astropy.table import Table
    from tellurix.download import DataPaths
    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    catalogue = read_feature_lines(DataPaths.bootstrapped(ROOT).line_root)
    clusters = cluster_features(catalogue)
    with np.load(args.table) as data:
        keys = data["feature"].tolist()
        raw = dict(zip(keys, data["offset_ms"].tolist()))
        shrunk = dict(zip(keys, data["shrunk_ms"].tolist()))
        fits = dict(zip(keys, data["fits"].tolist()))
    heldout = json.loads(args.heldout.read_text())
    noise = float(heldout["noise_per_fit_ms"])
    held = {f["index"]: f for f in heldout["features"]}
    effective = json.loads(args.effective_pressure.read_text())
    fts_sets = effective["table"]["fts_sets"]
    peff = effective["features"]
    hit = json.loads(args.hitran_check.read_text())["per_feature"]
    echelle = json.loads(args.echelle.read_text())["sets"][args.echelle_set]["offsets"]

    strongest = {k: clusters[k]["members"][np.argmax(catalogue["strength"][clusters[k]["members"]])] for k in keys}
    lo = min(catalogue["nu"][i] for i in strongest.values()) - 0.1
    hi = max(catalogue["nu"][i] for i in strongest.values()) + 0.1
    records = hitran_records(lo, hi)
    by_iso: dict[int, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for iso in {int(catalogue["isotope"][i]) for i in strongest.values()}:
        rows = [r for r in records if r[2] == str(iso % 10)]
        by_iso[iso] = (np.array([float(r[3:15]) for r in rows]), np.array([float(r[45:55]) for r in rows]), rows)

    def hitran_line(i):
        """The HITRAN2024 record of catalogue line i: same isotopologue and E'', nearest position."""
        nu, el, rows = by_iso[int(catalogue["isotope"][i])]
        near = np.where((np.abs(nu - catalogue["nu"][i]) < 0.01) & (np.abs(el - catalogue["elower"][i]) < 0.01))[0]
        if not near.size:
            return None
        return rows[near[np.argmin(np.abs(nu[near] - catalogue["nu"][i]))]]

    columns: dict[str, list] = {name: [] for name in (
        "feature", "nu", "lines", "nu_strongest", "isotopologue", "s_strongest", "e_lower",
        "hitran_nu", "hitran_delta_air", "hitran_position_code", "hitran_shift_code",
        "global_upper", "global_lower", "local_upper", "local_lower",
        "offset_ms", "offset_err_ms", "fits", "offset_shrunk_ms",
        "p_eff_atm", "p_weighted_atm", "t_weighted_k", "blended",
        "implied_delta_air_error", "implied_delta_air_error_err", "implied_position_error",
        "wallace_ms", "fluxatl_ms", "iag_ms", "baker_ms", "espresso_ms", "espresso_groups", "espresso_p_eff_atm",
        "atm24_minus_hitran2024_delta_air")}
    for k in keys:
        c, i = clusters[k], strongest[k]
        f, p, h = held.get(k, {}), peff.get(str(k), {}), hit.get(str(k), {})
        record = hitran_line(i)
        nu = c["nu"]
        per_cm1 = nu / C_MS  # m/s -> cm-1
        table = p.get("table", {})
        thin = [p[n] for n in fts_sets if n in p]
        e = echelle.get(str(k))
        atm = h.get("atm_minus_hitran2024_shift_ms_per_atm")
        row = {
            "feature": k, "nu": nu, "lines": c["lines"], "nu_strongest": float(catalogue["nu"][i]),
            "isotopologue": int(catalogue["isotope"][i]), "s_strongest": float(catalogue["strength"][i]),
            "e_lower": float(catalogue["elower"][i]),
            "hitran_nu": float(record[3:15]) if record else np.nan,
            "hitran_delta_air": float(record[59:67]) if record else np.nan,
            "hitran_position_code": int(record[127]) if record else -1,
            "hitran_shift_code": int(record[132]) if record else -1,
            "global_upper": record[67:82].strip() if record else "",
            "global_lower": record[82:97].strip() if record else "",
            "local_upper": record[97:112].strip() if record else "",
            "local_lower": record[112:127].strip() if record else "",
            "offset_ms": raw[k], "offset_err_ms": noise / np.sqrt(fits[k]), "fits": fits[k],
            "offset_shrunk_ms": shrunk[k],
            "p_eff_atm": table.get("p_eff_atm", np.nan),
            "p_weighted_atm": float(np.mean([x["thin_pressure_atm"] for x in thin])) if thin else np.nan,
            "t_weighted_k": float(np.mean([x["thin_temperature_k"] for x in thin])) if thin else np.nan,
            "blended": bool(table.get("blended", False)),
            "implied_delta_air_error": raw[k] * per_cm1 / table["p_eff_atm"] if table else np.nan,
            "implied_delta_air_error_err": noise / np.sqrt(fits[k]) * per_cm1 / table["p_eff_atm"] if table else np.nan,
            "implied_position_error": raw[k] * per_cm1,
            "wallace_ms": f.get("wallace", np.nan), "fluxatl_ms": f.get("fluxatl", np.nan),
            "iag_ms": f.get("iag", np.nan), "baker_ms": f.get("baker", np.nan),
            "espresso_ms": e["mean_ms"] if e else np.nan, "espresso_groups": e["groups"] if e else 0,
            "espresso_p_eff_atm": (p[args.echelle_set]["response_atm"]
                                   if args.echelle_set in p and np.isfinite(p[args.echelle_set]["response_atm"])
                                   else p[args.echelle_set]["thin_atm"] if args.echelle_set in p else np.nan),
            "atm24_minus_hitran2024_delta_air": atm * per_cm1 if atm is not None else np.nan}
        for name, value in row.items():
            columns[name].append(value)

    out = Table(columns)
    decimals = {"offset_ms": 1, "offset_err_ms": 1, "offset_shrunk_ms": 1, "wallace_ms": 1, "fluxatl_ms": 1,
                "iag_ms": 1, "baker_ms": 1, "espresso_ms": 1, "p_eff_atm": 3, "p_weighted_atm": 3,
                "espresso_p_eff_atm": 3, "t_weighted_k": 1, "implied_delta_air_error": 5,
                "implied_delta_air_error_err": 5, "implied_position_error": 6,
                "atm24_minus_hitran2024_delta_air": 7}
    for name, places in decimals.items():
        out[name] = np.round(np.asarray(out[name], float), places)
    units = {"nu": "cm-1", "nu_strongest": "cm-1", "e_lower": "cm-1", "hitran_nu": "cm-1",
             "s_strongest": "cm/molecule", "hitran_delta_air": "cm-1/atm",
             "offset_ms": "m/s", "offset_err_ms": "m/s", "offset_shrunk_ms": "m/s",
             "p_eff_atm": "atm", "p_weighted_atm": "atm", "t_weighted_k": "K",
             "implied_delta_air_error": "cm-1/atm", "implied_delta_air_error_err": "cm-1/atm",
             "implied_position_error": "cm-1", "wallace_ms": "m/s", "fluxatl_ms": "m/s", "iag_ms": "m/s",
             "baker_ms": "m/s", "espresso_ms": "m/s", "espresso_p_eff_atm": "atm",
             "atm24_minus_hitran2024_delta_air": "cm-1/atm"}
    for name, unit in units.items():
        out[name].unit = unit
    descriptions = {
        "feature": "index in the AER H2O/O2 feature catalogue (tellurix_fts.line_depth)",
        "nu": "strength-weighted centre of the feature's AER lines",
        "lines": "AER lines in the feature (S > 3e-27)",
        "nu_strongest": "AER v3.9 position of the strongest line",
        "isotopologue": "HITRAN isotopologue number of the strongest line",
        "s_strongest": "AER v3.9 intensity at 296 K",
        "e_lower": "lower-state energy of the strongest line",
        "hitran_nu": "HITRAN2024 position of the strongest line",
        "hitran_delta_air": "HITRAN2024 air pressure shift of the strongest line (the fits use it)",
        "hitran_position_code": "HITRAN2024 position uncertainty code (n: 10^-n to 10^(1-n) cm-1; -1 unmatched)",
        "hitran_shift_code": "HITRAN2024 air-shift uncertainty code (same scale, cm-1/atm)",
        "offset_ms": "Kitt Peak observed - model offset, mean over the training fits (page median removed)",
        "offset_err_ms": "per-fit noise (same-day pair) / sqrt(fits)",
        "fits": "training fits that measured the feature (j83_2, j83_3, niratl)",
        "offset_shrunk_ms": "offset shrunk toward 0 by var_true / (var_true + var_noise / fits)",
        "p_eff_atm": "effective pressure: the weighted mean of (P / 1 atm)(296 K / T) the offset scales with",
        "p_weighted_atm": "the same weighting of P / 1 atm alone (optical-depth weighted)",
        "t_weighted_k": "the same weighting of T (optical-depth weighted)",
        "blended": "the measurement responds to the feature's own shift by >20% off the thin-line value: "
                   "a weak line in a stronger line's wing; the offset is not a clean measure of its own line",
        "implied_delta_air_error": "delta_air(true) - delta_air(HITRAN2024) if the offset is all air shift",
        "implied_delta_air_error_err": "its error from offset_err_ms",
        "implied_position_error": "nu(true) - nu(AER) if the offset is all position",
        "wallace_ms": "held out: Wallace et al. 2011 atlas (Kitt Peak), same method",
        "fluxatl_ms": "held out: Kurucz et al. solar flux atlas (Kitt Peak), same method",
        "iag_ms": "held out: IAG solar atlas (Goettingen), same method",
        "baker_ms": "held out: Baker et al. 2020 telluric spectra (Goettingen)",
        "espresso_ms": "ESPRESSO, zeta Oph, Paranal 2024-06-09/10, mean over co-added groups",
        "espresso_groups": "ESPRESSO groups that measured it",
        "espresso_p_eff_atm": "effective pressure at Paranal for the ESPRESSO measurement",
        "atm24_minus_hitran2024_delta_air": "Toon ATM 2024-06-20 minus HITRAN2024 air shift, strength-weighted "
                                            "over the members (0: equal)"}
    for name, text in descriptions.items():
        out[name].description = text
    out.meta = {"title": "H2O telluric feature offsets against AER v3.9 / HITRAN2024, 8800-17000 cm-1",
                "generated_by": "scripts/build_offset_catalogue.py",
                "inputs": {"table": str(args.table), "heldout": str(args.heldout.relative_to(ROOT)),
                           "effective_pressure": str(args.effective_pressure.relative_to(ROOT)),
                           "hitran_check": str(args.hitran_check.relative_to(ROOT)),
                           "echelle": f"{args.echelle.relative_to(ROOT)}:{args.echelle_set}"},
                "sign": "positive: observed line at higher wavenumber than the model",
                "noise_per_fit_ms": noise, "doc": "docs/line_intensity_corrections.md"}
    out.write(args.output, format="ascii.ecsv", overwrite=True)
    print(f"{args.output}: {len(out)} features, {int(np.sum(out['blended']))} blended, "
          f"{int(np.sum(out['hitran_position_code'] < 0))} without a HITRAN2024 match, "
          f"{int(np.sum(np.isfinite(out['espresso_ms'])))} with ESPRESSO")


if __name__ == "__main__":
    main()
