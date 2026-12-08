#!/usr/bin/env python
"""Do HITRAN2024's H2O line positions move the lines where the measured offsets say?

The position table (scripts/measure_line_offsets.py) is measured against AER v3.9's
H2O positions, which are HITRAN2020's (the file's header: "SOURCE FILE FROM HITRAN
2020", no position changes listed), with HITRAN2024's air pressure shifts (the fits'
default, ``--h2o-pressure-shift hitran``). HITRAN2024 has revised positions. If a
feature's offset is a position error that the newer edition corrected, the offset
equals the edition's move, c (nu_2024 - nu_2020) / nu: slope 1, the moved features
leaving little behind. If the editions agree where the offsets are large, the newer
positions do not explain them -- either they are not position errors, or HITRAN2024
did not fix them.

Each AER line is matched to HITRAN2024 on isotopologue, position (0.06 cm-1) and
lower-state energy (1 cm-1), as scripts/compare_o2_hitran.py does for O2. A feature's
move is the strength-weighted mean over its member lines. HITRAN2024's uncertainty
codes (the ``ierr`` digits: position first, air shift last) and reference codes are
read for each feature's strongest line, and the offsets are grouped by them. For an
echelle set, the part of the offset it shares with the table (sqrt of the mean product,
free of either's independent noise) is set against the position error the code allows:
if the offsets are position errors, lines with a tighter code should show smaller ones.

With ``--atm``, the same for G. Toon's ATM H2O list (mark4sun.jpl.nasa.gov/toon/linelist;
HITRAN2024's near-IR air shifts are "more heavily based on" ATM24, the 2024-06-20 list
there): its positions against AER's, and its air shifts against
HITRAN2024's (which the fits use), as m/s per atm -- an offset's slope on that is the
effective pressure at which ATM's shift would explain it.

Sets compared: the table (raw), and any echelle set of docs/echelle_position_offsets.json.

    UV_CACHE_DIR=.uv-cache uv run python scripts/compare_hitran2024_positions.py \\
        --table data/line_offset/held_out_wallace.npz \\
        --echelle docs/echelle_position_offsets.json:espresso_zetoph \\
        --atm data/databases/atm/HITRAN_gas_numbering_atm_20240620.161.gz \\
        --output docs/hitran2024_position_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_o2_hitran import match, read_par  # noqa: E402
from measure_line_offsets import AER  # noqa: E402

C_MS = 299792458.0
H2O_PAR = ROOT / "data/databases/hitran/h2o_par"
AER_H2O = AER / "01_H2O/01_H2O"


def read_records(lines, lo: float, hi: float):
    """H2O records of a 160-character HITRAN-format list in [lo, hi]: the compare_o2_hitran
    columns, plus ierr and iref."""
    rows, codes = [], []
    for line in lines:
        if len(line.rstrip("\n")) < 145 or line[:2].strip() != "1":
            continue
        nu = float(line[3:15])
        if not lo <= nu <= hi:
            continue
        # ATM 2024 writes Fortran exponents without the E (" 7.7000-26").
        f = lambda s, e: float(re.sub(r"(?<=\d)([+-]\d+)$", r"E\1", line[s:e].strip()))
        rows.append((int(line[2]), nu, f(15, 25), f(35, 40), f(40, 45), f(45, 55), f(55, 59), f(59, 67)))
        codes.append((line[127:133], line[133:145]))
    return np.array(rows), codes


def read_hitran(lo: float, hi: float):
    """HITRAN2024 (data/databases/hitran/h2o_par, tellurix-download-data hitran-h2o)."""
    rows, codes = [], []
    for path in sorted(H2O_PAR.glob("H2O_*.par")):
        a, b = (float(x) for x in path.stem.split("_")[1:3])
        if b < lo or a > hi:
            continue
        with open(path) as handle:
            r, c = read_records(handle, lo, hi)
        if len(r):
            rows.append(r)
            codes += c
    return np.concatenate(rows), codes


def shift_statistics(table: np.ndarray, per_atm: np.ndarray) -> dict:
    """The offset against a shift difference expressed as m/s per atm: the slope is the
    effective pressure (atm) at which that shift difference would explain the offset."""
    keep = np.isfinite(table) & np.isfinite(per_atm) & (per_atm != 0.0)
    t, d = table[keep], per_atm[keep]
    slope = float(t @ d / (d @ d))
    return {"features": int(keep.sum()), "rms_shift_difference_ms_per_atm": float(np.sqrt(np.mean(d ** 2))),
            "correlation": float(np.corrcoef(t, d)[0, 1]), "slope_atm": slope,
            "rms_offset_ms": float(np.sqrt(np.mean(t ** 2))),
            "rms_after_ms": float(np.sqrt(np.mean((t - slope * d) ** 2)))}


def statistics(table: np.ndarray, move: np.ndarray) -> dict:
    keep = np.isfinite(table) & np.isfinite(move)
    t, m = table[keep], move[keep]
    moved = np.abs(m) > 10.0
    out = {"features": int(keep.sum()), "moved_over_10_ms": int(moved.sum()),
           "rms_offset_ms": float(np.sqrt(np.mean(t ** 2))), "rms_move_ms": float(np.sqrt(np.mean(m ** 2))),
           "correlation": float(np.corrcoef(t, m)[0, 1]),
           "slope_offset_on_move": float(t @ m / (m @ m)),
           "rms_after_subtracting_move_ms": float(np.sqrt(np.mean((t - m) ** 2)))}
    if moved.sum() >= 5:
        tm, mm = t[moved], m[moved]
        out["moved_only"] = {"correlation": float(np.corrcoef(tm, mm)[0, 1]),
                             "slope_offset_on_move": float(tm @ mm / (mm @ mm)),
                             "rms_offset_ms": float(np.sqrt(np.mean(tm ** 2))),
                             "rms_after_subtracting_move_ms": float(np.sqrt(np.mean((tm - mm) ** 2)))}
    return out


def by_code(table: np.ndarray, codes: list[str]) -> dict:
    out = {}
    for code in sorted(set(codes)):
        sel = np.array([c == code for c in codes]) & np.isfinite(table)
        if sel.any():
            out[code] = {"features": int(sel.sum()), "median_abs_offset_ms": float(np.median(np.abs(table[sel]))),
                         "rms_offset_ms": float(np.sqrt(np.mean(table[sel] ** 2)))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--echelle", nargs="*", default=[], metavar="JSON:SET")
    parser.add_argument("--atm", type=Path, default=None,
                        help="Toon's ATM H2O list (HITRAN format, .gz), e.g. data/databases/atm/"
                             "HITRAN_gas_numbering_atm_20240620.161.gz (ATM24)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    lines = read_feature_lines(AER)
    clusters = cluster_features(lines)
    with np.load(args.table) as data:
        table = dict(zip(data["feature"].tolist(), data["offset_ms"].tolist()))
    features = sorted(table)
    member_nu = np.concatenate([lines["nu"][clusters[k]["members"]] for k in features])
    lo, hi = member_nu.min() - 1.0, member_nu.max() + 1.0

    aer = read_par(AER_H2O, molecule="1")
    aer = aer[(aer[:, 1] >= lo) & (aer[:, 1] <= hi)]
    hit, hit_codes = read_hitran(lo, hi)
    index = match(aer, hit)
    if args.atm:
        import gzip
        with gzip.open(args.atm, "rt") as handle:
            atm, _ = read_records(handle, lo, hi)
        atm_index = match(aer, atm)
    # AER line of each catalogue line, on isotopologue and position (the catalogue is read from AER).
    aer_key = {(int(i), round(n, 6)): j for j, (i, n) in enumerate(aer[:, :2])}

    atm_move, atm_shift = {}, {}
    move, dshift, pos_code, shift_code, pos_ref, shift_ref, matched = {}, {}, {}, {}, {}, {}, {}
    for k in features:
        members = clusters[k]["members"]
        rows = [aer_key.get((int(lines["isotope"][m]), round(float(lines["nu"][m]), 6)), -1) for m in members]
        rows = [r for r in rows if r >= 0 and index[r] >= 0]
        matched[k] = len(rows) / len(members)
        if not rows:
            continue
        s = aer[rows, 2]
        h = index[rows]
        move[k] = float(np.sum(s * (hit[h, 1] - aer[rows, 1])) / s.sum() / clusters[k]["nu"] * C_MS)
        dshift[k] = float(np.sum(s * (hit[h, 7] - aer[rows, 7])) / s.sum())
        top = h[np.argmax(s)]
        if args.atm:
            both = [(r, hh) for r, hh in zip(rows, h) if atm_index[r] >= 0]
            if both:
                r_, h_ = (np.array(x) for x in zip(*both))
                w, a_ = aer[r_, 2], atm_index[r_]
                atm_move[k] = float(np.sum(w * (atm[a_, 1] - aer[r_, 1])) / w.sum() / clusters[k]["nu"] * C_MS)
                # The fits use HITRAN2024's shifts: ATM's minus those, as m/s per atm.
                atm_shift[k] = float(np.sum(w * (atm[a_, 7] - hit[h_, 7])) / w.sum() / clusters[k]["nu"] * C_MS)
        ierr, iref = hit_codes[top]
        pos_code[k], shift_code[k] = ierr[0], ierr[5]
        pos_ref[k], shift_ref[k] = iref[0:2].strip(), iref[10:12].strip()

    report = {"generated_by": "scripts/compare_hitran2024_positions.py", "table": str(args.table),
              "aer_lines_in_range": int(len(aer)), "aer_lines_matched": int((index >= 0).sum()),
              "features": len(features), "features_fully_matched": int(sum(v == 1.0 for v in matched.values())),
              "sets": {}}
    sets = {"table_raw": {k: table[k] for k in features}}
    for item in args.echelle:
        path, name = item.rsplit(":", 1)
        offsets = json.loads(Path(path).read_text())["sets"][name]["offsets"]
        sets[name] = {int(k): v["mean_ms"] for k, v in offsets.items() if int(k) in table}
    for name, values in sets.items():
        keys = [k for k in values if k in move]
        t = np.array([values[k] for k in keys])
        m = np.array([move[k] for k in keys])
        report["sets"][name] = {
            "position_move": statistics(t, m),
            "by_position_code_of_strongest_line": by_code(t, [pos_code[k] for k in keys]),
            "by_shift_code_of_strongest_line": by_code(t, [shift_code[k] for k in keys]),
            "by_position_reference_of_strongest_line": by_code(t, [pos_ref[k] for k in keys])}
        if args.atm:
            ka = [k for k in keys if k in atm_move]
            ta = np.array([values[k] for k in ka])
            pa = np.array([atm_move[k] for k in ka])
            sa = np.array([atm_shift[k] for k in ka])
            design = np.column_stack([pa, sa])
            coef, *_ = np.linalg.lstsq(design, ta, rcond=None)
            report["sets"][name]["atm"] = {
                "position_move_atm_minus_aer": statistics(ta, pa),
                "shift_atm_minus_hitran2024": shift_statistics(ta, sa),
                "joint": {"position_coefficient": float(coef[0]), "shift_coefficient_atm": float(coef[1]),
                          "rms_after_ms": float(np.sqrt(np.mean((ta - design @ coef) ** 2)))}}
        if name != "table_raw":
            # Noise-free size of the offset common to this set and the table: sqrt of the
            # mean product (independent noise averages out), per position code, against
            # the largest position error the code allows (hitran.org/docs/uncertainties:
            # code n is an absolute uncertainty below 10^(1-n) cm-1), as a velocity.
            common = {}
            for code in sorted({pos_code[k] for k in keys}):
                sel = [i for i, k in enumerate(keys) if pos_code[k] == code]
                if len(sel) < 10:
                    continue
                tt = np.array([table[keys[i]] for i in sel])
                product = float(np.mean(tt * t[sel]))
                nu = np.array([clusters[keys[i]]["nu"] for i in sel])
                common[code] = {"features": len(sel), "correlation": float(np.corrcoef(tt, t[sel])[0, 1]),
                                "common_rms_ms": float(np.sqrt(max(product, 0.0))),
                                "code_limit_ms": float(np.median(10.0 ** (1 - int(code)) / nu * C_MS))}
            report["sets"][name]["common_with_table_by_position_code"] = common
        print(name, json.dumps(report["sets"][name], indent=1))
    # The AER/HITRAN2024 air-shift difference: zero in the fits (they use HITRAN2024's),
    # given for the record.
    d = np.array(list(dshift.values()))
    report["air_shift_hitran2024_minus_aer"] = {"median_abs": float(np.median(np.abs(d))),
                                                "rms": float(np.sqrt(np.mean(d ** 2)))}
    if args.atm:
        report["atm"] = {"file": str(args.atm), "lines_in_range": int(len(atm)),
                         "aer_lines_matched": int((atm_index >= 0).sum())}
    report["per_feature"] = {str(k): {"nu": float(clusters[k]["nu"]), "table_raw_ms": table[k],
                                      "move_ms": move.get(k), "atm_move_ms": atm_move.get(k),
                                      "atm_minus_hitran2024_shift_ms_per_atm": atm_shift.get(k), "matched_fraction": matched[k],
                                      "position_code": pos_code.get(k), "shift_code": shift_code.get(k),
                                      "position_reference": pos_ref.get(k), "shift_reference": shift_ref.get(k)}
                             for k in features}
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
