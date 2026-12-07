#!/usr/bin/env python
"""Per-feature position offsets in echelle time series, against the Kitt Peak table.

The high-altitude position test (docs/line_intensity_corrections.md, "H2O positions: a
held-out table"; scripts/survey_telluric_sequences.py). The table (``--table``,
scripts/measure_line_offsets.py) was measured at Kitt Peak, ~790 hPa. If its offsets are
errors of *position*, a site at another pressure sees the same offsets: slope 1 on the
table, up to the slope's own systematics. If they are errors of the *pressure shift*,
the offsets scale with pressure: ~0.94 at Paranal (744 hPa), ~0.78 at Maunakea (617 hPa).

The reference for "up to the slope's own systematics" is the held-out FTS sets measured
the same way (docs/line_offsets_heldout.json): on the raw table, Wallace 2011 0.96 and
the Kurucz et al. flux atlas 0.74, both Kitt Peak, IAG 1.06 and Baker et al. 0.90, both
Goettingen. Their spread, not the slope's formal error, is what a site difference must
clear.

Each named set is a glob of fitted pages (``fit_fts_batch.py --echelle``), one or more
co-added groups. In each page every feature's offset is
``tellurix_fts.line_depth.feature_measurements``' (windows ``--core-cm1``/``--shift-cm1``,
widened for an echelle's coarser sampling) less the page median; a feature's offset is
the mean over the groups that hold it, its error their scatter over sqrt(n). Reported per
set: features in common with the table, correlation, slope on the raw and the shrunk
table with a bootstrap 68% interval, rms before and after subtracting the table, and the
O2 features (not tabled) as a null control: their offsets should scatter about 0 (the
median is forced to ~0 where a page holds mostly O2, as the O2 A band pages do).

    UV_CACHE_DIR=.uv-cache uv run python scripts/measure_echelle_offsets.py \\
        espresso_zetoph='data/corrected/echelle/zet_oph_60471/espresso_*.npz' \\
        spirou_wasp33='data/corrected/echelle/wasp33_60575/spirou_*.npz:0.12:0.25' \\
        --table data/line_offset/held_out_wallace.npz --output docs/echelle_position_offsets.json \\
        --compare espresso_zetoph:control_espresso

The control (scripts/degrade_fts_to_echelle.py) is a Kitt Peak spectrum degraded to the
echelle's resolution; it is also measured at full resolution (``native``), which gives
what resolution alone does to the offsets. Note j83_2 is one of the table's training
fits, so its slope on the table is not a held-out one.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from measure_line_offsets import AER, MIN_PAGE_FEATURES, load  # noqa: E402

PRESSURE_RATIO = {"Paranal": 744.0 / 790.0, "Maunakea": 617.0 / 790.0}


def page_offsets(page, centres, core_cm1, shift_cm1):
    from tellurix_fts.line_depth import feature_measurements

    found = feature_measurements(page["nu"], page["observed"], page["model"], page["solar"], page["mask"],
                                 centres, core_cm1=core_cm1, shift_cm1=shift_cm1)
    offsets = {i: v[2] for i, v in found.items() if np.isfinite(v[2])}
    if len(offsets) < MIN_PAGE_FEATURES:
        return {}
    median = float(np.median(list(offsets.values())))
    return {i: o - median for i, o in offsets.items()}


def slope_with_interval(table, measured, rng, draws=2000):
    slope = float(np.sum(table * measured) / np.sum(table * table))
    picks = rng.integers(0, table.size, (draws, table.size))
    boot = np.sum(table[picks] * measured[picks], axis=1) / np.sum(table[picks] ** 2, axis=1)
    return slope, [float(np.percentile(boot, 16)), float(np.percentile(boot, 84))]


def paired(a: dict, b: dict) -> dict:
    """Set ``a``'s offsets against set ``b``'s, on the tabled features both hold.

    At r < 1 a one-way regression slope is pulled toward 0 by the scatter in whichever
    set is the regressor, so three estimates of the scale are given: a on b, the inverse
    of b on a, and the ratio of the rms. A scale is determined only as far as they agree.
    """
    keys = [k for k in a["offsets"] if k in b["offsets"] and a["offsets"][k]["table_raw_ms"] is not None]
    x = np.array([b["offsets"][k]["mean_ms"] for k in keys])
    y = np.array([a["offsets"][k]["mean_ms"] for k in keys])
    return {"features": len(keys), "correlation": float(np.corrcoef(x, y)[0, 1]),
            "slope_a_on_b": float(x @ y / (x @ x)), "inverse_slope_b_on_a": float(y @ y / (x @ y)),
            "rms_ratio": float(np.sqrt(np.mean(y ** 2) / np.mean(x ** 2))),
            "rms_difference_ms": float(np.sqrt(np.mean((y - x) ** 2)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+", metavar="NAME=GLOB[:CORE:SHIFT]")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--core-cm1", type=float, default=0.05)
    parser.add_argument("--shift-cm1", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", nargs="*", default=[], metavar="A:B",
                        help="pairs of set names: A's offsets against B's (e.g. a site against its control)")
    args = parser.parse_args()

    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    clusters = cluster_features(read_feature_lines(AER))
    centres = np.array([c["nu"] for c in clusters])
    molecule = [c["molecule"] for c in clusters]
    with np.load(args.table) as data:
        raw = dict(zip(data["feature"].tolist(), data["offset_ms"].tolist()))
        shrunk = dict(zip(data["feature"].tolist(), data["shrunk_ms"].tolist()))
    rng = np.random.default_rng(1)
    report = {"generated_by": "scripts/measure_echelle_offsets.py", "table": str(args.table),
              "pressure_shift_prediction": PRESSURE_RATIO, "sets": {}}
    for item in args.sets:
        name, _, rest = item.partition("=")
        pattern, *windows = rest.split(":")
        core, shift = (float(windows[0]), float(windows[1])) if windows else (args.core_cm1, args.shift_cm1)
        files = sorted(glob.glob(str(ROOT / pattern) if not Path(pattern).is_absolute() else pattern))
        per_group: dict[int, dict[str, list]] = {}
        for path in files:
            stem = Path(path).name
            group = stem.split("_g")[1][:2] if "_g" in stem else "00"  # a control is one "group"
            for k, o in page_offsets(load(path), centres, core, shift).items():
                per_group.setdefault(k, {}).setdefault(group, []).append(o)
        # A feature on two overlapping pages of one group is one measurement.
        values = {k: [float(np.mean(v)) for v in groups.values()] for k, groups in per_group.items()}
        mean = {k: float(np.mean(v)) for k, v in values.items()}
        multi = [np.std(v, ddof=1) for v in values.values() if len(v) >= 2]
        entry = {"files": len(files), "core_cm1": core, "shift_cm1": shift, "features": len(mean),
                 "groups": len({g for groups in per_group.values() for g in groups}),
                 "per_group_scatter_ms": float(np.median(multi)) if multi else None}
        for label, table in (("raw", raw), ("shrunk", shrunk)):
            keys = sorted(set(mean) & set(table))
            if len(keys) < 10:
                continue
            t, m = np.array([table[k] for k in keys]), np.array([mean[k] for k in keys])
            slope, interval = slope_with_interval(t, m, rng)
            entry[label] = {"features": len(keys), "correlation": float(np.corrcoef(t, m)[0, 1]),
                            "slope_measured_on_table": slope, "slope_68": interval,
                            "rms_before_ms": float(np.sqrt(np.mean(m ** 2))),
                            "rms_after_ms": float(np.sqrt(np.mean((m - t) ** 2))),
                            "median_abs_ms": float(np.median(np.abs(m)))}
        # Cluster molecules are HITRAN numbers: 1 H2O, 7 O2.
        o2 = np.array([mean[k] for k in mean if molecule[k] in ("O2", 7)])
        h2o_untabled = np.array([mean[k] for k in mean if molecule[k] in ("H2O", 1) and k not in raw])
        entry["o2_control"] = ({"features": int(o2.size), "median_ms": float(np.median(o2)),
                                "rms_ms": float(np.sqrt(np.mean(o2 ** 2)))} if o2.size else None)
        entry["h2o_not_tabled"] = ({"features": int(h2o_untabled.size),
                                    "rms_ms": float(np.sqrt(np.mean(h2o_untabled ** 2)))}
                                   if h2o_untabled.size else None)
        entry["offsets"] = {str(k): {"nu": float(centres[k]), "molecule": molecule[k], "mean_ms": mean[k],
                                     "groups": len(values[k]), "table_raw_ms": raw.get(k)} for k in sorted(mean)}
        report["sets"][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items() if k != "offsets"}, indent=1))
    report["comparisons"] = {}
    for pair in args.compare:
        a, b = pair.split(":")
        report["comparisons"][pair] = paired(report["sets"][a], report["sets"][b])
        print(pair, json.dumps(report["comparisons"][pair]))
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
