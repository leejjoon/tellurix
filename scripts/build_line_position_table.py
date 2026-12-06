#!/usr/bin/env python
"""Per-feature position offsets -> a per-line tellurix LinePositionTable (experimental).

Reads a table written by ``scripts/measure_line_offsets.py`` (isolated features only,
offsets in m/s) and gives every member line of each feature the feature's offset, as a
wavenumber shift at that line: shift = offset / c * nu. A blend's lines move together,
as its strength factor does in the strength table.

    UV_CACHE_DIR=.uv-cache uv run python scripts/build_line_position_table.py \\
        data/line_offset/held_out_wallace.npz --column shrunk_ms \\
        --output data/line_offset/held_out_wallace_lines.npz
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AER = ROOT / "data/lblrtm/AER_Line_File/aer_v_3.9/line_files_By_Molecule"
C = 299792458.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("features", type=Path)
    parser.add_argument("--column", default="shrunk_ms", choices=("shrunk_ms", "offset_ms"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tellurix.line_position import LinePositionTable
    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    lines = read_feature_lines(AER)
    clusters = cluster_features(lines)
    with np.load(args.features) as data:
        feature, centre, offset = data["feature"], data["nu"], data[args.column]
    rows = []
    for k, nu, ms in zip(feature.tolist(), centre.tolist(), offset.tolist()):
        cluster = clusters[k]
        if abs(cluster["nu"] - nu) > 1e-3:
            raise ValueError(f"feature {k} is at {cluster['nu']}, the offsets say {nu}: catalogue drift")
        for i in cluster["members"]:
            rows.append((lines["molecule"][i], lines["isotope"][i], lines["nu"][i], lines["elower"][i],
                         ms / C * lines["nu"][i]))
    rows.sort(key=lambda r: (r[2], r[0], r[1], r[3]))
    molecule, isotope, nu, elower, shift = (np.array(c) for c in zip(*rows))
    table = LinePositionTable(
        molecule_id=molecule.astype(int), isotope=isotope.astype(int), wavenumber_cm1=nu.astype(float),
        elower_cm1=elower.astype(float), shift_cm1=shift.astype(float),
        provenance={"built_from": {"features": str(args.features.relative_to(ROOT) if args.features.is_absolute()
                                                   else args.features),
                                   "features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
                                   "column": args.column, "feature_count": int(feature.size)},
                    "generated_by": "scripts/build_line_position_table.py"})
    table.save(args.output)
    print(f"{args.output}: {nu.size} lines from {feature.size} features; "
          f"|shift| median {1e3 * np.median(np.abs(shift)):.2f} mK, max {1e3 * np.max(np.abs(shift)):.2f} mK")


if __name__ == "__main__":
    main()
