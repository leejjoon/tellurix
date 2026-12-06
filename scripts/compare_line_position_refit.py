#!/usr/bin/env python
"""Refit with a line-position table against the same fit without it, page by page.

The two runs must differ only in ``line_position_table`` (checked from the summaries'
physics records, fitter hashes aside). Per page: rms of observed - model at telluric
pixels (model T < 0.98, in both masks, solar model above 0.97 of continuum) and the
reduced chi^2. Per tabled feature: the summed squared residual within 0.06 cm-1, by the
table's |offset|; and the offset measured again (``tellurix_fts.line_depth``, page median
removed), which a right table takes toward 0.

    UV_CACHE_DIR=.uv-cache uv run python scripts/compare_line_position_refit.py \\
        --before data/corrected/solar/step3_iter1 \\
        --after data/corrected/solar/wallace2011_position_heldout \\
        --stem wallace2011_reg1 --stem wallace2011_reg2 \\
        --features data/line_offset/held_out_wallace.npz --column shrunk_ms \\
        --output docs/line_position_refit_wallace.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from measure_line_offsets import AER, BINS_MS, C, LOCAL_CM1, SOLAR_CLEAN, TELLURIC, load, page_offsets  # noqa: E402

IGNORED = {"line_position_table", "line_position_table_sha256", "line_position_built_from",
           "driver_sha256", "fitter_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--stem", action="append", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--column", default="shrunk_ms")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    centres = np.array([c["nu"] for c in cluster_features(read_feature_lines(AER))])
    with np.load(args.features) as data:
        table = dict(zip(data["feature"].tolist(), data[args.column].tolist()))
    report = {"generated_by": "scripts/compare_line_position_refit.py", "before": str(args.before),
              "after": str(args.after), "features": str(args.features), "column": args.column, "stems": {}}
    pages, local, remeasured = [], [], []
    for stem in args.stem:
        summaries = [json.loads((d / f"{stem}_summary.json").read_text()) for d in (args.before, args.after)]
        physics = [{k: v for k, v in s["physics"].items() if k not in IGNORED} for s in summaries]
        differs = sorted(k for k in set(physics[0]) | set(physics[1]) if physics[0].get(k) != physics[1].get(k))
        if differs:
            raise SystemExit(f"{stem}: the runs differ in more than the position table: {differs}")
        chi2 = [{r["npz"]: r["reduced_chi2"] for r in s["results"] if r.get("npz")} for s in summaries]
        report["stems"][stem] = {"line_position_table": summaries[1]["physics"].get("line_position_table")}
        for name in sorted(set(chi2[0]) & set(chi2[1])):
            a, b = load(args.before / name), load(args.after / name)
            if not np.array_equal(a["nu"], b["nu"]):
                raise SystemExit(f"{name}: the two fits have different pixels")
            nu = a["nu"]
            tm = [p["model"] / p["solar"] for p in (a, b)]
            to = a["observed"] / a["solar"]
            pixels = a["mask"] & b["mask"] & (a["solar"] > SOLAR_CLEAN) & (tm[0] < TELLURIC)
            if pixels.sum() < 20:
                continue
            rms = [float(np.sqrt(np.mean((to - t)[pixels] ** 2))) for t in tm]
            pages.append(dict(page=name, rms_before=rms[0], rms_after=rms[1],
                              chi2_before=chi2[0][name], chi2_after=chi2[1][name]))
            for k, shift in table.items():
                c = centres[k]
                if not nu[0] + 0.2 < c < nu[-1] - 0.2:
                    continue
                sel = pixels & (np.abs(nu - c) < LOCAL_CM1)
                if sel.sum() >= 4:
                    local.append((abs(shift), float(np.sum((to - tm[0])[sel] ** 2)), float(np.sum((to - tm[1])[sel] ** 2))))
            off = [page_offsets(p, centres) for p in (a, b)]
            for k in set(off[0]) & set(off[1]) & set(table):
                remeasured.append((table[k], off[0][k], off[1][k]))

    before = np.array([p["rms_before"] for p in pages]); after = np.array([p["rms_after"] for p in pages])
    c0 = np.array([p["chi2_before"] for p in pages]); c1 = np.array([p["chi2_after"] for p in pages])
    report["pages"] = {"count": len(pages), "rms_better": int(np.sum(after < before)),
                       "median_rms_before_percent": float(100 * np.median(before)),
                       "median_rms_after_percent": float(100 * np.median(after)),
                       "median_rms_change_percent": float(100 * np.median((after - before) / before)),
                       "chi2_better": int(np.sum(c1 < c0)),
                       "median_chi2_change_percent": float(100 * np.median((c1 - c0) / c0))}
    report["local"] = {}
    for lo, hi in BINS_MS:
        r = np.array([(b, a) for s, b, a in local if lo <= s < hi])
        if len(r):
            report["local"][f"{lo}-{hi:g}"] = {"features": int(len(r)), "better": float(np.mean(r[:, 1] < r[:, 0])),
                                               "sum_sq_change": float(r[:, 1].sum() / r[:, 0].sum() - 1)}
    t, o0, o1 = np.array(remeasured).T
    report["offsets"] = {"features": int(t.size), "rms_before_ms": float(np.sqrt(np.mean(o0**2))),
                         "rms_after_ms": float(np.sqrt(np.mean(o1**2))),
                         "median_abs_before_ms": float(np.median(np.abs(o0))),
                         "median_abs_after_ms": float(np.median(np.abs(o1))),
                         "slope_after_on_table": float(np.sum(t * o1) / np.sum(t * t))}
    report["per_page"] = pages
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_page"}, indent=1))


if __name__ == "__main__":
    main()
