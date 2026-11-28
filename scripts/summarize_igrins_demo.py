#!/usr/bin/env python
"""Band-level numbers for the Paper I IGRINS demonstration, from one run's cache.

For each ``--run BAND=DIR`` (a ``fit_igrins_standard.py`` output directory with
its per-order ``.npz`` arrays), over every order-frame:

* ``median_z_rms``: median of the driver's ``residual_z_rms`` (rms of
  (observed - model) / pipeline sigma over the reliable pixels);
* ``median_rms_over_noise``: median of the driver's ``residual_rms_over_noise``;
* ``line_free_z`` and ``line_z``: rms of (observed - model) / sigma pooled over
  reliable pixels whose telluric transmission is above ``--clear`` (0.99) or not.

``--exclude STEM:ORDER`` drops order-frames from every statistic; the Paper I
figure leaves out the two the docs call pathological (H107 of frame 0108 and
H104 of frame 0084, at 115 and 33 sigma).

With ``--coupling BASE=DIR --coupling CPL=DIR`` it also reports, per order, the
median ``residual_z_rms`` of both runs and the relative change.

    UV_CACHE_DIR=.uv-cache uv run python scripts/summarize_igrins_demo.py \\
        --run H=data/corrected/igrins/era5_midlat/seq_h \\
        --run K=data/corrected/igrins/era5_midlat/seq_k \\
        --coupling base=data/corrected/igrins/era5_midlat/base_k \\
        --coupling cpl=data/corrected/igrins/era5_midlat/cpl_k \\
        --output docs/igrins_demo_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rows(run: Path) -> list[dict]:
    out = []
    for path in sorted(run.glob("*_summary.json")):
        stem = path.name[: -len("_summary.json")]
        for row in json.loads(path.read_text())["results"]:
            out.append({**row, "stem": stem})
    return out


def band(run: Path, clear: float, exclude: set) -> dict:
    table = [r for r in rows(run) if (r["stem"], r["name"]) not in exclude]
    sums = {"line_free": [0.0, 0], "line": [0.0, 0]}
    for row in table:
        path = run / f"{row['stem']}_{row['name']}.npz"
        if not path.exists():
            continue
        with np.load(path) as d:
            ok = d["reliable"].astype(bool) & np.isfinite(d["residual"]) & (d["uncertainty"] > 0)
            z = d["residual"] / d["uncertainty"]
            free = d["transmission"] > clear
        for kind, sel in (("line_free", ok & free), ("line", ok & ~free)):
            sums[kind][0] += float(np.sum(z[sel] ** 2))
            sums[kind][1] += int(sel.sum())
    return {
        "order_frames": len(table),
        "median_z_rms": float(np.median([r["residual_z_rms"] for r in table])),
        "median_rms_over_noise": float(np.median([r["residual_rms_over_noise"] for r in table])),
        **{f"{k}_z": float(np.sqrt(s / n)) if n else None for k, (s, n) in sums.items()},
        **{f"{k}_pixels": n for k, (_, n) in sums.items()},
    }


def coupling(base: Path, cpl: Path) -> dict:
    a = {(r["stem"], r["name"]): r for r in rows(base)}
    b = {(r["stem"], r["name"]): r for r in rows(cpl)}
    out = {}
    for name in sorted({k[1] for k in a}):
        keys = [k for k in a if k[1] == name and k in b]
        za = np.array([a[k]["residual_z_rms"] for k in keys])
        zb = np.array([b[k]["residual_z_rms"] for k in keys])
        out[name] = {"frames": len(keys), "median_base": float(np.median(za)),
                     "median_coupled": float(np.median(zb)),
                     "change": float(np.median(zb) / np.median(za) - 1.0),
                     "frames_improved": int((zb < za).sum())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], metavar="BAND=DIR")
    parser.add_argument("--coupling", action="append", default=[], metavar="base|cpl=DIR")
    parser.add_argument("--clear", type=float, default=0.99)
    parser.add_argument("--exclude", action="append",
                        default=["SDCH_20181220_0108:H107", "SDCH_20181220_0084:H104"],
                        metavar="STEM:ORDER")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"description": __doc__.split("\n\n")[1].replace("\n", " "),
              "generated_by": "scripts/summarize_igrins_demo.py", "clear_transmission": args.clear,
              "excluded": args.exclude, "runs": {}, "bands": {}}
    exclude = {tuple(item.split(":", 1)) for item in args.exclude}
    for item in args.run:
        name, path = item.split("=", 1)
        report["runs"][name] = path
        report["bands"][name] = band(Path(path), args.clear, exclude)
        print(name, json.dumps(report["bands"][name]))
    pair = dict(item.split("=", 1) for item in args.coupling)
    if pair:
        report["coupling_runs"] = pair
        report["coupling"] = coupling(Path(pair["base"]), Path(pair["cpl"]))
        for k, v in report["coupling"].items():
            print(k, json.dumps(v))
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
