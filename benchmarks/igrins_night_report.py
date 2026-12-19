"""Summarize IGRINS standards nights into one performance and fit-quality report.

Reads run directories written by ``scripts/fit_igrins_standard.py`` (each holds
``record.h5``, the per-frame ``*_summary.json``, ``log.txt`` and, when timed with
``/usr/bin/time -f %e``, ``time.txt`` whose last line is the wall time) and
writes one JSON. Nothing in the report is typed by hand: every number is read
from a run, and each run's code is named by the commit whose driver and fitter
hash to what the record states (``driver_sha256``, ``fitter_sha256``). A run
whose hashes match no commit in ``--commits`` is reported as ``uncommitted``.

    UV_CACHE_DIR=.uv-cache uv run python benchmarks/igrins_night_report.py \\
        --commits 9172e26 a5e745a \\
        --run k_main=<dir> --run k_trf=<dir> ... --reference k_main \\
        --output docs/igrins_night_performance.json

Pairs (``--compare a:b``) add per-row differences of b against a on the rows
both fitted: final objective, per-pixel z, the fitted columns and, where both
runs cached their arrays, the effective transmission's change in units of the
noise. ``suspect_current_rule`` re-scores every run with today's
``flag_suspect_rows``, so runs made under an older rule compare on one footing.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np

DRIVER = "scripts/fit_igrins_standard.py"
FITTER = "packages/tellurix-igrins/src/tellurix_igrins/standard.py"


def file_hash_at(commit, path):
    blob = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, check=True).stdout
    return hashlib.sha256(blob).hexdigest()


def rows_of(directory):
    out = {}
    for path in sorted(directory.glob("*_summary.json")):
        frame = path.name[:18]
        for row in json.loads(path.read_text())["results"]:
            out[(frame, row["order"])] = row
    return out


def run_summary(label, directory, commits):
    with h5py.File(directory / "record.h5") as record:
        attrs = {k: str(v) for k, v in record.attrs.items()}
        config = {k: str(v) for k, v in record["config"].attrs.items()}
    driver = [c for c, (d, _) in commits.items() if d == attrs["driver_sha256"]]
    fitter = [c for c, (_, f) in commits.items() if f == attrs["fitter_sha256"]]
    rows = rows_of(directory)
    log = (directory / "log.txt").read_text()
    closing = re.search(r"(\d+) order-frames in (\d+) s .*?; (\d+) reused a compilation", log)
    wall = None
    if (directory / "time.txt").exists():
        last = (directory / "time.txt").read_text().strip().splitlines()
        wall = float(last[-1]) if last and re.fullmatch(r"[\d.]+", last[-1]) else None
    stages = {}
    for row in rows.values():
        for stage in row["stages"]:
            entry = stages.setdefault(stage["stage"], {"iterations": 0, "seconds": 0.0})
            entry["iterations"] += int(stage["iterations"])
            entry["seconds"] += float(stage["seconds"])
    z = np.array([r["residual_z_rms"] for r in rows.values()], dtype=float)
    from tellurix_igrins import flag_suspect_rows
    rescored = 0
    for frame in {f for f, _ in rows}:
        mine = [{"order": o, "residual_z_rms": r["residual_z_rms"]}
                for (f, o), r in rows.items() if f == frame]
        rescored += sum(r["suspect"] for r in flag_suspect_rows(mine))
    stellar = ([] if config.get("stellar", "flat") == "flat" else list(rows.values()))
    return {
        "label": label,
        "directory_name": directory.name,
        "created": attrs.get("created"),
        "jax": attrs.get("jax"),
        # The first commit (in --commits order) whose driver and fitter both
        # match: the commit that introduced this code.
        "commit": next((c for c in driver if c in fitter), "uncommitted"),
        "driver_commits": driver, "fitter_commits": fitter,
        "solver": config.get("solver", "lbfgsb (before the choice existed)"),
        "blaze": bool(config.get("blaze", "") not in ("", "None")),
        "jitter": config.get("jitter", "constant"),
        "continuum_start": config.get("continuum_start", "constant"),
        "wall_seconds": wall,
        "driver_seconds": int(closing.group(2)) if closing else None,
        "order_frames": len(rows),
        "reused_compilation": int(closing.group(3)) if closing else None,
        "unconverged": int(sum(not r["all_stages_converged"] for r in rows.values())),
        "suspect": int(sum(bool(r.get("suspect")) for r in rows.values())),
        "suspect_current_rule": int(rescored),
        "residual_z_rms_median": float(np.nanmedian(z)),
        "residual_z_rms_max": float(np.nanmax(z)),
        "stages": {k: {"iterations": v["iterations"], "seconds": round(v["seconds"], 1)}
                   for k, v in stages.items()},
        "continuum_at_bound_rows": int(sum(any(a.startswith("continuum_") for a in r["at_bound"])
                                           for r in rows.values())),
        # The constant term separately: its bound is (-2, 2), the others' the
        # rule's continuum_bound, and it is the one that binds once a blaze
        # has been divided out.
        "constant_term_at_bound_rows": int(sum("continuum_0" in r["at_bound"]
                                               for r in rows.values())),
        "blaze_applied_rows": int(sum(bool(r.get("blaze_applied")) for r in rows.values())),
        **({} if not stellar else {
            "stellar_velocity_at_bound_rows": int(sum(abs(r["stellar_velocity_kms"]) > 59.9
                                                      for r in stellar)),
            # Absent before the sensitivity rule: every row fitted it.
            "stellar_velocity_held_rows": int(sum(not r.get("stellar_velocity_fitted", True)
                                                  for r in stellar)),
        }),
    }


def compare(a_dir, b_dir):
    a, b = rows_of(a_dir), rows_of(b_dir)
    common = sorted(set(a) & set(b))
    objective = np.array([b[k]["stages"][-1]["objective"] - a[k]["stages"][-1]["objective"]
                          for k in common])
    z = np.array([b[k]["residual_z_rms"] - a[k]["residual_z_rms"] for k in common])
    columns = {}
    for species in ("H2O", "CO2", "CH4", "CO", "N2O"):
        keys = [k for k in common if species in a[k].get("free_species", [])
                and species in b[k].get("free_species", [])]
        if keys:
            d = np.abs([b[k]["log_column_scales"][species] - a[k]["log_column_scales"][species]
                        for k in keys])
            columns[species] = {"rows": len(keys), "median_abs": float(np.median(d)),
                                "p90_abs": float(np.percentile(d, 90)), "max_abs": float(d.max())}
    change = []
    for frame, order in common:
        band = "H" if order >= 97 else "K"
        pa, pb = a_dir / f"{frame}_{band}{order}.npz", b_dir / f"{frame}_{band}{order}.npz"
        if not (pa.exists() and pb.exists()):
            continue
        x, y = np.load(pa), np.load(pb)
        ok = x["reliable"].astype(bool) & y["reliable"].astype(bool)
        if not ok.any():
            continue
        tx, ty = x["model_flux"] / x["stellar_only"], y["model_flux"] / y["stellar_only"]
        noise = x["uncertainty"] / np.abs(x["observed"])
        change.append(float(np.sqrt(np.mean(((ty - tx) / tx / noise)[ok] ** 2))))
    return {
        "rows": len(common),
        **({} if not change else {"effective_transmission_change_over_noise": {
            "rows": len(change), "median": float(np.median(change)),
            "p90": float(np.percentile(change, 90)), "max": float(np.max(change))}}),
        "objective_b_minus_a": {
            "median": float(np.median(objective)),
            "b_lower_by_more_than_0.5": int((objective < -0.5).sum()),
            "b_higher_by_more_than_0.5": int((objective > 0.5).sum()),
            "max": float(objective.max()), "min": float(objective.min()),
        },
        "residual_z_rms_b_minus_a": {"median": float(np.median(z)), "max_abs": float(np.abs(z).max())},
        "log_column_scale_change": columns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--commits", nargs="+", required=True)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B")
    parser.add_argument("--note", action="append", default=[], metavar="LABEL=TEXT")
    parser.add_argument("--hardware", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    commits = {c: (file_hash_at(c, DRIVER), file_hash_at(c, FITTER)) for c in args.commits}
    runs = dict(item.split("=", 1) for item in args.run)
    notes = dict(item.split("=", 1) for item in args.note)
    report = {
        "about": __doc__.split("\n\n")[0].replace("\n", " "),
        "hardware": args.hardware,
        "commits": {c: subprocess.run(["git", "log", "-1", "--format=%s", c], capture_output=True,
                                      text=True, check=True).stdout.strip() for c in args.commits},
        "runs": [],
        "comparisons": [],
    }
    for label, directory in runs.items():
        entry = run_summary(label, Path(directory), commits)
        if label in notes:
            entry["note"] = notes[label]
        report["runs"].append(entry)
    for pair in args.compare:
        a, b = pair.split(":")
        report["comparisons"].append({"a": a, "b": b, **compare(Path(runs[a]), Path(runs[b]))})
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
