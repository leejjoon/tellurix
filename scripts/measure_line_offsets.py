#!/usr/bin/env python
"""Per telluric feature, the observed - model position offset in every solar fit, and a
held-out test of correcting it.

Step 1 of a per-line position table (docs/line_intensity_corrections.md, "Line
positions"). The features are the strength table's (``tellurix_fts.line_depth``:
AER H2O and O2 clusters, S >= 3e-25), so indices agree with
docs/line_depth_ratios.json. In each fitted page every feature's offset is
``feature_measurements``' joint shift-and-scale fit; the page's median offset is
removed, because the fit has a velocity and a wavelength stretch per page. An offset is
in m/s, positive when the observed line is at higher wavenumber than the model.

A table is the mean offset over the ``--train`` fits (each fit one vote). It is then
tested on every other fit:

* prediction: correlation and slope of the held-out offsets on the table's, and their
  rms before and after subtracting it, over the features both have;
* local residuals, emulated: per tabled feature, the sum of squared observed - model
  within 0.06 cm-1 (telluric pixels as below) before and after moving it, by |offset|;
* page residuals, emulated: in each held-out page the model transmission within 0.1 cm-1 of
  each tabled feature is moved by the table's offset along a cubic spline, nothing else
  refitted; the rms of observed - model at telluric pixels (model T < 0.98, in the fit
  mask, solar model above 0.97 of continuum), before and after.

Only isolated features are tabled: no other catalogue feature with at least half the
strongest line's S within ``ISOLATION_CM1``. A weak feature in a stronger one's wing reads
that neighbour's error as its own offset (it repeats from fit to fit all the same), and
moving it alone makes the residual worse; those need a joint fit of the lines.

Both raw and shrunk tables are tested. The shrink is per feature, var_true /
(var_true + var_noise / n): var_noise from the same-day pair's difference (``--pair``),
var_true from the covariance of independent training fits.

Baker et al. (2020)'s per-feature offsets (Goettingen, solar model divided out by them;
docs/baker_telluric_ratios.json) are a further held-out set. Goettingen is at 0.2 km and
Kitt Peak at 2.1 km, so a pressure-shift error is ~1.4x larger there than a position
error would be; the slope of each held-out set on the table is reported for that.

    UV_CACHE_DIR=.uv-cache uv run python scripts/measure_line_offsets.py \\
        j83_2='data/corrected/solar/step3_iter1/ftsspec_830626_2_*.npz' \\
        j83_3='data/corrected/solar/step3_iter1/ftsspec_830626_3_*.npz' \\
        niratl='data/corrected/solar/step3_iter1/ph*.npz' \\
        wallace='data/corrected/solar/step3_iter1/wallace2011_reg[12]_*.npz' \\
        fluxatl='data/corrected/solar/fluxatl/fluxatl_*.npz' \\
        iag='data/corrected/solar/iag/iag_vis_*.npz' \\
        --train j83_2 j83_3 niratl --pair j83_2 j83_3 \\
        --output docs/line_offsets_heldout.json \\
        --table data/line_offset/held_out_wallace.npz
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
AER = ROOT / "data/lblrtm/AER_Line_File/aer_v_3.9/line_files_By_Molecule"
BAKER = ROOT / "docs/baker_telluric_ratios.json"
C = 299792458.0
MIN_PAGE_FEATURES = 5
TELLURIC = 0.98
SOLAR_CLEAN = 0.97
ISOLATION_CM1 = 0.2
LOCAL_CM1 = 0.06
BINS_MS = ((0, 50), (50, 100), (100, 1e9))


def load(path):
    with np.load(path) as data:
        nu = np.asarray(data["wavenumber_cm1"], float)
        order = np.argsort(nu)
        take = lambda key: np.asarray(data[key])[order]
        continuum = take("continuum")
        return dict(nu=nu[order], observed=take("flux") / continuum, model=take("model_flux") / continuum,
                    solar=take("stellar_only_pixels") / continuum, mask=take("mask").astype(bool))


def page_offsets(page, centres):
    from tellurix_fts.line_depth import feature_measurements

    found = feature_measurements(page["nu"], page["observed"], page["model"], page["solar"], page["mask"], centres)
    offsets = {i: v[2] for i, v in found.items() if np.isfinite(v[2])}
    if len(offsets) < MIN_PAGE_FEATURES:
        return {}
    median = float(np.median(list(offsets.values())))
    return {i: o - median for i, o in offsets.items()}


def measure(files, centres):
    """{feature: offset m/s}, averaged over the pages (overlaps) that hold it."""
    acc: dict[int, list[float]] = {}
    for path in files:
        for i, o in page_offsets(load(path), centres).items():
            acc.setdefault(i, []).append(o)
    return {i: float(np.mean(v)) for i, v in acc.items()}


def isolated(clusters, centres):
    s_max = np.array([c["s_max"] for c in clusters])
    out = np.ones(centres.size, bool)
    for k in range(centres.size):
        near = np.abs(centres - centres[k]) < ISOLATION_CM1
        near[k] = False
        out[k] = not np.any(near & (s_max >= 0.5 * s_max[k]))
    return out


def emulate_local(files, centres, shift_ms, size_ms):
    """Per |offset| bin: features, fraction better, change in summed squared residual."""
    rows = []
    for path in files:
        page = load(path)
        nu = page["nu"]
        transmitted_model = page["model"] / page["solar"]
        transmitted_observed = page["observed"] / page["solar"]
        ok = page["mask"] & (page["solar"] > SOLAR_CLEAN) & (transmitted_model < TELLURIC)
        spline = CubicSpline(nu, transmitted_model)
        for k, shift in shift_ms.items():
            c = centres[k]
            if not nu[0] + 0.2 < c < nu[-1] - 0.2:
                continue
            sel = ok & (np.abs(nu - c) < LOCAL_CM1)
            if sel.sum() < 4:
                continue
            before = np.sum((transmitted_observed[sel] - transmitted_model[sel]) ** 2)
            after = np.sum((transmitted_observed[sel] - spline(nu[sel] - shift / C * c)) ** 2)
            rows.append((abs(size_ms[k]), before, after))
    out = {}
    for lo, hi in BINS_MS:
        r = np.array([(b, a) for s, b, a in rows if lo <= s < hi])
        if len(r):
            out[f"{lo}-{hi:g}"] = {"features": int(len(r)), "better": float(np.mean(r[:, 1] < r[:, 0])),
                                   "sum_sq_change": float(r[:, 1].sum() / r[:, 0].sum() - 1)}
    return out


def emulate(files, centres, shift_ms):
    """Per page, telluric-pixel rms of observed - model, before and after the table's shifts."""
    keys = np.array(sorted(shift_ms))
    tabled = centres[keys]
    out = []
    for path in files:
        page = load(path)
        nu = page["nu"]
        transmitted_model = page["model"] / page["solar"]
        transmitted_observed = page["observed"] / page["solar"]
        pixels = page["mask"] & (page["solar"] > SOLAR_CLEAN) & (transmitted_model < TELLURIC)
        if pixels.sum() < 20:
            continue
        # Each pixel belongs to the nearest catalogue feature; it moves only if that
        # feature is in the table and within 0.1 cm-1.
        nearest = np.searchsorted(centres, nu).clip(1, centres.size - 1)
        nearest = np.where(np.abs(nu - centres[nearest - 1]) < np.abs(nu - centres[nearest]), nearest - 1, nearest)
        near = np.abs(nu - centres[nearest]) < 0.1
        spline = CubicSpline(nu, transmitted_model)
        shifted = transmitted_model.copy()
        moved = 0
        inside = (tabled > nu[0]) & (tabled < nu[-1])
        for k, c in zip(keys[inside], tabled[inside]):
            sel = near & (nearest == k)
            if sel.any():
                shifted[sel] = spline(nu[sel] - shift_ms[k] / C * c)
                moved += 1
        if not moved:
            continue
        before = transmitted_observed[pixels] - transmitted_model[pixels]
        after = transmitted_observed[pixels] - shifted[pixels]
        out.append(dict(page=Path(path).name, features_moved=moved, pixels=int(pixels.sum()),
                        rms_before=float(np.sqrt(np.mean(before**2))),
                        rms_after=float(np.sqrt(np.mean(after**2)))))
    return out


def compare(predicted, measured):
    common = sorted(set(predicted) & set(measured))
    if len(common) < 10:
        return {"features": len(common)}
    p = np.array([predicted[i] for i in common]); m = np.array([measured[i] for i in common])
    return {"features": len(common), "r": float(np.corrcoef(p, m)[0, 1]),
            "slope_measured_on_table": float(np.sum(p * m) / np.sum(p * p)),
            "rms_before_ms": float(np.sqrt(np.mean(m**2))),
            "rms_after_ms": float(np.sqrt(np.mean((m - p) ** 2))),
            "median_abs_before_ms": float(np.median(np.abs(m))),
            "median_abs_after_ms": float(np.median(np.abs(m - p)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", metavar="NAME=GLOB")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--pair", nargs=2, required=True, help="same-day pair, for the noise per fit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()

    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    clusters = [{k: v for k, v in c.items() if k != "members"} for c in cluster_features(read_feature_lines(AER))]
    centres = np.array([c["nu"] for c in clusters])
    files = {}
    for spec in args.datasets:
        name, pattern = spec.split("=", 1)
        files[name] = sorted(glob.glob(str(ROOT / pattern) if not Path(pattern).is_absolute() else pattern))
        print(f"{name}: {len(files[name])} pages", flush=True)
    offsets = {name: measure(paths, centres) for name, paths in files.items()}
    for name, o in offsets.items():
        print(f"{name}: {len(o)} features", flush=True)

    # Noise per fit from the same-day pair; true variance from independent training fits.
    a, b = (offsets[n] for n in args.pair)
    both = sorted(set(a) & set(b))
    noise_var = float(np.var([a[i] - b[i] for i in both]) / 2)
    independent = [n for n in args.train if n != args.pair[1]]
    covs = []
    for x in range(len(independent)):
        for y in range(x + 1, len(independent)):
            u, v = offsets[independent[x]], offsets[independent[y]]
            common = sorted(set(u) & set(v))
            if len(common) > 20:
                covs.append(float(np.cov([u[i] for i in common], [v[i] for i in common])[0, 1]))
    true_var = float(np.mean(covs)) if covs else float("nan")

    votes: dict[int, list[float]] = {}
    for name in args.train:
        for i, o in offsets[name].items():
            votes.setdefault(i, []).append(o)
    alone = isolated(clusters, centres)
    raw = {i: float(np.mean(v)) for i, v in votes.items()}
    shrink = {i: true_var / (true_var + noise_var / len(v)) for i, v in votes.items()}
    shrunk = {i: raw[i] * shrink[i] for i in raw}
    tables = {"raw": {i: v for i, v in raw.items() if alone[i]},
              "shrunk": {i: v for i, v in shrunk.items() if alone[i]}}
    crowded = {i: v for i, v in shrunk.items() if not alone[i]}

    report = {"generated_by": "scripts/measure_line_offsets.py", "train": args.train,
              "pages": {n: len(p) for n, p in files.items()},
              "noise_per_fit_ms": float(np.sqrt(noise_var)), "true_scatter_ms": float(np.sqrt(max(true_var, 0))),
              "pair_features": len(both), "table_features": len(raw),
              "table_features_two_or_more_fits": int(sum(len(v) >= 2 for v in votes.values())),
              "isolated_features": int(sum(alone[i] for i in raw)), "isolation_cm1": ISOLATION_CM1,
              "held_out": {}}
    baker = json.loads(BAKER.read_text())
    baker_offsets = {int(f["feature"]): float(f["offset_ms"]) for f in baker["features"]
                     if f.get("offset_ms") is not None and f.get("spectra", 0) >= 10}
    held_out = [n for n in files if n not in args.train]
    for kind, table in tables.items():
        section = report["held_out"].setdefault(kind, {})
        for name in held_out:
            pages = emulate(files[name], centres, table)
            before = np.array([p["rms_before"] for p in pages]); after = np.array([p["rms_after"] for p in pages])
            section[name] = {"offsets": compare(table, offsets[name]),
                             "local": emulate_local(files[name], centres, table, raw),
                             "residuals": {"pages": len(pages), "better": int(np.sum(after < before)),
                                           "median_rms_before_percent": float(100 * np.median(before)),
                                           "median_rms_after_percent": float(100 * np.median(after)),
                                           "median_change_percent": float(100 * np.median((after - before) / before))},
                             "per_page": pages}
            print(kind, name, json.dumps({k: v for k, v in section[name].items() if k != "per_page"}), flush=True)
        section["baker"] = {"offsets": compare(table, baker_offsets)}
        print(kind, "baker", json.dumps(section["baker"]), flush=True)
    report["held_out"]["crowded_shrunk_not_tabled"] = {
        name: {"offsets": compare(crowded, offsets[name]), "local": emulate_local(files[name], centres, crowded, raw)}
        for name in held_out}
    print("crowded", json.dumps(report["held_out"]["crowded_shrunk_not_tabled"]), flush=True)

    # Lines that are off in every fit, training and held out alike.
    report["features"] = [
        dict(clusters[i], index=i, isolated=bool(alone[i]), table_ms=round(raw[i], 1), shrunk_ms=round(shrunk[i], 1), fits=len(votes[i]),
             **{name: round(offsets[name][i], 1) for name in held_out if i in offsets[name]},
             **({"baker": round(baker_offsets[i], 1)} if i in baker_offsets else {}))
        for i in sorted(raw)]
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    args.table.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(sorted(i for i in raw if alone[i]))
    np.savez(args.table, feature=keys, nu=centres[keys], offset_ms=np.array([raw[i] for i in keys]),
             shrunk_ms=np.array([shrunk[i] for i in keys]), fits=np.array([len(votes[i]) for i in keys]))
    print(f"wrote {args.output} and {args.table}")


if __name__ == "__main__":
    main()
