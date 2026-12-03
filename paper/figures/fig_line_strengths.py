#!/usr/bin/env python
"""Paper figure: per-line strength errors, and the evidence that they are strengths.

(a) The same-day air-mass test: each feature's observed/model optical-depth ratio
    in 1983-06-26 file 2 (air mass 5.37) against file 3 (3.09). A strength error
    repeats (slope 1); solar-model residue under a telluric line would scale as
    3.09/5.37 = 0.57.
(b) Another site, instrument and decade: the mean ratio over 53 of Baker et al.
    (2020)'s IAG telluric spectra against the mean over the Kitt Peak fits.
(c) Air mass within the IAG spectra, over every unsaturated feature: the slope of
    each feature's ratio against 1/X across the spectra, against its mean ratio - 1.
    A strength error does not follow 1/X (slope 0); a fixed residue of the
    reduction, a constant fraction of the continuum, gives ratio - 1 ~ c/X, hence
    slope = (ratio - 1) / <1/X>. Marked: the features whose slope is beyond 3 sigma
    (verdict "fixed part"), about as many as the scatter alone predicts.
(d) Held out: Wallace et al. 2011 regions 1-2 refitted with a table built from the
    1983 pair and niratl alone (no Wallace, no IAG; held_out_wallace_detrended.npz);
    per-window flatness of the corrected spectrum at telluric pixels, all pixels.

Inputs: ``docs/line_depth_ratios.json``, ``docs/baker_telluric_ratios.json``,
``docs/baker_line_corrections.csv`` (per-feature IAG ratio, 1/X slope and verdict,
from ``scripts/vet_baker_line_corrections.py``) and
``docs/wallace2011_strength_heldout_reg{1,2}_all.json``, all committed; the 53 air
masses for <1/X> come from ``data/line_strength/baker2020_ratios_per_spectrum.npz``
(git-ignored), and the value is recorded in the output ``.json``. The fitted line in
(c) runs through the origin, weighted by each slope's error and unweighted.

    UV_CACHE_DIR=.uv-cache uv run python paper/figures/fig_line_strengths.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "paper/figures/output"
DOCS = ROOT / "docs"
PER_SPECTRUM = ROOT / "data/line_strength/baker2020_ratios_per_spectrum.npz"

BLUE, VERMILLION, GREY, ORANGE, GREEN = "#0072B2", "#D55E00", "#666666", "#E69F00", "#009E73"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})


def main() -> None:
    ratios = json.loads((DOCS / "line_depth_ratios.json").read_text())
    baker = json.loads((DOCS / "baker_telluric_ratios.json").read_text())
    out: dict = {"generated_by": "paper/figures/fig_line_strengths.py"}

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    (ax_am, ax_iag), (ax_x, ax_held) = axes

    # (a) 1983 pair, same day, two air masses.
    test = ratios["airmass_test"]
    high, low = ratios["ratio_and_peak_tau"][test["high"]], ratios["ratio_and_peak_tau"][test["low"]]
    shared = sorted(set(high) & set(low), key=int)
    x = np.array([low[k][0] for k in shared])
    y = np.array([high[k][0] for k in shared])
    ax_am.scatter(x, y, s=3, color=BLUE, alpha=0.35, lw=0)
    line = np.array([0.6, 1.4])
    slope = test["tls_slope_high_on_low"]
    ax_am.plot(line, 1 + slope * (line - 1), color=BLUE, lw=1.2,
               label=f"fitted slope {slope:.2f}")
    ax_am.plot(line, line, color=GREY, lw=0.8, ls="--", label="strength error: 1")
    expect = test["solar_model_expects"]
    ax_am.plot(line, 1 + expect * (line - 1), color=VERMILLION, lw=0.9, ls=":",
               label=f"solar residue: {expect:.2f}")
    ax_am.set_xlim(0.7, 1.3)
    ax_am.set_ylim(0.7, 1.3)
    ax_am.set_aspect("equal")
    ax_am.set_xlabel("observed/model $\\tau$, 1983 file 3 ($X = 3.09$)")
    ax_am.set_ylabel("observed/model $\\tau$, 1983 file 2 ($X = 5.37$)")
    ax_am.set_title(f"(a) same day, two air masses ({len(shared):,} features)", loc="left")
    ax_am.legend(loc="upper left", frameon=False)
    out["a"] = {"features": len(shared), "slope": slope, "solar_model_expects": expect}

    # (b) IAG (Baker et al. 2020) against Kitt Peak.
    # As analyse_baker_telluric.py: measured by at least two Kitt Peak fits, none an outlier.
    pairs = [(np.mean(list(f["solar"].values())), f["ratio"]) for f in baker["features"]
             if len(f.get("solar") or {}) >= 2 and all(abs(v - 1) < 0.5 for v in f["solar"].values())]
    kp, iag = np.array(pairs).T
    stats = baker["solar_fits"]
    ax_iag.scatter(kp, iag, s=3, color=GREEN, alpha=0.35, lw=0)
    ax_iag.plot(line, line, color=GREY, lw=0.8, ls="--")
    ax_iag.set_xlim(0.7, 1.3)
    ax_iag.set_ylim(0.7, 1.3)
    ax_iag.set_aspect("equal")
    ax_iag.set_xlabel("observed/model $\\tau$, mean of Kitt Peak fits")
    ax_iag.set_ylabel("observed/model $\\tau$, mean of 53 IAG spectra")
    ax_iag.set_title(f"(b) IAG against Kitt Peak ({stats['features']:,} features)", loc="left")
    ax_iag.text(0.04, 0.96, f"$r = {stats['correlation']:.2f}$\n"
                f"same sign beyond 8%: {stats['same_sign_over_8pct']} of {stats['features_over_8pct']}",
                transform=ax_iag.transAxes, va="top", fontsize=7)
    out["b"] = {"features_plotted": int(kp.size), **stats}

    # (c) per-feature 1/X slope against mean ratio - 1, unsaturated features.
    rows = list(csv.DictReader((DOCS / "baker_line_corrections.csv").open()))
    with np.load(PER_SPECTRUM, allow_pickle=False) as data:
        airmass = dict(zip(data["spectrum"].tolist(), data["airmass"].tolist()))
    mean_inverse = float(np.mean([1.0 / x for x in airmass.values()]))
    good = [r for r in rows if r["airmass_slope"] and r["airmass_error"] and r["saturated"] == "0"]
    q = np.array([float(r["baker_ratio"]) - 1 for r in good])
    b = np.array([float(r["airmass_slope"]) for r in good])
    e = np.array([float(r["airmass_error"]) for r in good])
    fixed = np.array([r["verdict"] == "fixed part" for r in good])
    fit = float(np.sum(q * b / e**2) / np.sum(q**2 / e**2))
    unweighted = float(np.sum(q * b) / np.sum(q**2))
    ax_x.scatter(q[~fixed], b[~fixed], s=3, color=GREY, alpha=0.4, lw=0)
    ax_x.scatter(q[fixed], b[fixed], s=12, color=VERMILLION, lw=0, label=f"beyond 3$\\sigma$ ({fixed.sum()})")
    span = np.array([-0.25, 0.25])
    ax_x.plot(span, span / mean_inverse, color=VERMILLION, lw=0.9, ls=":",
              label=f"fixed residue: $\\approx${1 / mean_inverse:.1f}")
    ax_x.plot(span, 0 * span, color=GREY, lw=0.8, ls="--", label="strength error: 0")
    ax_x.plot(span, fit * span, color=BLUE, lw=1.2, label=f"fitted: {fit:.2f} (weighted), {unweighted:.2f}")
    ax_x.set_xlim(*span)
    ax_x.set_ylim(-0.3, 0.3)
    ax_x.set_xlabel("mean observed/model $\\tau$ $-$ 1, IAG spectra")
    ax_x.set_ylabel("slope of the ratio against 1 / air mass")
    ax_x.set_title(f"(c) air mass within the IAG spectra ({q.size:,} features)", loc="left")
    ax_x.legend(loc="upper left", frameon=False, fontsize=6.5)
    out["c"] = {"features": int(q.size), "flagged_fixed": int(fixed.sum()), "mean_inverse_airmass": mean_inverse,
                "fixed_residue_expects": 1 / mean_inverse, "weighted_fit": fit, "unweighted_fit": unweighted,
                "pull_rms": float(np.sqrt(np.mean((b / e) ** 2))),
                "fraction_over_3_sigma": float(np.mean(np.abs(b / e) > 3))}

    # (d) held-out Wallace 2011: AER against the table built without Wallace.
    before, after = [], []
    out["d"] = {}
    for region in (1, 2):
        report = json.loads((DOCS / f"wallace2011_strength_heldout_reg{region}_all.json").read_text())
        for page in report["pages"].values():
            t = page.get("telluric")
            if t and t.get("w100") is not None and t.get("detrended") is not None:
                before.append(t["w100"])
                after.append(t["detrended"])
        out["d"][f"region_{region}"] = report["summary"]["telluric"]
    before, after = np.array(before), np.array(after)
    flatter = int(np.sum(after < before))
    ax_held.scatter(before, after, s=8, color=ORANGE, alpha=0.8, lw=0)
    top = 1.05 * max(before.max(), after.max())
    ax_held.plot([0, top], [0, top], color=GREY, lw=0.8, ls="--")
    ax_held.set_xlim(0, top)
    ax_held.set_ylim(0, top)
    ax_held.set_aspect("equal")
    ax_held.set_xlabel("flatness with AER strengths (%)")
    ax_held.set_ylabel("flatness with held-out table (%)")
    ax_held.set_title(f"(d) held out: Wallace 2011 ({before.size} windows)", loc="left")
    medians = [out["d"][f"region_{k}"]["median_percent"] for k in (1, 2)]
    ax_held.text(0.04, 0.96, f"flatter in {flatter} of {before.size}\nmedian, region 1: "
                 f"{medians[0]['w100']:.2f}% $\\rightarrow$ {medians[0]['detrended']:.2f}%\n"
                 f"median, region 2: {medians[1]['w100']:.2f}% $\\rightarrow$ {medians[1]['detrended']:.2f}%",
                 transform=ax_held.transAxes, va="top", fontsize=7)
    out["d"].update(windows=int(before.size), flatter=flatter, median_before=float(np.median(before)),
                    median_after=float(np.median(after)))

    fig.tight_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_line_strengths.{suffix}", dpi=200)
    (OUTPUT / "fig_line_strengths.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
