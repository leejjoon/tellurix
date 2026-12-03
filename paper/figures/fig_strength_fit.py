#!/usr/bin/env python
"""Paper figure: a solar telluric fit with AER's line strengths and with corrected ones.

Wallace et al. (2011) region 2, held out: the corrected fit uses the table built
from the 1983 pair and niratl alone (``held_out_wallace_detrended.npz``; no
Wallace, no IAG), so no factor in it was measured on this spectrum. Both fits are
the full tellurix fit of the 30 cm-1 page (H2O column, velocity, line-spread width
and continuum refitted), and differ only in the table.

(a) Observed spectrum and the two models over 13939.5-13948.5 cm-1. The window is
    chosen by rule: the only 4 cm-1 span in regions 1-2 holding three or more
    features that both the held-out and the shipped table (``step3_iter1``) change
    by more than 8% (within 0.03 of each other), solar-clean (solar model above 0.99
    of its continuum) and of model depth 0.1-0.85; widened to take in the next such
    feature (13947.0 cm-1), which the correction barely helps.
(b) Residuals, observed - model.
(c) Every such feature in regions 1-2 (factor changed by more than 5%; the depth
    and solar cuts of (a); 1 cm-1 page edges left out, each feature counted once):
    the fractional depth error, sum(model - observed) / sum(solar x continuum -
    model) over the feature's pixels (positive: observed deeper), against the
    held-out factor - 1, before and after.

Inputs, all git-ignored: the AER fits in
``data/corrected/superseded_pre_strength_table/solar/wallace2011`` (the baseline of
``docs/wallace2011_strength_heldout_reg*_all.json``), the held-out fits in
``data/corrected/solar/wallace2011_strength_detrended``, the shipped-table fits in
``data/corrected/solar/step3_iter1`` (in sample: reported in the ``.json`` only) and
``data/line_strength/held_out_wallace_detrended.npz``. The numbers go to the output
``.json``.

    UV_CACHE_DIR=.uv-cache uv run python paper/figures/fig_strength_fit.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "paper/figures/output"
FITS = {
    "aer": ROOT / "data/corrected/superseded_pre_strength_table/solar/wallace2011",
    "held_out": ROOT / "data/corrected/solar/wallace2011_strength_detrended",
    "shipped": ROOT / "data/corrected/solar/step3_iter1",
}
HELD_OUT = ROOT / "data/line_strength/held_out_wallace_detrended.npz"
SHIPPED = ROOT / "packages/tellurix/src/tellurix/line_strength_tables/step3_iter1.npz"
PAGE = "wallace2011_reg2_13930.npz"
WINDOW = (13939.5, 13948.5)
EXAMPLES = (13941.44, 13943.00, 13944.98, 13947.01)

BLACK, BLUE, VERMILLION, GREY = "#222222", "#0072B2", "#D55E00", "#888888"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})


def features(path: Path) -> list[tuple[float, float, float]]:
    """Table lines grouped as features: within 0.1 cm-1 of each other with one factor."""
    with np.load(path, allow_pickle=False) as table:
        order = np.argsort(table["wavenumber_cm1"])
        nu, factor = table["wavenumber_cm1"][order], table["factor"][order]
    grouped: list[list[float]] = []
    for n, f in zip(nu, factor):
        if grouped and n - grouped[-1][1] < 0.1 and f == grouped[-1][2]:
            grouped[-1][1] = n
        else:
            grouped.append([n, n, f])
    return [(float(lo), float(hi), float(f)) for lo, hi, f in grouped]


def depth_error(fit, pixels) -> float:
    """sum(model - observed) / sum(solar x continuum - model): positive if observed deeper."""
    solar = fit["continuum"][pixels] * fit["stellar_only_pixels"][pixels]
    return float(-np.sum(fit["residual"][pixels]) / np.sum(solar - fit["model_flux"][pixels]))


def feature_pixels(fit, lo, hi):
    w = fit["wavenumber_cm1"]
    return fit["mask"] & (w > lo - 0.05) & (w < hi + 0.05)


def population(held_out):
    """Depth error before and after, every corrected feature of regions 1-2, once each."""
    rows, seen = [], set()
    for path in sorted(FITS["aer"].glob("wallace2011_reg[12]_*.npz")):
        other = FITS["held_out"] / path.name
        if not other.exists():
            continue
        with np.load(path) as a_file, np.load(other) as b_file:
            a, b = dict(a_file), dict(b_file)
        w = a["wavenumber_cm1"]
        assert np.array_equal(w, b["wavenumber_cm1"])
        for lo, hi, f in held_out:
            centre = 0.5 * (lo + hi)
            if abs(f - 1) <= 0.05 or centre < w.min() + 1 or centre > w.max() - 1:
                continue
            if round(centre, 3) in seen:
                continue
            pixels = feature_pixels(a, lo, hi) & b["mask"]
            if pixels.sum() < 5 or a["stellar_only_pixels"][pixels].min() < 0.99:
                continue
            depth = 1 - (a["model_flux"][pixels] / (a["continuum"][pixels]
                                                    * a["stellar_only_pixels"][pixels])).min()
            if not 0.1 <= depth <= 0.85:
                continue
            seen.add(round(centre, 3))
            rows.append((centre, f, depth_error(a, pixels), depth_error(b, pixels)))
    return np.array(rows)


def main() -> None:
    held_out = features(HELD_OUT)
    shipped = features(SHIPPED)
    fits = {}
    for key, directory in FITS.items():
        with np.load(directory / PAGE) as data:
            fits[key] = dict(data)
    out: dict = {"generated_by": "paper/figures/fig_strength_fit.py", "page": PAGE,
                 "window_cm1": list(WINDOW)}
    summaries = {}
    for key, directory in FITS.items():
        summary = json.loads((directory / "wallace2011_reg2_summary.json").read_text())
        page = next(r for r in summary["results"] if r["npz"] == PAGE)
        summaries[key] = {"table": summary["physics"].get("line_strength_table"),
                          "h2o_column_scale": page["parameters"]["H2O"],
                          "lsf_sigma_kms": page["parameters"]["lsf_sigma_kms"],
                          "reduced_chi2": page["reduced_chi2"]}
    out["fits"] = summaries

    fig = plt.figure(figsize=(7.0, 3.9))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.7, 1.0), height_ratios=(2.2, 1.0),
                            hspace=0.08, wspace=0.32)
    ax_spec = fig.add_subplot(grid[0, 0])
    ax_res = fig.add_subplot(grid[1, 0], sharex=ax_spec)
    ax_pop = fig.add_subplot(grid[:, 1])

    a, b = fits["aer"], fits["held_out"]
    w = a["wavenumber_cm1"]
    show = (w >= WINDOW[0]) & (w <= WINDOW[1])
    masked = np.where(a["mask"] & b["mask"], 1.0, np.nan)
    ax_spec.plot(w[show], (a["flux"] * masked)[show], color=BLACK, lw=1.4, label="observed")
    ax_spec.plot(w[show], (a["model_flux"] * masked)[show], color=VERMILLION, lw=0.9,
                 label="model, AER strengths")
    ax_spec.plot(w[show], (b["model_flux"] * masked)[show], color=BLUE, lw=0.9, ls="--",
                 label="model, held-out table")
    ax_res.axhline(0, color=GREY, lw=0.6)
    ax_res.plot(w[show], (a["residual"] * masked)[show], color=VERMILLION, lw=0.9)
    ax_res.plot(w[show], (b["residual"] * masked)[show], color=BLUE, lw=0.9, ls="--")

    examples = []
    for centre in EXAMPLES:
        lo, hi, f = min(held_out, key=lambda x: abs(0.5 * (x[0] + x[1]) - centre))
        s_lo, s_hi, s_f = min(shipped, key=lambda x: abs(0.5 * (x[0] + x[1]) - centre))
        pixels = feature_pixels(a, lo, hi) & b["mask"]
        row = {"centre_cm1": round(0.5 * (lo + hi), 3), "held_out_factor": round(f, 3),
               "shipped_factor": round(s_f, 3),
               "depth_error": {key: round(depth_error(fit, pixels), 3) for key, fit in fits.items()}}
        examples.append(row)
        ax_spec.annotate(f"$\\times${f:.2f}", (0.5 * (lo + hi), 1.005), ha="center", va="bottom",
                         fontsize=7, color=BLUE)
        ax_spec.axvline(0.5 * (lo + hi), color=BLUE, lw=0.4, alpha=0.4, zorder=0)
        ax_res.axvline(0.5 * (lo + hi), color=BLUE, lw=0.4, alpha=0.4, zorder=0)
    out["examples"] = examples
    span = show & a["mask"] & b["mask"]
    out["window_residual_rms"] = {key: float(np.sqrt(np.mean(fit["residual"][span] ** 2)))
                                  for key, fit in fits.items()}

    ax_spec.set_ylim(None, 1.06)
    ax_spec.set_ylabel("normalised flux")
    ax_spec.set_title("(a) Wallace 2011, held out", loc="left")
    ax_spec.legend(loc="lower left", frameon=False, ncols=1)
    plt.setp(ax_spec.get_xticklabels(), visible=False)
    ax_res.set_ylabel("observed $-$ model")
    ax_res.set_xlabel("wavenumber (cm$^{-1}$)")
    ax_res.set_xlim(*WINDOW)
    ax_res.ticklabel_format(axis="x", useOffset=False)
    ax_res.set_title("(b)", loc="left", y=0.78, x=0.01)

    rows = population(held_out)
    factor, before, after = rows[:, 1] - 1, rows[:, 2], rows[:, 3]
    better = int(np.sum(np.abs(after) < np.abs(before)))
    ax_pop.axhline(0, color=GREY, lw=0.6)
    ax_pop.scatter(factor, before, s=5, color=VERMILLION, alpha=0.6, lw=0, label="AER strengths")
    ax_pop.scatter(factor, after, s=5, color=BLUE, alpha=0.6, lw=0, label="held-out table")
    ax_pop.set_xlabel("held-out factor $-$ 1")
    ax_pop.set_ylabel("fractional depth error (observed deeper $>0$)")
    ax_pop.set_title(f"(c) features changed by >5% ({len(rows)})", loc="left")
    ax_pop.legend(loc="upper left", frameon=False, markerscale=2)
    ax_pop.text(0.97, 0.03, f"smaller with the table: {better} of {len(rows)}\n"
                f"median $|$error$|$: {np.median(np.abs(before)):.1%} $\\rightarrow$ "
                f"{np.median(np.abs(after)):.1%}",
                transform=ax_pop.transAxes, ha="right", va="bottom", fontsize=7)
    out["c"] = {"features": int(len(rows)), "smaller_after": better,
                "median_abs_before": float(np.median(np.abs(before))),
                "median_abs_after": float(np.median(np.abs(after))),
                "rms_before": float(np.sqrt(np.mean(before**2))),
                "rms_after": float(np.sqrt(np.mean(after**2))),
                "correlation_before_with_factor": float(np.corrcoef(before, factor)[0, 1]),
                "slope_before_on_factor": float(np.sum(before * factor) / np.sum(factor**2)),
                "slope_after_on_factor": float(np.sum(after * factor) / np.sum(factor**2))}

    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.12)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_strength_fit.{suffix}", dpi=200)
    (OUTPUT / "fig_strength_fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
