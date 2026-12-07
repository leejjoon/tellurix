#!/usr/bin/env python
"""Example features before and after the held-out position-table refit of Wallace 2011.

Four columns: the 13947.2 cm-1 feature (the antisymmetric residual of Paper I's strength
figure), then the most improved, median and most worsened of the deep features
(minimum model transmission 0.15-0.9) whose table shift is at least ``--min-shift-ms``,
ranked by the change in rms of observed - model within 0.06 cm-1 (the grey band).
Telluric transmission is observed and model each divided by the fit's solar model.

    UV_CACHE_DIR=.uv-cache uv run python scripts/plot_position_refit_examples.py \\
        --before data/corrected/solar/step3_iter1 \\
        --after data/corrected/solar/wallace2011_position_heldout \\
        --features data/line_offset/held_out_wallace.npz \\
        --output docs/line_position_refit_examples.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from measure_line_offsets import AER, C, LOCAL_CM1, SOLAR_CLEAN, load  # noqa: E402

FEATURE_13947 = 13947.2


def rank(before: Path, after: Path, centres, table, min_shift_ms: float):
    rows = []
    for path in sorted(after.glob("wallace2011_reg[12]_*.npz")):
        if not (before / path.name).exists():
            continue
        a, b = load(before / path.name), load(path)
        nu = a["nu"]
        pixels = a["mask"] & b["mask"] & (a["solar"] > SOLAR_CLEAN)
        observed, t0, t1 = a["observed"] / a["solar"], a["model"] / a["solar"], b["model"] / b["solar"]
        for k, shift in table.items():
            c = centres[k]
            if not nu[0] + 0.3 < c < nu[-1] - 0.3 or abs(shift) < min_shift_ms:
                continue
            sel = pixels & (np.abs(nu - c) < LOCAL_CM1)
            if sel.sum() < 4 or not 0.15 <= t0[sel].min() <= 0.9:
                continue
            r0, r1 = (np.sqrt(np.mean((observed - t)[sel] ** 2)) for t in (t0, t1))
            rows.append(dict(gain=r0 - r1, page=path.name, feature=k, nu=c, shift=shift))
    return sorted(rows, key=lambda r: r["gain"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--column", default="shrunk_ms")
    parser.add_argument("--min-shift-ms", type=float, default=80.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from tellurix_fts.line_depth import cluster_features, read_feature_lines

    centres = np.array([c["nu"] for c in cluster_features(read_feature_lines(AER))])
    with np.load(args.features) as data:
        table = dict(zip(data["feature"].tolist(), data[args.column].tolist()))
    rows = rank(args.before, args.after, centres, table, args.min_shift_ms)
    k13947 = min(table, key=lambda k: abs(centres[k] - FEATURE_13947))
    # The page that holds it with margin, in both runs.
    page13947 = next(path.name for path in sorted(args.after.glob("wallace2011_reg2_*.npz"))
                     if (args.before / path.name).exists()
                     and load(path)["nu"][0] + 0.3 < FEATURE_13947 < load(path)["nu"][-1] - 0.3)
    cases = [(f"{centres[k13947]:.2f}, Paper I's antisymmetric residual", page13947, centres[k13947], table[k13947])]
    for label, r in (("most improved", rows[0]), ("median", rows[len(rows) // 2]), ("most worsened", rows[-1])):
        cases.append((f"{r['nu']:.2f}, {label}", r["page"], r["nu"], r["shift"]))

    fig, ax = plt.subplots(2, 4, figsize=(16, 6.5), sharex="col", gridspec_kw=dict(height_ratios=[2, 1]))
    for j, (title, page, c, shift) in enumerate(cases):
        a, b = load(args.before / page), load(args.after / page)
        nu = a["nu"]
        w = np.abs(nu - c) < 0.35
        observed, t0, t1 = a["observed"] / a["solar"], a["model"] / a["solar"], b["model"] / b["solar"]
        ok = a["mask"] & b["mask"]
        x = nu[w] - c
        ax[0, j].plot(x[ok[w]], observed[w][ok[w]], "k.", ms=2.5, label="observed / solar model")
        ax[0, j].plot(x, t0[w], color="tab:red", lw=1.2, label="before (line-list positions)")
        ax[0, j].plot(x, t1[w], color="tab:blue", lw=1.2, label="after (with position table)")
        ax[0, j].set_title(f"{title}\ntable shift {shift:+.0f} m/s = {1e3 * shift / C * c:+.1f} mK", fontsize=10)
        sel = ok & (np.abs(nu - c) < LOCAL_CM1) & (a["solar"] > SOLAR_CLEAN)
        r0, r1 = (100 * np.sqrt(np.mean((observed - t)[sel] ** 2)) for t in (t0, t1))
        ax[1, j].plot(x[ok[w]], 100 * (observed - t0)[w][ok[w]], color="tab:red", lw=1, label=f"before, rms {r0:.2f}%")
        ax[1, j].plot(x[ok[w]], 100 * (observed - t1)[w][ok[w]], color="tab:blue", lw=1, label=f"after, rms {r1:.2f}%")
        ax[1, j].axhline(0, color="gray", lw=0.5)
        ax[1, j].axvspan(-LOCAL_CM1, LOCAL_CM1, color="0.92", zorder=0)
        ax[1, j].legend(fontsize=8, loc="lower left")
        ax[1, j].set_xlabel(f"wavenumber - {c:.2f} (cm$^{{-1}}$)")
    ax[0, 0].set_ylabel("telluric transmission")
    ax[1, 0].set_ylabel("residual (%)")
    ax[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Wallace 2011 (held out from the position table): production fit vs refit with the H$_2$O "
                 f"position table; rms over the grey band; deep features, |table shift| >= {args.min_shift_ms:.0f} m/s",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output, dpi=130)
    print(f"{args.output}: {len(rows)} ranked features, {sum(r['gain'] > 0 for r in rows)} improved")


if __name__ == "__main__":
    main()
