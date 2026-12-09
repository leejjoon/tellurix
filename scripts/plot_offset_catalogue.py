#!/usr/bin/env python
"""Four panels of the H2O offset catalogue (scripts/build_offset_catalogue.py).

(a) The air-shift error each Kitt Peak offset implies, against wavenumber, with the
    range HITRAN's shift code 3 allows. (b) The position error each implies, by the
    strongest line's HITRAN2024 position code, against the largest error that code
    allows. (c) ESPRESSO (Paranal) against Kitt Peak, with what a position error (slope
    1) and a shift error (the median P_eff ratio) predict. (d) The offsets against
    ATM24 - HITRAN2024 air shift at each feature's P_eff. Blended features
    (``blended``) are drawn apart in (a) and left out of (b)-(d).

    UV_CACHE_DIR=.uv-cache uv run python scripts/plot_offset_catalogue.py \\
        --catalogue docs/h2o_offset_catalogue.ecsv --output docs/h2o_offset_catalogue.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

C_MS = 299792458.0
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SERIES, FLAGGED = "#2a78d6", "#eb6834"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.table import Table

    t = Table.read(args.catalogue)
    blended = np.asarray(t["blended"], bool)
    clean = ~blended
    nu = np.asarray(t["nu"], float)
    offset = np.asarray(t["offset_ms"], float)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # (a) implied air-shift error.
    ax = axes[0, 0]
    d = np.asarray(t["implied_delta_air_error"], float)
    ax.axhspan(-0.01, 0.01, color=GRID, alpha=0.5, lw=0, label="HITRAN shift code 3 (< 0.01)")
    ax.scatter(nu[clean], d[clean], s=8, color=SERIES, lw=0, alpha=0.7, label=f"features ({clean.sum()})")
    ax.scatter(nu[blended], d[blended], s=14, color=FLAGGED, marker="x", lw=0.8,
               label=f"blended ({blended.sum()})")
    ax.set_ylim(-0.03, 0.047)
    ax.set_xlabel("wavenumber (cm$^{-1}$)")
    ax.set_ylabel(r"implied $\delta_{air}$ error (cm$^{-1}$ atm$^{-1}$)")
    ax.set_title("(a) offset / ($P_{eff}$ c / $\\nu$), Kitt Peak", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, handletextpad=0.3, columnspacing=1.0)

    # (b) implied position error by HITRAN2024 position code.
    ax = axes[0, 1]
    code = np.asarray(t["hitran_position_code"], int)
    position = np.abs(np.asarray(t["implied_position_error"], float))
    codes = [c for c in sorted(set(code[clean])) if c >= 2 and np.sum(clean & (code == c)) >= 5]
    for x, c in enumerate(codes):
        values = position[clean & (code == c)]
        jitter = np.random.default_rng(c).uniform(-0.25, 0.25, values.size)
        ax.scatter(x + jitter, values, s=6, color=SERIES, lw=0, alpha=0.5)
        ax.plot([x - 0.35, x + 0.35], [np.median(values)] * 2, color=INK, lw=2)
        ax.plot([x - 0.4, x + 0.4], [10.0 ** (1 - c)] * 2, color=FLAGGED, lw=2, ls="--")
        ax.text(x, 0.03, f"n={values.size}", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_yscale("log")
    ax.set_ylim(3e-7, 0.1)
    ax.set_xticks(range(len(codes)), [str(c) for c in codes])
    ax.set_xlabel("HITRAN2024 position code of the strongest line")
    ax.set_ylabel("|implied position error| (cm$^{-1}$)")
    ax.set_title("(b) offset / (c / $\\nu$): median (black), code limit (dashed)", loc="left", color=INK)

    # (c) ESPRESSO against Kitt Peak.
    ax = axes[1, 0]
    e = np.asarray(t["espresso_ms"], float)
    m = clean & np.isfinite(e)
    ratio = np.median(np.asarray(t["espresso_p_eff_atm"], float)[m] / np.asarray(t["p_eff_atm"], float)[m])
    ax.scatter(offset[m], e[m], s=12, color=SERIES, lw=0, alpha=0.8, label=f"features ({m.sum()})")
    span = np.array([-300, 300])
    ax.plot(span, span, color=INK, lw=1, label="position error: slope 1")
    ax.plot(span, ratio * span, color=FLAGGED, lw=1, ls="--", label=f"shift error: slope {ratio:.2f}")
    r = np.corrcoef(offset[m], e[m])[0, 1]
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_xlabel("Kitt Peak offset (m/s)")
    ax.set_ylabel("ESPRESSO offset, Paranal (m/s)")
    ax.set_title(f"(c) Paranal against Kitt Peak (r {r:.2f})", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # (d) ATM24 - HITRAN2024 shifts at P_eff.
    ax = axes[1, 1]
    a = np.asarray(t["atm24_minus_hitran2024_delta_air"], float)
    m = clean & np.isfinite(a) & (a != 0.0)
    x = a[m] * np.asarray(t["p_eff_atm"], float)[m] * C_MS / nu[m]
    y = offset[m]
    slope = float(x @ y / (x @ x))
    ax.scatter(x, y, s=8, color=SERIES, lw=0, alpha=0.6, label=f"features ({m.sum()})")
    span = np.array([-400, 400])
    ax.plot(span, span, color=INK, lw=1, label="slope 1")
    ax.plot(span, slope * span, color=FLAGGED, lw=1, ls="--", label=f"fit: slope {slope:.2f}")
    ax.set_xlim(*span)
    ax.set_ylim(-500, 500)
    ax.set_xlabel(r"($\delta_{ATM24} - \delta_{HITRAN2024}$) $P_{eff}$ c / $\nu$ (m/s)")
    ax.set_ylabel("Kitt Peak offset (m/s)")
    ax.set_title(f"(d) ATM24's shift changes (r {np.corrcoef(x, y)[0, 1]:.2f})", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes.flat:
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
