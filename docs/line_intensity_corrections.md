# Per-line intensity corrections from the solar fits -- future work

Status: **proposed, not started** (2026-10-20); tested without our solar model the same day (Baker et al. 2020, below). Measured on CPU from existing runs; no
code in the forward model yet. Report: `docs/line_depth_ratios.json`, written by
`scripts/measure_line_depth_ratios.py` (command in its docstring, ~5 min on CPU).

## Where this came from

Reviewing Wallace 2011 region 1, window 10510 (`wallace2011.html`), the corrected spectrum
spikes either side of the H2O feature at 10511.5 cm-1. The model is too deep there: core
0.04 of continuum against 0.09 observed, flanks 0.05-0.07 too deep, the observed optical
depth 0.82 of the model's. The minima coincide (10511.514), so it is not a shift. The same
feature is too deep in the June 1983 pair too: 0.80 in `_2` (X 5.37), 0.81 in `_3` (X 3.09).
Those are other dates, seasons, air masses and profiles, so the cause is the line list. The
feature is a blend:

| cm-1 | band | S | E'' | gamma_air |
|---|---|---|---|---|
| 10511.503 | 300 | 2.5e-24 | 222 | 0.096 |
| 10511.541 | 300 | 1.16e-23 | 300 | 0.085 |
| 10511.545 | 121 | 3.1e-24 | 886 | 0.053 |

AER v3.9 and HITRAN agree on all three intensities. Which line is wrong cannot be told from
these spectra.

It is not systematic. Over 664 isolated H2O lines in region 1, the median observed/model
optical depth is 1.00 at every depth from tau 0.2 to 4, and 1.00 in every E'' bin. There is
no curve-of-growth trend, so the x1.00 width scale and the temperature profile are not the
cause.

## What the four fits show

The fits measured are:

- `wallace`: Wallace 2011 regions 1-2, the x1.00 runs, promoted 2026-10-20 to `data/corrected/solar/wallace2011/`;
- `j83_2` and `j83_3`: the June 1983 pair, x1.06;
- `niratl`: x1.11.

The feature list has 3149 entries: AER H2O and O2 lines clustered within 0.08 cm-1, with
strongest-line S at least 3e-25.

**The ratios repeat.** The correlation of (ratio - 1) between fits is 0.83-0.88 between
Wallace (Oct 1989) and the 1983 pair, 0.92 within the pair, and 0.82-0.85 between niratl and
the rest. The rms per fit is 4-6%.

**The same-day air-mass test says line list, not Sun.** For `_2` against `_3`, the
total-least-squares slope is 0.96. A line-list error gives 1. A solar-model error under a
telluric line gives 3.09/5.37 = 0.57, because its optical depth does not grow with air mass.

**The held-out test is predicting each fit's ratios from the mean of the other three:**

| held out | rms (ratio - 1) | features > 8% off, their rms |
|---|---|---|
| wallace | 5.3% -> 2.7% | 147: 14.3% -> 4.1% |
| j83_2 | 5.8% -> 2.6% | 212: 13.1% -> 4.9% |
| j83_3 | 5.9% -> 2.2% | 238: 13.5% -> 3.9% |
| niratl | 5.3% -> 2.7% | 119: 13.4% -> 4.8% |

From the 1983 pair alone, Wallace goes from 5.5% to 2.9%.

**Consistent outliers.** Of the 1573 features measured in three or more fits, 640 are off by
more than 3% at more than 3 sigma, 375 by more than 5%, and 93 by more than 10%. The largest
are about 30%: for example, 13941.44 is 1.31 +- 0.004, 12321.65 is 0.73 +- 0.01, and
10628.26 is 1.29.

**The temperature profile barely matters.** Wallace minus `_3` is +0.1% at E'' < 300,
-0.6% at 300-700, and -1.4% at 700-1500. One table can serve all the dates.

**Coverage.** 703 features are measured in no fit, and 459 in only one. A feature is not
measured when it sits under a solar line or is saturated in every fit. 10511.5 is one of
these: the solar model is 0.91 under it, so the solar-clean cut drops it everywhere.

## A shortcut that does not answer the question

I also tried a pixel-space trial (scratch only, not committed). It rescaled each Wallace
window's model optical depth near every feature by the held-out factor, shrunk x0.86, and
rescored with `score_telluric_correction.py --relative-transmission`. The medians improved:

- authors' pixels: region 1 0.61% -> 0.57%, region 2 0.60% -> 0.55%;
- region 2 deep pixels: 2.02% -> 1.48%.

But the tail got worse: region 1 window 12010 went from 0.49% to 1.54%, and 11980 from
1.87% to 3.43%. No measured feature in either window disagrees with its factor. So the
damage is the shortcut's own. It applies a core-measured factor to the wings. It also
ignores the instrument convolution. And the four fits have different width scales
(x1.00, x1.06, x1.11). Treat these numbers as no evidence either way. Only a refit with
scaled intensities tells whether flatness improves.

## Line positions: O2 too, and neither list fixes them

Found 2026-10-20 reviewing Wallace 2011 region 2 window 15910 (the O2 gamma band, 628 nm),
where the corrected spectrum swings positive-negative across each O2 line. The window's
median offset is -4 m/s, so the wavenumber scale and the fitted velocity are right. What
is left is per-line. The method is the S-weighted centroid of 1 - observed/solar minus
that of 1 - model/solar, over +-6 pixels around each model minimum.

| line (cm-1) | Wallace (X 1.4) | June 1983 `_2` (X 5.37) | June 1983 `_3` (X 3.09) |
|---|---|---|---|
| 15914.2 | +17 | +20 | +38 |
| 15916.2 | +11 | +15 | +38 |
| 15918.2 | +10 | +21 | +41 |
| 15925.7 | -32 | -28 | -47 |
| 15927.8 | -40 | -35 | -32 |

The offsets are observed minus AER v3.9, in m/s. `_3` runs about 20 m/s high throughout,
because its own velocity differs. The pattern repeats over two dates and three air masses,
so it belongs to the line data, and it is +-20 m/s (+-0.001 cm-1).

Two candidates were tested in scratch, refitting windows 15910 (gamma), 14500 (B), 13060
and 13120 (A) with the x1.00 settings:

- **HITRAN2024's O2 positions** (HITRANonline, isotopologue ids 36-38, 12900-16000 cm-1,
  fetched 2026-10-20, 195 matched lines substituted). They differ from AER's by 0.5 mK rms
  in the A band, 1.0 in the B band and 2.9 in the gamma band. In the gamma band they are
  13-93 m/s bluer, increasingly so toward the head. Pressure shifts and intensities are
  identical to AER's.
  - HITRAN flattens the 15914-15919 offsets (to +1 to +10 m/s), but band-head lines stay
    30 m/s off, and the scatter about the mean only drops from 20 to 17 m/s.
  - Flatness, AER -> HITRAN, at T < 0.97 (authors' pixels) and deep pixels (T < 0.7):

    | window | T < 0.97 | deep |
    |---|---|---|
    | 15910 | 1.74 -> 1.67% | 1.05 -> 1.28% |
    | 14500 | 0.60 -> 0.61% | 2.36 -> 2.58% |
    | 13060 | 0.95 -> 0.95% | 3.34 -> 3.33% |
    | 13120 | 1.93 -> 1.96% | 1.78 -> 1.82% |

  - No gain. It is not the H2O pressure-shift story (§4q), where HITRAN helped everywhere.
- **AER's first-order O2 line coupling** (`--line-coupling`; `lncpl_lines` carries 182 O2
  lines in 12900-16000 cm-1). Coupling would make a line's shape asymmetric, which leaves
  this kind of S-shape. It was applied at 15910 and 14500 and changed nothing to four
  decimals, per-line offsets included. The A band was the same.

So positions are a per-line error neither list resolves, like the intensities above. They
can be measured the same way: centroid offsets per feature across the fits, with each
fit's mean removed. They would be carried as a position column beside the strength
multiplier (step 1 below), with the same held-out test. A position error is invisible
to the optical-depth ratio, which uses core sums, so it needs its own measurement.

### H2O positions: a held-out table (2026-12-06)

Prompted by the paper's held-out spectral-fit figure (Wallace 2011 page 13930), where the
13947.2 cm-1 blend leaves an S-shaped residual with either strength table. Its offset is
+190 to +233 m/s (about +0.009 cm-1) in Wallace, fluxatl, the IAG atlas and Baker's
spectra alike, while its neighbours on the page are within +-60 m/s, so it is the line
data, not the wavelength solution (each page fits a velocity and a stretch). AER v3.9 and
HITRAN2024 put the dominant line (13947.2623, S = 1.0e-23) at the same place to 0.5 mK and
give it delta_air = -0.040.

`scripts/measure_line_offsets.py` -> `docs/line_offsets_heldout.json` and
`data/line_offset/held_out_wallace.npz` (git-ignored) measures every feature of the
strength catalogue in every production fit (`tellurix_fts.line_depth`, shift-and-scale,
page median removed), builds a table from the 1983 pair and niratl only (as the held-out
strength table), and tests it on Wallace 2011, fluxatl, the IAG atlas and Baker. The
correction is emulated, not refitted: the model transmission near each tabled feature is
moved along a spline by the table's offset.

- Noise per fit 56 m/s (from the same-day pair), true scatter 76 m/s. The shrunk table
  multiplies each mean by var_true / (var_true + var_noise / n).
- **Isolated features only.** A feature is tabled when no other feature with half its
  S_max lies within 0.2 cm-1 (1975 of 2266). Crowded features' offsets repeat too
  (r = 0.65-0.74 held out), but moving one alone makes its residual worse, by +75 to +91%
  in summed squares for offsets above 100 m/s: a weak feature in a strong one's wing reads
  the neighbour's error as its own. Those need a joint fit of the lines.
- Held out, isolated, shrunk table:

  | | Wallace 2011 | fluxatl | IAG atlas | Baker (Goettingen) |
  |---|---|---|---|---|
  | features | 1303 | 1293 | 1473 | 1412 |
  | r, table vs measured | 0.84 | 0.76 | 0.78 | 0.64 |
  | median abs offset (m/s) | 28 -> 15 | 31 -> 17 | 41 -> 29 | 33 -> 21 |
  | local residual, sum of squares, offset 50-100 m/s | -14% | -16% | -15% | |
  | the same, offset > 100 m/s | -22% | -17% | -24% | |
  | pages better (page rms at T < 0.98) | 92/111 | 117/130 | 101/113 | |
  | median page rms | 0.672 -> 0.663% | 0.650 -> 0.636% | 0.731 -> 0.721% | |

- So the gain is real and transfers to another site and instrument, but it is local:
  about a fifth of the residual at the ~180 isolated features off by 100 m/s or more
  (0.005 cm-1 at 14000 cm-1), and 1-2% of a page's rms.
- **Position or pressure shift, not settled.** A delta_air error would be ~1.4x larger
  at Goettingen (0.2 km) than at Kitt Peak; the slope of the held-out offsets on the
  table is 0.96 (Wallace), 1.06 (IAG atlas), 0.90 (Baker), raw table. But fluxatl, also
  Kitt Peak, gives 0.74, so the instruments alone move it by 30%. No sign of the 1.4x.
- 13947.2 is tabled from one fit (raw +181, shrunk +117 m/s): the shrink under-corrects
  the lines with a single training measurement.
- **Refit, Wallace 2011 (held out).** `tellurix.line_position.LinePositionTable`
  (`--line-position-table`, off by default, SHA-256 in the run record) adds each line's
  shift to `nu_lines` at read time; `scripts/build_line_position_table.py` spreads a
  feature's shrunk offset over its member lines (3910 lines). Both Wallace regions refitted
  with production settings plus the table (`data/corrected/solar/wallace2011_position_heldout`,
  255 of 255 pages; region 2 needs `--v1 13450`: its data now start at 13460.0, and the
  default start rounds up to 13460, off production's page grid), compared with
  `step3_iter1` by `scripts/compare_line_position_refit.py` -> `docs/line_position_refit_wallace.json`.
  The run records differ only in the table.

  | | Wallace refit, both regions |
  |---|---|
  | pages with >= 20 telluric pixels | 178; 143 rms better, 127 chi^2 better |
  | median page rms at T < 0.98 | 0.672 -> 0.641% |
  | median per-page rms change | -2.0% region 1 (96 pages), 0.0% region 2 (82) |
  | median reduced chi^2 change | 0.0% |
  | local sum of squares, offset 0-50 / 50-100 / > 100 m/s | -9% / -27% / -26% |
  | re-measured offsets, 1299 features: rms | 77 -> 45 m/s |
  | the same, median abs | 28 -> 14 m/s |
  | slope of remaining offset on the table | 0.21 |

  The refit gains more than the emulation did at the features (-27% against -14% at
  50-100 m/s; the page sets differ, 178 against 111). Not yet explained; one candidate is
  that the page's velocity and stretch no longer bend to the line errors. The remaining offsets still lean toward the table (slope 0.20), as expected
  from the shrunk values. 13947.2 (region 2 page 13930, a single-page run with the
  same settings): residual rms 2.34 -> 1.49%.
- **Refit, IAG atlas (Goettingen, held out).** The production `--iag` command plus the
  table, 9400-17040 cm-1 (the table's range; 255 windows, 3 shards on one GPU,
  `data/corrected/solar/iag_position_heldout`), against `data/corrected/solar/iag`
  -> `docs/line_position_refit_iag.json`. The run records differ only in the table.

  | | Wallace 2011 | IAG atlas |
  |---|---|---|
  | pages compared | 178; 143 rms better | 196; 151 rms better |
  | median per-page rms change | -2.0% / 0.0% (regions 1 / 2) | -0.2% |
  | local sum of squares, offset 0-50 / 50-100 / > 100 m/s | -9% / -27% / -26% | -8% / -22% / -27% |
  | re-measured offsets: rms | 77 -> 45 m/s | 93 -> 60 m/s |
  | the same, median abs | 28 -> 14 m/s | 41 -> 28 m/s |
  | slope of remaining offset on the table | 0.21 | 0.40 |

  At the features the gain carries over to another site and instrument almost unchanged;
  page-wide it is small. More of the table's offset is left at Goettingen (slope 0.40
  against 0.21), which a pressure-shift share of the error would predict (delta_air
  scales with pressure, ~1.4x at 0.2 km), but the emulation's raw-table slopes (1.06
  IAG against 0.96 Wallace) did not show it, so it is not evidence either way yet.
- Next: a joint per-line fit for the crowded features; a table from all fits for
  production use.

### H2O positions at high altitude: an echelle pilot (2026-12-07)

A position error is the same at every site; a pressure-shift error scales with pressure.
The table was measured at Kitt Peak (~790 hPa), so a pressure-shift error predicts a slope
on the table of ~0.94 at Paranal (744 hPa) and ~0.78 at Maunakea (617 hPa); a position
error predicts the Kitt Peak slope at both. Archival echelle time series of line-free
stars give such sites (`scripts/survey_telluric_sequences.py` ->
`docs/telluric_sequence_survey.csv`: 864 sequences, 125 on stars with Teff >= 6800 K or
v sin i >= 60 km/s). Two nights were fitted:

- **Paranal, ESPRESSO, zeta Oph, 2024-06-10** (night 60471; UHR, R 190000; 516 frames).
  `scripts/prepare_espresso_sequence.py`: 8 groups of 20 consecutive frames, air mass
  1.03-2.88, 744 hPa, IWV 1.6-2.3 mm; each frame's S1D taken back from the barycentric
  to the observatory frame with its own BERV before co-adding; pixels one frame alone
  has wrong replaced by the group median. 6400-7900 A (12660-15600 cm-1).
- **Maunakea, SPIRou, WASP-33, 2024-09-22** (night 60575; 26 frames, 4 groups of 6,
  air mass 1.05-1.64, 617 hPa). `scripts/prepare_spirou_sequence.py`: APERO e.fits
  orders 0-11 (8700-10460 cm-1), observer frame, co-added pixel by pixel, divided by the
  blaze. KPF (KELT-9, Maunakea) was the first choice; KOA serves no level 1 products
  for those nights.

Both were fitted page by page (`scripts/run_echelle_fits.py` -> `fit_fts_batch.py
--echelle`: Gaussian LSF of free width, flat source, the ERA5 profile nearest each
group's mid-time, the production line-strength table). Known-answer checks: the fitted
telluric velocity is ~0 (+0.011 km/s ESPRESSO, -0.002 km/s SPIRou), and on the ESPRESSO
13930 page 13947.25 comes out at +201 m/s from the page median, the others within
+-28 m/s.

Offsets were then measured as for the held-out FTS sets (`scripts/measure_echelle_offsets.py`
-> `docs/echelle_position_offsets.json`), with windows widened to 0.12/0.25 cm-1 for
SPIRou's sampling. Resolution itself pulls a slope, so each site is set against a
control: the Kitt Peak spectrum j83_2 (air mass 5.37) degraded to the echelle's R and
sampling (`scripts/degrade_fts_to_echelle.py`, no noise added) and fitted the same way.
j83_2 is one of the table's training fits, so the control's slopes on the table are not
held-out ones; what it gives is the cost of resolution (control against native j83_2).

| | ESPRESSO, Paranal | SPIRou, Maunakea |
|---|---|---|
| groups; per-feature scatter between groups | 8; 6.7 m/s | 4; 38 m/s |
| tabled features; r with the table | 132; 0.88 | 218; 0.08 |
| slope on the raw table (68%) | 0.88 (0.77-0.96) | 0.09 (-0.03-0.23) |
| slope on the shrunk table | 1.14 (1.01-1.25) | 0.13 |
| rms before -> after subtracting the table | 46 -> 23 m/s | 142 -> 186 m/s |
| control against native j83_2: r; a on b / 1/(b on a) / rms ratio | 0.90; 1.01 / 1.23 / 1.11 | 0.54; 0.84 / 2.88 / 1.56 |
| site against control: features; r | 129; 0.88 | 148; -0.02 |
| site against control: a on b / 1/(b on a) / rms ratio | 0.85 / 1.11 / 0.97 | -- |
| O2 features (null) | 15, rms 8 m/s | none measured |

- **Paranal reproduces the table** at another site and instrument: r 0.88, and
  subtracting the table halves the rms (46 -> 23 m/s); the groups agree to 7 m/s. ESPRESSO's
  resolution costs little (control against native: r 0.90).
- **Paranal cannot tell position from pressure shift.** The three estimates of the scale
  against the control (0.85, 1.11, 0.97) bracket both predictions, 0.94 and 1; the
  one-way slope alone (0.85) would have suggested otherwise. A 6% difference needs a
  scale known to a few per cent, which r 0.88 does not give, and the same-site FTS sets
  already differ by 0.2 (Wallace 0.96, fluxatl 0.74).
- **SPIRou does not measure the offsets.** Its offsets do not follow the table (r 0.08)
  nor the degraded Kitt Peak spectrum at the same resolution (r -0.02), though they
  repeat between groups. Two reasons, both measured:
  - *The method at this resolution:* even the noiseless degraded control follows native
    j83_2 only at r 0.54 (and native j83_2 measured with the wide windows follows its own
    narrow-window offsets at r 0.59 on the table): at R ~60k most features blend.
  - *The instrument:* a feature measured in two neighbouring orders of one group differs
    by 174 m/s rms, against 193 m/s rms in each (337 pairs, r 0.59), so most of the
    SPIRou offset is order-dependent -- extraction or wavelength solution, not sky.
    Restricting to features with large table offsets (|table| >= 100 m/s, 31) raises r
    with the table only to 0.34.
  Stellar lines (WASP-33 is a pulsating A star, v sin i ~90 km/s) are not tested.
- **What would decide it:** a high-pressure-contrast site at ESPRESSO-like resolution
  and order-independent calibration: KPF at Maunakea if KOA serves level 1 (0.78
  against 1 is a 22% difference, within reach at r ~0.9; 0.94 against 1 is not). The
  other side of Kitt Peak, Goettingen, at higher pressure, is the held-out IAG and
  Baker sets above.

Open: the ESPRESSO control holds no O2 features (pages 13110-13170 are fitted; not
looked into, possibly saturated at air mass 5.37).

### H2O positions against HITRAN2024 and its uncertainty codes (2026-12-07)

The fits take H2O positions from AER v3.9, which are HITRAN2020's (the file's header:
"SOURCE FILE FROM HITRAN 2020", no position changes listed), and air shifts from
HITRAN2024 (`--h2o-pressure-shift hitran`, the default). `scripts/compare_hitran2024_positions.py`
-> `docs/hitran2024_position_check.json` matches every AER line in the tabled features
to HITRAN2024 (isotopologue, position, lower-state energy; 1964 of 1975 features fully
matched) and asks two things.

- **Does HITRAN2024 move the lines where the offsets say?** No. Its moves over the
  tabled features are 15 m/s rms against offsets of 82 m/s rms; correlation 0.10, and
  subtracting the moves leaves the rms unchanged (81.5 -> 81.5 m/s). On the 562
  features moved by more than 10 m/s: r 0.20. ESPRESSO: r -0.02.
- **Are the offsets within HITRAN's stated position uncertainty?** HITRAN's codes for
  position and air shift are absolute, in cm-1 (hitran.org/docs/uncertainties: code 4
  is 1e-4 to 1e-3, code 5 is 1e-5 to 1e-4, code 3 is 1e-3 to 1e-2). The strongest line
  of 1362 tabled features has position code 4 and of 473 code 5; of 1528, air-shift code
  3. The part of the offset ESPRESSO shares with the table (sqrt of the mean product,
  free of either's own noise):

  | position code of the strongest line | features | r | shared offset rms | largest error the code allows |
  |---|---|---|---|---|
  | 4 | 73 | 0.90 | 49 m/s | 22 m/s |
  | 5 | 58 | 0.81 | 33 m/s | 2.2 m/s |

  The offsets do not shrink with a tighter position code (the shrunk table: 57 m/s rms
  for code 4, 70 for code 5), and on code-5 lines they are 15x what the code allows.
  An air-shift error within code 3 (up to 0.01 cm-1/atm, times the features' effective
  pressure, ~0.64 atm at Kitt Peak; "Each feature's effective pressure" below) allows up
  to ~130-140 m/s at these wavenumbers, so the offsets
  fit inside the stated shift uncertainty and not inside the stated position one. (The
  ESPRESSO control, j83_2, is one of the table's training fits, so its shared offset is
  not noise-free and is not used here.)

What this does and does not settle: the stated uncertainties favour the pressure shift
(or another pressure-dependent line-shape term) over the position, unless HITRAN's
position codes are optimistic by an order of magnitude for these lines. Not ruled out:
an error common to the model at a feature but neither position nor shift -- unlisted
weak lines in the blend, line mixing, or a line-shape asymmetry -- which ESPRESSO and
Kitt Peak would share.

What the HITRAN2024 paper says (Gordon et al. 2026, JQSRT 353, 109807, section 2.1.1,
read from the publisher's PDF):

- *Positions* are empirical: "In HITRAN2024, the CW2024 line positions and assignments
  were employed whenever possible, except for the 6600-7500 cm-1 region, where an updated
  version of W2024 [44] was used" -- W2024 being the new MARVEL analysis of measured
  transitions. HITRAN2020's positions were W2020's, but "a large percentage of the lines
  in HITRAN2020 that had line positions attributed to the W2020 MARVEL ... line list [36]
  deviated slightly from the line positions in the original W2020 work. This was fixed
  in the 2022 update." AER v3.9's H2O was downloaded in Nov 2021, before that update;
  the edition difference above (15 m/s rms, r 0.10 with the offsets) is that fix and the
  W2024 revision together, and neither tracks the offsets.
- *Air shifts* in the near-IR and visible are the weaker parameter: HITRAN2020's from the
  prediction routine of Vispoel et al. 2020 [33] "were found to have errors for certain
  bands (especially those that involved bending vibrations)", found from TCCON spectra;
  HITRAN2024's procedure "was more heavily based on the ATM24 line list [56]" (Toon
  2024), which combines HITRAN data "with ad hoc fixes that are designed to minimize
  residuals in atmospheric spectra", with "an improved prediction routine" above
  15 000 cm-1.

So the list's positions rest on measured energy levels, its near-IR shifts partly on
predictions and fits to atmospheric spectra -- consistent with the codes. A caution of
ours, not the paper's: an ad hoc shift tuned on ground-based atmospheric
spectra absorbs whatever fixed position error sat under it at that site's pressure, so
ATM24-based shifts and our offsets are not independent of each other's
interpretation. The paper does not list what reference codes 83 (1920 features) and 80
(54) denote.

**Against Toon's ATM list.** The ATM lists are public at
mark4sun.jpl.nasa.gov/toon/linelist/linelist.html; the latest is dated 2024-06-20
(`HITRAN_gas_numbering_atm_20240620.161.gz`, in `data/databases/atm/`, git-ignored).
HITRAN2024 cites ATM24 by Toon's 2024 report, not by a file, and the page does not name
the file ATM24, but it is the 2024 list there. The evaluation report at the cited URL
(Toon, "H2O Spectroscopy Evaluation 700 to 12,000 cm-1", dated 2020-05-07) fits 154 lab
spectra (140 from Kitt Peak, 650-11,000 cm-1) and ground-based TCCON spectra, and notes:
"Lab spectra are generally at lower pressure than atmospheric and so the results are
sensitive to line intensities, positions ... Ground-based observations are relatively
more sensitive to lineshape (ABHW, pressure shifts, and Line Mixing)". Its H2O above
8100 cm-1 is founded on HITRAN2012, with "many ad hoc empirical improvements".
`compare_hitran2024_positions.py --atm` (same JSON, key `atm`), with ATM20
(2021-01-28, from mark4sun.jpl.nasa.gov/toon/atm18) for comparison:

| | table (raw), ATM 2024 | ESPRESSO, ATM 2024 | table (raw), ATM20 |
|---|---|---|---|
| ATM position minus AER: rms; r with the offsets | 29 m/s; 0.07 | 40 m/s; 0.09 | 29 m/s; 0.07 |
| features whose ATM shift differs from HITRAN2024's | 707 of 1975 | 43 of 132 | 847 of 1975 |
| on those, shift difference as m/s per atm: rms; r with the offsets | 70; 0.39 | 103; 0.30 | 69; 0.27 |
| slope (the pressure at which it would explain the offsets) | 0.51 atm | 0.21 atm | 0.34 atm |

The 2024 list holds fewer H2O lines in the range (57,729 against ATM20's 89,684). Its
positions do not track the offsets (as ATM20's do not). Its shifts do, in the right
sense: where ATM puts a line's air shift above HITRAN2024's, the line is observed above
the model, more tightly than with ATM20 (r 0.39 on 707 features against 0.27 on 847),
and at a slope of 0.51 atm, near the ~0.64 atm the H2O column's effective pressure
would need (at each feature's own effective pressure the slope is 0.78; below); errors
in ATM's own shifts would pull a slope down. So HITRAN2024's shifts
differ from this list's on a third of the features, and where they differ our offsets
side with ATM. ESPRESSO (43 features) shows the same sign, weaker (slope 0.21 atm; the degraded
control 0.22 atm on 108). The caution above applies: ATM's shifts were tuned on
ground-based spectra, so their agreement with our offsets says the offsets scale like a
ground-level shift, not that a fixed position error is ruled out.

### Each feature's effective pressure (2026-12-08)

To publish the offsets as a measurement that holds whichever parameter is wrong, each
needs the pressure it was measured at. The fits move a line in each layer by
`delta_air * (P / 1 atm) * (296 K / T)` (`tellurix.direct`, LBLRTM's scaling), so an error
`d` in `delta_air` shows in a feature's offset as `d * P_eff * c / nu`, with `P_eff` a
weighted mean of that factor over the layers it absorbs in. `P_eff` is therefore not a
pure pressure: it carries 296/T, and the JSON gives the weighted pressure and
temperature beside it (`thin_pressure_atm`, `thin_temperature_k`). To use the table
with a plain `delta * P` convention, use those.
`scripts/feature_effective_pressure.py` (`docs/feature_effective_pressure.json`) gives two
weightings per feature and fit:

- *thin*: each layer by its share of the members' integrated optical depth, right for a
  weak line;
- *response*: the measurement itself. The members are built layer by layer as Voigt
  lines in the fit's own atmosphere (profile, air mass, fitted H2O column, width scale,
  the step3_iter1 strengths), with the other H2O lines within 0.5 cm-1, convolved to the
  instrument (a Gaussian of the FTS width) and sampled. Every member's `delta_air` is
  raised by 0.005 cm-1/atm, and `shift_and_scale` measures the move on the pixels
  `feature_measurements` would use.

A table feature's `P_eff` is the mean of the measured responses over the training fits
(j83_2, j83_3, niratl) whose pages cover it, or of the thin values where none could
measure one (a line too weak to saturate). The synthetic lines match the fits: on 253
features of j83_3, their peak optical depth over the fitted model's has median 0.92
(16-84%: 0.78-0.96; r 0.96 in log), a little low because the fitted one also holds the
continuum and other gases. Results, over 1975 features:

- **`P_eff` = 0.64 atm** (16-84%: 0.62-0.67), rising with the lower-state energy:
  0.62 atm for E'' < 300 cm-1, 0.64 for 300-1000, 0.67 above 1000. A hotter line weights
  the warm low layers more. The weighted pressure is 0.61 atm and temperature 275 K
  (medians, thin weighting).
- **The response is ~3% below the thin value** at the median (j83_2 0.976, j83_3 0.973,
  niratl 0.966): the measurement weights the upper layers a little more than the
  integrated optical depth does (presumably saturation of the broad low-layer core).
- **94 features are flagged `blended`**: their response differs from the thin value
  by over 20%, in places with the opposite sign. They are weak lines in a much stronger
  line's wing (feature 264, S = 6.9e-25 cm/molecule, sits 0.2 and 0.4 cm-1 from lines of
  2.8e-23 and 2.2e-22), and the shift-and-scale fit there reads mostly the wing: with
  the neighbours removed, features 264 and 1082 return to 0.63 and 0.62 atm. Their
  offsets are not a measure of their own line's shift or position, and are left out
  below.

What follows from it:

- **The air-shift error each offset implies** (offset / (`P_eff` c / nu)): rms
  0.0042 cm-1/atm, median |error| 0.0017, 95th percentile 0.0094; 4.3% exceed
  0.01, the top of HITRAN's code 3. The offsets fit the stated shift uncertainty.
- **The high-altitude prediction per feature.** On the 383 unblended table features
  ESPRESSO's pages cover, `P_eff` at Paranal over the table's is 0.96 (16-84%:
  0.94-1.00). The weighted pressure alone gives 0.94, the ratio of surface pressures
  (744/790); the rest is temperature: the water ESPRESSO looks through is colder
  (270 K against 275 K, thin-weighted medians). A pressure-shift error predicts a slope
  of ~0.96 on the table, a position error 1, and the pilot's 0.85-1.11 still brackets
  both.
- **ATM 2024 at each feature's `P_eff`.** On the 676 unblended features whose ATM
  shift differs from HITRAN2024's, the offsets against (delta_ATM - delta_HITRAN2024) x
  `P_eff` x c / nu: r 0.40, slope 0.78 (1 if those shift differences were the whole of
  the offsets along that direction; scatter in ATM's own shifts pulls it lower). With
  r 0.40 they account for ~16% of the offsets' variance: the offsets' rms is 90 m/s, the
  prediction's 46, and subtracting it leaves 83. The 0.51 atm of the ATM paragraph is
  the same fit with one pressure for all; read at `P_eff` ~0.64 atm it is this slope.

Not modelled: the page median is removed from every offset, so `P_eff` applies to the
part of a feature's error that is its own, not to one shared by a whole page; the FTS
instrument is a Gaussian, not the sinc; the atmosphere is the fits' 12 layers, each at
the geometric mean of its edge pressures (the profiles give no mean pressure), and the
path plane-parallel, as in the fits.

### The offset catalogue (2026-12-08)

`docs/h2o_offset_catalogue.ecsv` (`scripts/build_offset_catalogue.py`) is the
publishable form: one row per tabled feature (1975), with units and a description per
column in its header. Per feature:
- the strongest line: its AER v3.9 parameters, and its HITRAN2024 quanta, position, air
  shift and uncertainty codes;
- the Kitt Peak offset, with an error (the same-day pair's per-fit noise, 56 m/s, over
  sqrt(fits)) and the shrunk value;
- `P_eff`, with the weighted pressure and temperature, and the `blended` flag;
- the offset read both ways: as an air-shift error (`offset / (P_eff c / nu)`) and as a
  position error (`offset / (c / nu)`);
- the held-out measurements of the same feature: Wallace, the flux atlas, IAG, Baker
  et al. 2020, and ESPRESSO with its own `P_eff`;
- ATM24 minus HITRAN2024 air shift.

`docs/h2o_offset_catalogue.png` (`scripts/plot_offset_catalogue.py`) shows four panels:
(a) the implied air-shift errors against the range code 3 allows; (b) the implied
position errors by position code; (c) ESPRESSO against Kitt Peak, with both
predictions; (d) the offsets against ATM24's shift changes at `P_eff`.

Panel (b) is the plainest statement of the position case. Read as position errors, the
unblended offsets have a median of about 1e-3 cm-1 whatever the code:

| position code | features | median | over the code's limit |
|---|---|---|---|
| 3 | 75 | 1.6e-3 | 1% |
| 4 | 1296 | 1.1e-3 | 54% |
| 5 | 452 | 9.4e-4 | 90% |
| 6 | 33 | 1.6e-3 | 100% |
| 7 | 25 | 1.0e-3 | 100% |

A position error would shrink with the code. These offsets do not.

The strongest line's air-shift code is 3 for 1448 of the 1881 unblended features. For
the rest it is 0-2: 240 code 0 (unreported, or 1 cm-1/atm and above), 157 code 1, and
35 code 2, i.e. shifts known only loosely; one has code 4.

## Without our solar model: Baker et al. 2020's telluric spectra

Every fit above divides by Payne Zero, so a shared solar-model error could pass for a
line-list one. Baker, Blake & Reiners 2020 (ApJS 247, 24) published what their joint
fits of 141 Goettingen spectra left once the Sun and the iodine cell were divided out
(`tellurix_fts.baker`). That is the atmosphere alone, at another site (0.2 km), with
another instrument (the IAG FTS, R ~ 1e6), in another decade (2015-16).

- **The run** (`scripts/fit_baker_telluric.py`, 2026-10-20):
  - one spectrum per ERA5 hour, 53 of the 106 distinct spectra, each with its own profile
    (`data/profiles/baker2020/`);
  - the 146 windows of 9020-17600 cm-1 holding at least three features the solar fits
    measured;
  - a flat Sun, H2O and O2, otherwise the solar fits' physics at x1.00 widths;
  - 7733 windows fitted. The other 5 are spectrum 0139 at 9020-9140, too opaque to fit.
- **The measurement** (`scripts/analyse_baker_telluric.py` -> `docs/baker_telluric_ratios.json`):
  - the same per-feature ratio as the solar fits (`tellurix_fts.line_depth`);
  - their solar model's lines masked (within 0.1 cm-1 of `stel_mod` < 0.97), and since
    2026-10-21 their iodine template's (within 0.03 cm-1 of `iodine` < 0.98; below);
  - 1908 features measured in at least three spectra, a median 52. The iodine cut took
    54 of them, all above 15500 cm-1, where it removes 7-48% of the pixels; it moved the
    rest by 0.9% rms. `--keep-iodine` gives the analysis without it.

**The ratios are the line list's.**

- **Repeatable:** split into two halves of the spectra, the per-feature mean ratio
  correlates at r = 0.98. One spectrum scatters 1.8% about the mean, so a feature's
  mean is good to 0.3%.
- **Grows with air mass:** fitting ratio - 1 = a + b (1/X - mean) per feature over
  X 1.1-3.5, b / its error has rms 1.17 (1 if nothing in the ratio follows 1/X), and
  1.2% of features exceed 3 sigma. Error their solar model left under a line would
  not grow with air mass, so it would show up in b. Almost none does.
- **The same errors as the solar fits:** over the 1574 features both measure, r = 0.79.
  Of the 159 features more than 8% off in the solar fits' mean, 150 are off the same
  way here. The window-13690 lines:

  | cm-1 | Wallace | `_2` | `_3` | Baker (53 spectra) |
  |---|---|---|---|---|
  | 13701.89 | 1.157 | 1.217 | 1.216 | 1.132 +- 0.014 |
  | 13704.54 | 0.858 | 0.844 | 0.834 | 0.832 +- 0.016 |

- **The features the solar fits could not reach:** 79 features no solar fit measured are
  measured here, 29 of them more than 5% off. One is **10511.5, where this started**:
  0.789 +- 0.014 over 34 spectra, the 0.80-0.82 read off by eye in Wallace and the 1983 pair.

**As a source for the table, Baker alone does a little worse than the other solar fits.**
This is the held-out test above, rms of (ratio - 1) predicted three ways:

| held out | before | by the other solar fits | by Baker | by both |
|---|---|---|---|---|
| wallace | 4.9% | 2.6% | 3.0% | 2.3% |
| j83_2 | 5.6% | 2.3% | 3.5% | 2.2% |
| j83_3 | 5.7% | 2.0% | 3.9% | 2.4% |
| niratl | 5.0% | 2.6% | 3.6% | 2.6% |

The 1-1.5% Baker leaves beyond the solar fits is not noise (0.3%). It is something the
Kitt Peak fits share and Goettingen does not. Two candidates:
- the width scales: these fits use AER's widths, the solar fits x1.06-1.11, and a width
  error reads as a strength error in a saturated core;
- the temperature profile (E'' terms, -1.4% at 700-1500 between two Kitt Peak dates).

Partly settled (below): the temperature profile shows as an E'' slope that differs from
fit to fit. The width scale is not it: Baker refitted at x1.06 predicts the solar fits
worse (3.9-4.1%), not better. Baker helps most where the other fits are fewest: Wallace, predicted by
the 1983 pair and niratl only, goes from 2.6% to 2.3%.

**Positions repeat too, but are noisier than the strengths.**
- One spectrum's offset scatters 35 m/s per feature, against 0.2-0.3% for its ratio.
- The halves correlate at r = 0.95 over the 320 features measured in every spectrum
  (0.89 before the iodine cut).
- The median |offset| is 37 m/s.
- The offset is a joint fit of a shift and an optical-depth scale. A centroid over a
  window fixed on the model's centre read offsets 3-5x too small.
- The measurement uses H2O features only. The O2 gamma-band lines of the section above are
  below the feature list's S >= 3e-25, and need their own list.

### What else a residual common to every spectrum could be

A residual the same at every air mass is not by that alone the line list's. The
candidates were tested on 2026-10-21 (`scripts/diagnose_baker_residuals.py` ->
`docs/baker_residual_causes.json`, numpy only, half a minute):

- **Their iodine template, divided out slightly too deep. Real, small, and now cut.**
  Off the telluric and solar lines, above 15500 cm-1, the median residual over a
  window's spectra follows the template's depth: r = 0.15-0.47 in 11 of the 12 windows of
  16670-17030, and +0.07%, +0.30% of the continuum at a median iodine depth of 15% and
  34%. So the template is 0.5-1% of its depth too deep. It is the same in every spectrum,
  so under a telluric line it would pass for a line-list error. The analysis now cuts
  those pixels (above). Below 15500 there is no iodine to speak of (r = 0.02). The
  template also holds a spike at 15796 cm-1, to -0.12, which is not iodine. Near the
  632.8 nm HeNe line, it is presumably the metrology laser.
- **HDO: not testable here.** No feature in 9020-17600 cm-1 is HDO-dominated. The
  16 H2-18O features read -0.6% (Wallace -1.8%, the 1983 pair -1.7% and -0.9%), too few to
  be an abundance.
- **The temperature profile, through E''. Each fit's own.** Over features at least 80%
  H2-16O, the joint fit (ratio - 1) = a + b log10 S + c E''/1000 cm-1:

  | fit | widths | per decade of S | per 1000 cm-1 of E'' |
  |---|---|---|---|
  | Baker | x1.00 | -2.42 +- 0.21% | +1.03 +- 0.31% |
  | Wallace | x1.00 | -1.33 +- 0.26% | -0.55 +- 0.37% |
  | `j83_2` | x1.06 | +0.32 +- 0.36% | +3.52 +- 0.36% |
  | `j83_3` | x1.06 | +1.12 +- 0.30% | +2.46 +- 0.34% |
  | niratl | x1.11 | +0.64 +- 0.27% | +3.91 +- 0.37% |

  The E'' slope differs from fit to fit, so it is not the line list. It is each
  date's temperature profile: Baker's +1% is about 0.5 K.
- **The strength slope seemed to follow the width scale.** At AER's widths the strong
  lines read weak, -2.4% and -1.3% a decade. At x1.06-1.11 the slope is +0.3% to +1.1%.
  But refitting Baker at x1.06 moves its slope only to -2.0% (below), so across fits it
  is the dates, not the widths.
- **The line shape: our Voigt, not AER's numbers.** The residual of 971 profiles of 482
  isolated H2-16O lines, each over its model depth, with the median taken over lines and
  spectra and the even part kept. The Voigt rows are what a Voigt at the database width,
  with its strength refitted, leaves on a line of the other shape. Single layer, 14000 cm-1,
  280 K, so they are an order of magnitude:

  | at offset (cm-1) | 0 | 0.03 | 0.06 | 0.10 | 0.20 | 0.30 |
  |---|---|---|---|---|---|---|
  | observed, depth 0.5-0.9 (460) | -0.70% | -0.07 | +0.65 | +0.65 | +0.06 | +0.03 |
  | observed, depth 0.2-0.5 (453) | -1.38 | -0.68 | +0.24 | +0.24 | -0.11 | -0.06 |
  | speed-dependent, Gamma2/Gamma0 = 0.10, depth 0.7 | -1.12 | -0.38 | +0.43 | +0.35 | +0.02 | 0.00 |
  | speed-dependent, Gamma2/Gamma0 = 0.10, depth 0.35 | -1.43 | -0.25 | +0.70 | +0.46 | +0.07 | +0.02 |
  | true widths x0.94, depth 0.7 | -2.43 | -1.70 | -0.08 | +1.15 | +0.89 | +0.49 |

  - The observed shape has a deeper core and shallower shoulders, and nothing beyond
    0.2 cm-1. That is speed-dependent narrowing at Gamma2/Gamma0 ~ 0.1, a usual value for
    H2O in air.
  - A width error leaves a tail in the far wings that is not there, so the shape is not a
    width error. A width error in the other direction has the opposite sign throughout.
  - The pattern is 0.06-0.1 cm-1 wide, against the instrument's 0.0145 cm-1 sinc, so it is
    not the instrument profile.
  - It is about 1% of a line's depth in every spectrum. A line-strength table cannot fix
    it, because it is a shape. In a core ratio it reads as a strength error of the same
    sign for every line.
- **Tested against an SDV with real line parameters (2026-10-21): Gamma2/Gamma0 = 0.09-0.13
  accounts for all of it.**
  - The method: for each of 698 isolated-line profiles, one Voigt is fitted to the
    model's own optical depth on the fit grid (`speed_dependence_terms`). The change an
    SDV at the same Gamma0 would make is put through the instrument kernel and regressed
    against the residual, with the line's strength, and then also its width, free.
    One amplitude a over all lines; a = 1 means it accounts for all of the residual.
  - At Gamma2/Gamma0 = 0.13, HITRAN 2024's median for H2O-air (below):
    a = 1.03 +- 0.05 with strength and width free, and 0.72 +- 0.03 with strength alone.
    So the data want 0.09-0.13.
  - With the strength refitted, the stacked shape follows the prediction, as % of depth:

    | depth | | 0 | 0.03 | 0.06 | 0.10 | 0.15 | 0.20 | 0.30 cm-1 |
    |---|---|---|---|---|---|---|---|---|
    | 0.2-0.5 (383) | observed | -1.17 | -0.31 | +0.62 | +0.48 | +0.02 | -0.08 | 0.00 |
    | | SDV 0.13 | -1.26 | -0.48 | +0.60 | +0.66 | +0.22 | -0.01 | -0.17 |
    | 0.5-0.9 (260) | observed | -1.06 | -0.52 | +0.44 | +0.57 | +0.12 | -0.03 | -0.06 |
    | | SDV 0.13 | -1.02 | -0.50 | +0.31 | +0.48 | +0.21 | +0.03 | -0.10 |

  - On the x1.06 fits the amplitude falls to 0.54 with the width free and rises to 1.34
    without it. A width 6% off is beyond the first-order width term, which then trades
    against the SDV term. The estimate holds only where the widths are right, which is
    x1.00 here.
  - **HITRAN 2024 gives no Gamma2 here.** Fetched from HITRANonline on 2026-10-21, it gives
    H2O Gamma0 and Gamma2 (`gamma_HT_0_air_296`, `gamma_HT_2_air_296`, with no Dicke term)
    for 2361 H2-16O lines, all between 1850 and 6575 cm-1. There Gamma2/Gamma0 has a median
    of 0.13 and a 10-90% range of 0.105-0.21. There are none from 6575 to 17600 cm-1,
    so the per-line ratio cannot be checked in these spectra. A model here would assume one
    ratio or fit it.
  - **IGRINS cannot test it.** HITRAN's lines in 4000-6700 cm-1 strong enough to see
    (41 at S >= 3e-24) include no isolated ones, and none fall in the 1.8-2 um band.
    At a fixed 0.13, 142 isolated A0V-fit profiles (McDonald 2017, DCT 2018) give
    a = +1.85 +- 0.46 with strength free and -1.73 +- 0.94 with width too, and the
    nights disagree. At R ~ 45,000 the instrument smooths the pattern into what the
    strength and width terms absorb. (A scratch analysis: the IGRINS npz keep the
    unconvolved `transmission`, so the one-layer fit used that.)
- **A hypothesis joining the last two, refuted at Goettingen.** A database width fitted to a lab line
  that is really speed-dependent comes out below the true Gamma0. A Voigt at that width
  has wings that are too weak. They want x1.06-1.11, the strength slope, and niratl's
  width excess. Its core is too shallow at the same time. If so, a uniform width scale
  trades one error for the other, and only a speed-dependent profile fixes both.
- **Tested, and refuted for Goettingen: the x1.06 refit (2026-10-21).** All 53 spectra,
  the same 146 windows and settings, with H2O and O2 widths x1.06
  (`fit_baker_telluric.py --pressure-width-scale 1.06`, `data/corrected/baker2020_w106/`;
  `docs/baker_telluric_ratios_w106.json`, `docs/baker_residual_causes_w106.json`):

  | | x1.00 | x1.06 |
  |---|---|---|
  | fit rms, median over windows | 0.664% | 0.722% (worse in 89% of the 7733 pairs) |
  | extra Gaussian LSF at its floor | 29% | 79% |
  | strength slope, per decade of S | -2.42 +- 0.21% | -2.00 +- 0.24% |
  | E'' slope, per 1000 cm-1 | +1.03 +- 0.31% | -0.13 +- 0.34% |
  | Baker against the solar fits, r | 0.79 | 0.76 |
  | Wallace held out, predicted by Baker | 3.0% | 3.9% |
  | isolated lines, depth 0.5-0.9: core / 0.1 / 0.3 cm-1 | -0.70 / +0.65 / +0.03% | -2.51 / -0.03 / +0.28% |

  Wider lines fit Baker's spectra worse almost everywhere. The fitter pushes the extra LSF
  to its floor to get narrower lines back. The isolated-line residual takes on the
  x1.06 template's far-wing tail, with model wings too strong at 0.2-0.3 cm-1, which
  x1.00 does not have. The strength slope hardly moves. So at Goettingen AER's widths
  are right in the wings, and the strength slope is not a width error there.
  **The x1.06-1.11 the Kitt Peak fits want is Kitt Peak's**, not the database's. That also makes the
  hypothesis above wrong for the wings: what stays at x1.00 is the core-and-shoulder
  pattern of speed dependence alone. The strength slope of -2.4% per decade at x1.00
  is still open: a line-list trend, or the core pattern read as strength, since it
  grows with depth.
- **The same stack on the Kitt Peak fits (2026-10-21): it cannot tell the instrument from the
  lines.** Each run is one spectrum, so the solar cut is looser (no solar line deeper than 2%
  within 0.25 cm-1; `--stack`, same report). Isolated lines of depth 0.2-0.9, the even part
  over model depth, against the fitted instrument FWHM (sinc and free Gaussian together):

  | fit | widths | lines | instrument FWHM, cm-1 | 0 | 0.06 | 0.10 | 0.20 | 0.30 cm-1 | +- |
  |---|---|---|---|---|---|---|---|---|---|
  | Baker | x1.00 | 913 | 0.018 | -0.95% | +0.53 | +0.49 | 0.00 | -0.01 | 0.11 |
  | Baker | x1.06 | 917 | 0.012 | -3.10 | -1.01 | 0.00 | +0.30 | +0.27 | 0.13 |
  | Wallace | x1.00 | 75 | 0.028 | -0.73 | +0.14 | +0.14 | -0.19 | -0.01 | 0.31 |
  | 1983 pair | x1.00 | 153 | 0.051 | -1.11 | +0.61 | +0.55 | -0.27 | -0.37 | 0.28 |
  | 1983 pair | x1.06 | 164 | 0.035 | -1.44 | -0.31 | +0.13 | -0.11 | -0.19 | 0.19 |
  | niratl | x1.00 | 63 | 0.046 | -0.60 | +1.75 | +0.82 | -0.34 | -0.10 | 0.33 |
  | niratl | x1.11 | 68 | 0.015 | -0.68 | -0.32 | -0.05 | +0.18 | +0.13 | 0.27 |

  - At x1.00 the Kitt Peak lines leave Baker's core-and-shoulder pattern, with the
    shoulders larger in niratl, and perhaps a far-wing deficit of 0.3%, at one sigma.
  - What separates the sites is the free Gaussian. At AER's widths the Kitt Peak fits
    broaden their instrument to 0.046-0.051 cm-1, 1.5-3 times its sinc, and Baker's
    stays near its own. At x1.06-1.11 the Kitt Peak instrument falls back to the sinc.
    The excess is real broadening, but the shapes fit both a wider instrument and wider
    lines within 0.3%. These stacks cannot say which.
  - The evidence that it is the lines is older. A Lorentzian instrument kernel lost to the
    width scale in every test, partly because it broadens the solar lines too. The
    interferogram ratio scales with each species' own width
    (`docs/solar_fit_plan.md` §4r). Together with Goettingen at x1.00, that points to
    something in the Kitt Peak fits' atmosphere, and the profiles' pressure or
    temperature are where to look. That is not tested.

**What it changes in the plan:** the table can be built from Baker and the solar fits
together. Baker adds coverage under solar lines and many air masses, and is held out for
the solar fits. Before mixing them, find the 1-1.5% difference above. The width scale is
ruled out, so the Kitt Peak line profile comes next.

### Vetting the corrections: strength, artefact, or shape (2026-10-22)

A ratio is a line-list correction only if it is a *strength* error: tau times one
factor, in every spectrum. Baker et al.'s reduction can leave a *fixed* error instead
-- a solar-model or iodine residue, the same fraction of the continuum at any water
column. `scripts/vet_baker_line_corrections.py` (49 s on CPU) puts every analysed feature
through three tests and gives one verdict: the summary in `docs/baker_line_corrections.json`,
a row per feature in `docs/baker_line_corrections.csv`.

**One window first, 14300-14330 cm-1.** Over the 53 spectra the residual variance is 30%
common to all of them, ~50% pixel noise and ~20% that varies between spectra. The
quoted uncertainty is low by 2.1x: the pixel-to-pixel scatter of clear pixels is
1.27x it, and neighbouring pixels correlate at 0.63. Most of the between-spectrum part
sits on Baker's solar lines and tracks each spectrum's fitted `lsf_sigma_kms` (r 0.95),
which absorbs what their solar division left. AER v3.9 and HITRAN2024 agree on every
line there (S and widths identical, positions within 17 m/s), so neither list is the
fix. Per-line strength, shift and width corrections learned on half the spectra remove
62-71% of the common residual in the other half -- but that test cannot tell a
strength error from a fixed one, since both repeat.

**Which test sees what depends on depth:**

- *Air mass* (weak lines): a fixed eps is -eps/(T tau) of the ratio and falls as 1/X; a
  strength error does not. The test is blind in a saturated core, whose T tau moves only
  x1.2-1.4 between the low and high third of the spectra.
- *Profile* (deep lines): jointly over the spectra, in optical depth, rho (strength),
  eps (as -eps/T), a width and a shift. Across a deep line tau runs from ~3 to 0.03 and
  1/T is far from linear in it; in a weak line -eps/T is a constant plus the strength
  shape, and the profile is blind. Injection at Baker's real noise (2.1x quoted,
  correlated over two pixels) gives unbiased rho and eps, pulls 0.8-1.1 once the errors
  carry the correlation (x1.59), 0-3% false detections, and finds an eps of 0.5% of the
  continuum in 76% of lines with peak tau > 1.5, 28% at 0.7-1.5 and 2% below.
- *Another instrument*: the Kitt Peak solar fits. A Baker artefact is not in them.

At 14304.29, the window's worst line, the profile separates them: rho 0.960 +- 0.002
with eps 0.14 +- 0.09%, a strength error -- as Baker's ratio (0.961) and Kitt Peak's
(0.968-0.987) say. 14301.45 and 14310.79, which a regression in transmission had
called fixed, are strength errors by all three tests.

**Over all 1908 features:**

| verdict | features |
|---|---|
| vetted (Kitt Peak agrees, no air-mass trend) | 1576 |
| disagrees with Kitt Peak | 232 |
| Baker only (no solar fit measures it) | 78 |
| fixed part (air-mass trend) | 22 |

Fixed artefacts are rare: 22 features. The vetted corrections have an rms of 4.9%; 354
are more than 5% from 1 and 80 more than 10%.

The profile flags 350 features where one strength and one width do not describe the
profile. They are *not* Baker's: they agree with Kitt Peak as well as the rest do
(Baker - Kitt Peak rms 0.031 for both, 14% against 11% disagreeing) and their eps takes
either sign. They are shape errors both instruments see, flagged `shape_misfit`; a
strength factor corrects their core ratio but not their wings. 1302 vetted features
carry no such flag. Deep lines want to be 1.1% narrower at the median (rms 13% from
line to line).

The profile is a detector, not the correction. With eps and the width free, its rho
correlates with the Kitt Peak ratios only 0.07-0.35 by depth, where Baker's core ratio
does 0.69-0.86: the extra freedom takes real signal. The correction stays the mean of
Baker's and the solar fits' ratios.

## Plan

1. **A strength-multiplier table in the line database. Done (2026-10-22).**
   `tellurix.LineStrengthTable` (`tellurix/line_strength.py`), applied by
   `AERLineDatabase(line_strength_table=...)`, which multiplies `line_strength_ref_original`
   and `logsij0` at read time for the lines it lists, keyed by molecule, isotopologue,
   wavenumber and lower-state energy as AER prints them; the AER index is untouched.
   - Built by `scripts/build_line_strength_table.py` into `data/line_strength/`
     (gitignored): the mean ratio over the solar fits named in `--fits`, with `--baker`
     also Baker's vetted ratio; at least two measurements within 0.5 of 1, else AER's
     strength. A feature's factor goes to every member line of its cluster; the
     clustering now lives in `tellurix_fts.line_depth` (`cluster_features`) and the
     builder refuses to run if it no longer reproduces the catalogue. From three fits
     (`j83_2,j83_3,niratl`): 1806 of 3149 features, 3535 lines, factor rms 5.7%. From all
     four with Baker: 2212 features, 4287 lines, 5.6%.
   - Off by default. `WindowSettings.line_strength_table`, `--line-strength-table` on
     `fit_baker_telluric.py`, `fit_fts_window.py` and `fit_fts_batch.py`. A record states
     the table's name, SHA-256 and what it was built from (`line_strength_provenance`, no key
     at all without one); `rebuild_fts_window.py`, `export_transmission_hdf5.py` and
     `export_solar_review.py` find it by name in `data/line_strength/` and refuse one whose
     hash differs (`recorded_line_strength_table`).
   - Covers 8800-17600 cm-1 only, where the features were measured, so the IGRINS and
     Arcturus pipelines do not take it. The LBLRTM comparisons and the synthetic checks
     stay without it.
   - First use, Baker window 14300 with factors from Kitt Peak alone: every one of the 53
     spectra fits better, rms -10% at the median, the residual common to all of them
     0.31% to 0.23%.
2. **The honest test: build from three fits, refit the fourth.** Build the table from
   `j83_2`, `j83_3` and `niratl`. Refit Wallace regions 1-2 with it, with the same settings
   as the x1.00 run (the command is in the `fit_fts_batch.py` docstring;
   `--scan-profile data/profiles/kitt_peak_19830626_file3.csv --scan-fwhm-cm1 0.04167`).
   Then score with the authors' pixels and with all pixels. That is one GPU run on two
   GPUs, the same cost as the x1.00 run. Re-check the width scale in the same pass (x1.00
   against x1.05 with the table): a per-line strength and a global width both move
   strong-line depths, and the width preferred today may have been compensating.
   - **Success:** the median flatness drops and the tail does not grow. Compare per window
     against the x1.00 run, and against the authors' 0.71%.
   - **Failure modes to look for:** the factors carry solar-model error (check features
     whose factor differs most between Wallace, a flux atlas, and the 1983 intensity
     spectra); or the gain shows only in the measured features while unmeasured blends
     get worse.
   - **Done 2026-10-22: the medians pass, the tail does not quite.** Table
     `data/line_strength/held_out_wallace.npz` (`j83_2,j83_3,niratl`, 1806 features), run
     `data/corrected/solar/wallace2011_strength_heldout/` (the x1.00 settings from the
     record; region 2 with `--v1 13450`, which the x1.00 run used but its record does not
     state). The same 100 and 91 windows fitted, none newly at a bound. Scores
     (`docs/wallace2011_strength_heldout_reg{1,2}_{authors,all}.json`, the x1.00 run's
     pixels; 11680 and 15220, refitted with `--clean-envelope closing` in the x1.00 run
     only, left out of the window counts):

     | region, pixels | x1.00 | with the table | windows better | worse by >0.05 |
     |---|---|---|---|---|
     | 1, authors' | 0.610% | 0.573% | 61% | 6 of 72 |
     | 2, authors' | 0.604% | 0.547% | 71% | 3 of 59 |
     | 1, all telluric | 0.940% | 0.839% | 65% | 12 of 72 |
     | 2, all telluric | 0.688% | 0.631% | 73% | 3 of 60 |
     | 2, all deep (T < 0.7) | 2.02% | 1.29% | 83% | 2 of 30 |

     Windows at or below the authors' 0.71%: 57 -> 58 of 72 and 38 -> 41 of 59. The 90th
     percentile falls or holds except region 1 on all pixels (1.861% -> 1.886%), but the
     worst window grows in both (3.37% -> 3.62%, 2.94% -> 3.19%) and 12010 doubles
     (0.49% -> 0.98%). Where a window got worse the water column fell (12010 by 3.6%) and
     `lsf_sigma_kms` rose: the factors there were too strong, and they come from features
     the building fits disagree on with Wallace -- 12018.63 read 1.104 by `j83_3` and 1.050
     by `niratl`, 1.002 by Wallace. The width scales the fits were made at (x1.06 for the
     1983 pair, x1.11 niratl, x1.00 Wallace) lift the others' ratios over Wallace's only
     0.2-0.7% at the median (1.8% for `j83_3`'s saturated lines); the held-out factors sit
     +0.6% over Wallace's own ratios and correlate with them at 0.88. So it is the scatter
     between fits, not a bias: two measurements that disagree make a factor today.
   - **With an agreement cut** (`--max-scatter 0.025`, one solar fit's own held-out scatter,
     set before looking at Wallace; 227 features dropped, 1579 kept;
     `data/corrected/solar/wallace2011_strength_agree/`) the tail comes in: the 90th
     percentile falls below the x1.00 run's in every bin (region 1 all pixels 1.861% ->
     1.762%, deep 3.24% -> 3.14%; region 2 authors' 1.088% -> 1.036%) and fewer windows get
     worse (12 -> 8 and 3 -> 2 on all pixels), for a little of the median gain (region 1
     authors' 0.573% -> 0.585%, still under 0.610%). The worst windows do not move (10540
     3.37% -> 3.63%, 16960 2.86% -> 3.27%) and 12010 gets worse (1.18%), where most features
     fit better but 12021.40 is read 1.045-1.085 by all three building fits and 1.001 by
     Wallace. **The held-out factors exceed Wallace's ratios by +2.8% per 1000 cm-1 of
     E''** (-0.7% below 200 cm-1, +1.9% above 1000; 1270 H2O features): each date's
     temperature profile, which the per-line factors carry from the dates they were
     measured on to one they were not, and which agreement between those dates cannot
     catch. Next: take each fit's own trend in E'' and strength out of its ratios before
     averaging, so the table carries only what is common to every date.
   - **Detrended** (`--detrend --max-scatter 0.025`, `held_out_wallace_detrended.npz`, 1599
     features; run `data/corrected/solar/wallace2011_strength_detrended/`). Each building
     fit's trend is +2.6% to +4.0% per 1000 cm-1 of E'' and +0.4% to +1.2% per decade of S;
     with them divided out, the factors sit a uniform 0.9-1.5% below Wallace's raw ratios at
     every E'', which the fitted column takes. It is the best of the three tables
     (`docs/wallace2011_strength_heldout_reg{1,2}_{authors,all}.json` carry all four runs):

     | region, pixels | median, x1.00 -> detrended | 90th percentile | windows better | worse by >0.05 |
     |---|---|---|---|---|
     | 1, authors' | 0.610% -> 0.578% | 1.065% -> 1.026% | 65% | 5 of 72 |
     | 1, all telluric | 0.940% -> 0.888% | 1.861% -> 1.659% | 69% | 6 of 72 |
     | 1, all deep | 2.13% -> 1.88% | 3.24% -> 3.09% | 74% | 7 of 50 |
     | 2, authors' | 0.604% -> 0.556% | 1.088% -> 1.034% | 78% | 2 of 59 |
     | 2, all telluric | 0.688% -> 0.639% | 1.562% -> 1.356% | 77% | 2 of 60 |
     | 2, all deep | 2.02% -> 1.23% | 3.39% -> 2.27% | 87% | 1 of 30 |

     Windows at or below the authors' 0.71%: 57 -> 57 of 72 and 38 -> 42 of 59. The worst
     window holds on the authors' pixels (3.26%), nearly on region 1's all (3.37% ->
     3.43%), improves on region 2's deep (5.43% -> 4.68%). Two windows stay worse: 16960
     (2.86% -> 3.22%) and 12010 (0.49% -> 0.93%, from 1.18% with the cut alone). Step 2 is
     met but for those two; build the step-3 table the same way (`--detrend
     --max-scatter 0.025`).
   - **Why those two (2026-10-23).** Neither is a bias. The detrended factors sit -0.4% to
     -1.2% under Wallace's ratios at every peak tau from < 0.3 to > 3, so saturation does not
     skew them; they scatter about Wallace's own ratios by 1.9% rms. In 12010 one deep line,
     12021.40 (factor 1.039, Wallace 1.001), moves the water column down 2.1%, and the
     window's unscaled lines (12013.5, 12014.0, 12018.66, 12038.6) take the error: the
     window rms is unchanged (1.197% -> 1.194%), the absorption redistributed. In 16960 the
     factor at 16984.84 (1.03) comes from `j83_2` and `j83_3` alone, which agree (1.044,
     1.041) because they are one day, 1983-06-26; Wallace reads 0.981. Factors from one date
     scatter 2.6% rms about Wallace, from two dates 1.9% (512 and 772 features), and two
     thirds of the one-date ones are in region 2, beyond niratl. For step 3: count a date
     once (the 1983 pair is one), require two of them, and add the dates Wallace and Baker
     bring -- which this held-out test cannot try in region 2, where without Wallace only
     1983 is left.
3. **Iterate.** Re-measure from the refitted runs, rebuild the table from all four, and
   repeat once or twice. The ratios should converge to 1 with the scatter at the noise.
   Then refit every product with the final table. Settle that table's provenance before it
   reaches the sibling project, because the factors are derived from the same spectra they
   correct. The held-out result in step 2 is the evidence that this does not overfit.
   - **Done 2026-10-23: one round does it; a second is noise.** Tables built with
     `--detrend --max-scatter 0.025 --min-dates 2`, from all four solar fits and Baker
     et al.'s vetted features detrended one spectrum at a time (`analyse_baker_telluric.py
     --per-spectrum`). The dates' own E'' trends: the 1983 pair +2.6% and +3.6% per
     1000 cm-1, niratl +4.0%, Wallace -0.4%, Baker's spectra +0.9% at the median (+0.2% to
     +1.7%). Iteration 1, `data/line_strength/step3_iter1.npz`: 1771 features, 3465 lines,
     factor rms 4.5%, 311 features dropped for disagreeing dates. Iteration 2, measured on
     the iteration-1 refits and multiplied onto it (`--previous-table`): this round's change
     1.8% rms, table 5.9%. Every product in 8800-17600 cm-1 refitted with each, with its
     record's settings (`data/corrected/solar/step3_iter{1,2}/`,
     `data/corrected/baker2020_step3_iter{1,2}/`; the 1983 file 3 needs `--airmass 3.085`,
     which its record states but its file does not). Scores against production
     (`docs/line_strength_step3_*.json`; median flatness, telluric pixels unless deep):

     | product | production | iteration 1 | iteration 2 | windows better (iter. 1) |
     |---|---|---|---|---|
     | Wallace reg 1, authors' | 0.610% | 0.575% | 0.573% | 75% |
     | Wallace reg 1, all / deep | 0.940% / 2.13% | 0.870% / 1.72% | 0.847% / 1.63% | 79% / 76% |
     | Wallace reg 2, authors' | 0.604% | 0.548% | 0.548% | 76% |
     | Wallace reg 2, all / deep | 0.688% / 2.02% | 0.625% / 1.06% | 0.609% / 0.99% | 73% / 80% |
     | niratl / deep | 0.577% / 1.49% | 0.501% / 1.22% | 0.491% / 1.29% | 73% / 77% |
     | 1983 file 2 / deep | 1.033% / 2.72% | 0.943% / 2.19% | 0.955% / 2.09% | 71% / 81% |
     | 1983 file 3 / deep | 1.031% / 2.66% | 0.833% / 2.03% | 0.855% / 2.00% | 77% / 75% |

     niratl pages at or below the authors' correction: 43 -> 52 of 67; Wallace windows
     57 -> 60 of 72 and 38 -> 41 of 59. Baker et al.'s windows: rms -0.70% at the median,
     69% better, 8.5% worse by more than 2% (iteration 2: -0.63%, 66%, 11.8%). These
     products' own ratios built the table, so this is not a held-out test; step 2 is.
     Iteration 2 moves the medians by 0.01-0.07 points either way, and the residual ratios
     barely move (3.7-4.4% rms per fit after one round, 3.5-4.2% after two) though the fits
     still agree on them (r 0.58-0.82): what is left is in features the cuts exclude --
     dates that disagree, or one date only (all of 13600-17600 but Wallace's and Baker's).
     **Iteration 1 is the table to keep**: as good where iteration 2 is better, better on
     Baker, one round of fitting to the data instead of two. **Promoted 2026-10-24**
     (`docs/solar_fit_plan.md`, "Done 2026-10-24"): Wallace 2011 regions 1-2, niratl and the
     June 1983 pair; Baker et al.'s fits stay the Voigt measurements.
4. **What this cannot reach.** Features under solar lines or saturated in every fit,
   10511.5 among them, have no measured factor. They need the factors as free parameters
   in the joint solar fit ("Fit the solar spectra jointly" in `solar_fit_plan.md`, Also
   open). That fit would also separate the Payne Zero errors that the clean-pixel cut only
   avoids.

## Limits and risks

- Coverage is 8800-17600 cm-1, where these fits are. IGRINS (H, K) and Arcturus get nothing
  from this table.
- The ratio is measured in line cores. A wrong width looks like a wrong strength in a
  saturated core, which is why step 2 re-checks the width scale.
- Payne Zero errors shared by every fit would pass for line-list error. The air-mass test
  bounds this for the 1983 pair. Wallace sees the Sun as a disc-integrated flux rather than
  an intensity, which gives a partial check.
- The 1983 pair's B-band O2 is about 5% deep for reasons inside those files (`solar_fit_plan.md`,
  "The O2 excess"). Exclude O2 B-band features of `j83_*` from the table, or the excess
  becomes a line-list correction.
