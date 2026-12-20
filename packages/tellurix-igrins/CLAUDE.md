# CLAUDE.md -- tellurix-igrins

Notes for the IGRINS pipelines: A0V standards, a night's calibration, and
science frames corrected against it. The package (`src/tellurix_igrins/`) holds
the reader, the calibration, the lamp-flat blaze and the per-order fit
(`standard.py`); the drivers that run them are in the repository's `scripts/`,
and the core's notes -- commands, architecture, what a fit costs, conventions --
are in the root `CLAUDE.md`.

## Standards, calibration and science frames

The IGRINS A0V standard pipeline (see `docs/igrins_a0v.md`). Same AER and
MT_CKD inputs; the spectra come from the RRISA reduced archive, not the atlas:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/download_rrisa_standard.py --catalog
UV_CACHE_DIR=.uv-cache uv run python scripts/download_rrisa_standard.py --list --facility DCT --night 20181220
# before fitting a night: each frame's airmass over its whole exposure sequence (below)
UV_CACHE_DIR=.uv-cache uv run python scripts/igrins_pointing.py --spec data/igrins/<night>_*/SDCH_*.spec.fits --sequence --write all
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_standard.py --spec <SDCH_*.spec.fits>
UV_CACHE_DIR=.uv-cache uv run python scripts/summarize_igrins_fit.py --summary <*_summary.json>
```

Science frames (see `docs/igrins_science.md`) are corrected against a night's
calibration, built once from that night's standards run. Since 2026-12-19 the
recipe fits them with the night's lamp blaze, the driver's default: the
calibration records which orders had it divided out (with its SHA-256) and the
science fit divides the same blaze out of those orders
(`OrderCalibration.blaze_applied`, `divide_out_blaze`; `docs/igrins_science.md`
for what that changes). The published calibrations were built without it, and
still load and apply unchanged. A night that borrows the master pattern is the
exception: the master was measured without a blaze, so `--response-pattern`
turns it off:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/download_rrisa_standard.py --night 20181220 --objtype TAR --list
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_standard.py --spec <the night's standards> --output-dir <standards run> ...
UV_CACHE_DIR=.uv-cache uv run python scripts/build_igrins_calibration.py --run-dir <standards run> --output data/calibration/<night>_<band>.h5
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_science.py --spec <SDCH and SDCK of the frames> --calibration <H.h5> <K.h5> --clip-sigma 3 --dry-shift
UV_CACHE_DIR=.uv-cache uv run python scripts/summarize_igrins_science.py --runs <output dirs> --output docs/<report>.json
# a night with fewer than five standards borrows the instrument's response:
UV_CACHE_DIR=.uv-cache uv run python scripts/build_igrins_master_pattern.py --calibration <night calibrations> --output data/calibration/igrins_master_<band>.h5
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_standard.py --spec <the few standards> --response-pattern data/calibration/igrins_master_<band>.h5 ...
UV_CACHE_DIR=.uv-cache uv run python scripts/build_igrins_calibration.py --run-dir <that run> --master-pattern data/calibration/igrins_master_<band>.h5 --minimum-frames 3 --output ...
# a target model for the source slot, in Payne Zero's own environment (see the script):
.venv/bin/python scripts/generate_payne_zero_star.py --name <star> --teff <K> --logg <dex> --label-source <where from> --output <npz>
```

Three extensions, each measured (`docs/igrins_science.md`). **`--dry-shift`**
adds one per-frame dry-gas scale, CO2's, applied to CH4 as well: McDonald 2017's
K frames above airmass 2.4 need CO2 and CH4 7-8% up together, which a water scale
cannot absorb, and it takes them from 1.6-2.0 of the noise to 0.3-0.4 while
costing nothing elsewhere. Those frames are long sequences of setting stars, so this was
the sequence airmass seen from the science side (below); recheck it once the
calibrations use sequence airmasses. Keep it **tied** -- freed separately, a line-rich
target pulls CH4 by 3% through the 2.3 um CO bandheads. **A master pattern**
(`MasterPattern`, the median of other nights') stands in for a thin night's own:
DCT 2018 thinned to three standards corrects the other eleven within 5-7% of the
full night's residual, with H and K still agreeing on water to 0.005.
`data/calibration/igrins_master_{h,k}.h5` use all four fitted nights. **A target
model** in the source slot halves GJ 281's K residual and places its lines to
0.2-0.8 km/s, but an approximate model (Payne Zero at literature labels, 4000 K
floor) flips the sign of the bands' 1-2% water disagreement rather than removing
it: that floor is how well the star is known. Calibrations store the pattern in
float32 (`night._store`), which moves it by at most 2.5e-8.

**Most of the "response pattern" is the blaze** (`docs/igrins_flat_blaze.md`).
The degree-9 log-Chebyshev continuum cannot follow the blaze's order-end
roll-off, and what it leaves is the pattern's red-edge rise and fall: the lamp
flat's own residual from the same continuum reproduces it at r = +0.74-0.89. Each
night's PLP calibrations are in RRISA (`CAL_URL`, ~1 GB, `flat_on`/`flat_off`
plus a sky wavelength solution and `joined_flexure.csv`, but no order traces).
`FlatBlaze` traces the orders in the lamp flat itself, names them by matching lit
column ranges to the extracted spectra, and smooths each into a blaze that
`fit_igrins_standard.py --blaze` divides out by **detector column**
(`IGRINSOrder.pixel`, new). Three smoothing rules, each learned the hard way:
the lamp has telluric lines of its own (clip narrow dips only -- the roll-off is
a long "dip" under a lagging filter and must be kept; refuse orders where the
lamp is absorbed below -6.5%); a dip must be at least 0.5% deep or a clean lamp
oscillates the clipping; and the window is 31 px near the order ends but 151 px
inside, because a 31-px blaze divides the lamp's own ~15-px structure into the
star. On DCT 2018 the blended blaze is better in both bands -- per-pixel z
1.432 -> 1.149 in H, 1.576 -> 1.412 in K, almost all at the order ends -- and
leaves a third of the pattern. **Compare continuum models by per-pixel z**
(`residual_z_rms`, now in every summary and record), not by
`residual_rms_over_noise`: that divides by the *median* uncertainty, so a blaze
reweighting the order ends made it read K 8% *worse*. What is really left in K is
+2-3% inside deep lines, a Gaussian-LSF trade (the blaze fit balances the cores
with a 1.7% wider LSF; both miss cores by ~3 sigma) -- not the blaze, not
flexure, not pattern leakage. Degree 5 on top of the blaze is worse than 9.

**The blaze is on by default** (`--blaze auto`, since 2026-12-19): the driver
uses the FlatBlaze in `data/calibration/` whose band and `named_with` night match
the frames (`find_flat_blaze`, by what the file records, not its name), and says
so, or warns when there is none. `--blaze none` reproduces a run made without
one; the two `docs/igrins_*_run.sh` reruns pin it. An order the lamp gives no
usable blaze for is, under `auto` only (`fit_one(..., blaze_fallback=True)`), fitted
without one (`blaze_applied` false in its row) rather than dropped; a blaze named
with `--blaze <file>` still drops it, so the `blazeB9_*` runs reproduce. Those are the deepest telluric orders
(DCT 2018 K72-73, K89-95, H98, H121-124 -- 77 K and 48 H order-frames).
**A calibration from a blazed run carries the blaze to the science fit**, per
order and held to its hash (see above); a master pattern was measured without a
blaze, so `from_run` with `master=` and `MasterPattern.from_calibrations` refuse
a blazed calibration, `--response-pattern` turns `auto` off, and
`validate_igrins_transfer.py`, whose refit divides out no blaze, refuses a blazed
run. Without the blaze, DCT 2018
H117 -- two short fitted windows, the rest masked -- failed outright under
L-BFGS-B: the log continuum dropped to ~0 over one window, where its gradient
vanishes, and the jitter grew to 40x the noise; 8 of 9 frames "converged" at
per-pixel z 40-83. TRF, or the blaze with either solver, fits them at z ~1.
Every row now carries `jitter_over_noise` and `suspect` / `suspect_reason`
(`flag_suspect_rows`: z > 4x its frame's median z, or > 3x the median of the two
orders either side in the same frame -- not other frames, which shared that
failure; until 2026-12-20 the first test was an absolute z > 5, see below). The jitter ratio
is not itself a test: K92-94 sit near 30 on every run with z ~3. Without the
blaze H104 of frame 0084 failed under both solvers too (z 33, 1.7 with it); with
it the only suspect row of the night under z > 5 was H124 of frame 0100 (z 5.9,
3.1x its frame), an order the lamp gives no blaze for; under 4x the frame there
are none.

The runs behind these numbers are in `docs/igrins_blaze_default.json`
(`benchmarks/igrins_night_report.py`, each run named by commit). With TRF on DCT
2018 the blaze takes median z from 1.476 to 1.216 (H) and from 1.493 to 1.391
(K). Three things that night shows, and one it does not:

- **The suspect rule's z > 5 does not transfer to a high-S/N night.** On McDonald
  2015-12-01 (S/N 160-1050) it flags 61 of 346 rows under either solver, 58 by
  z > 5 alone, piled into the chi Tau frames: frame 0115 (S/N ~1000) has median
  z 5.0 (H) and 5.5 (K) and 29 flags, while the two S/N ~200 frames sit at
  median z 1.0-1.3 with one flag each, both in H. z grows with S/N where the model's own error dominates, so an
  absolute threshold measures S/N, not failure. The neighbour rule flagged only
  H124. The test is now 4x the frame's own median z (2026-12-20): 5 flags on
  that night, all H124 (z 4-5x frames at ~1), and none in K. On DCT 2018 it
  still flags all nine failed H117 rows of the no-blaze L-BFGS-B run (29-42x
  their frames) and H104 of frame 0084.
- **With the blaze the constant continuum term binds.** `continuum_0` (bound +-2,
  not the rule's `continuum_bound`) ends on its bound in 138 of 248 H rows with
  TRF against 81 without the blaze, mostly at +2; its median is +1.45 because the
  even Chebyshev terms do not average to zero over the order. Rows on the bound
  fit no worse (median z 1.19 against 1.28), so it costs nothing measurable here.
  **The bound is a symptom, not the problem** (2026-12-20, `--continuum-constant-bound`,
  order-rule `continuum_constant_bound`, default 2 as before). At +-20 nothing binds
  `continuum_0` (median +1.48, at most +4.2), but `continuum_1` takes its place on
  its +-5 bound in 148 of 248 H rows (41 before), the objective drops by more than
  0.5 in 54 H and 4 K rows, and nothing a user reads moves: median z by 1e-4,
  water by at most 0.011, the effective transmission by a median 0.07% of the
  noise (at most 4.5%), unconverged rows 12 and 6-7 either way. The cause is the
  continuum's axis: Chebyshev over the whole order, [-1, 1], while the fitted
  pixels span a median 1.3 of those 2 units (48-60% of the pixels) and the
  continuum varies by only ~0.18 in log over them. Degree 9 on part of its axis
  is ill-conditioned -- large coefficients that cancel inside the fitted span and
  explode outside it (the 1e10 extrapolations the array blanking hides). The
  bounds act as a weak regularizer. Mapping the axis to the fitted span would
  condition it, at the cost of changing `TelluricModel.predict`'s continuum axis
  and every reader that rebuilds it; not done.
- **TRF holds on a second epoch.** On McDonald 2015-12-01 it leaves 6 H and 1 K
  rows unconverged against L-BFGS-B's 48 and 54, at the same median z, in 71-75%
  of the wall time. Every large column change between the two solvers (K74, K94, up to
  2.2 in log scale) is a row L-BFGS-B left unconverged and TRF fitted lower.
- **TRF is the default since 2026-12-20**, after the A0V source too: on DCT 2018
  with `--stellar` it left 8-12 rows unconverged against 62-84, at the same median
  z (1.411-1.416 K, 1.336 H) in 67-70% of the wall time. Over eight band-nights
  (DCT 2018 with and without the blaze, McDonald 2015-12-01, the A0V source) the
  rows where TRF ends higher than L-BFGS-B moved z by at most +0.022 and a log
  column by at most 0.04. Its one weakness there was a stellar velocity walking
  along a flat direction, which `stellar_velocity_min_chi` now pins. `--solver
  lbfgsb` reproduces earlier runs; a record without `solver` used L-BFGS-B. The
  runs behind this, the velocity rule, the catalogue-velocity test, the wide
  constant bound and the suspect rule re-scored on every run
  (`suspect_current_rule`) are in `docs/igrins_defaults_2026-12-20.json`
  (`benchmarks/igrins_night_report.py`).
- **`--solver lm` fits an order's frames together on the GPU** (opt-in since
  2026-12-20): a bounded Levenberg-Marquardt under `lax.while_loop`
  (`tellurix.fit_orders`), every stage of an order's frames one call
  (`fit_frames`; `fit_one` is `_prepare_frame`, the stages and `_finish_frame`).
  A warm DCT 2018 night takes 96 s (K) and 116 s (H) against TRF's 211 s and
  300 s, at the same median z and unconverged counts within the run-to-run scatter
  on the same eight band-nights (`docs/igrins_device_solver_2026-12-20.json`). It
  does not reproduce TRF iterate for iterate: along the continuum's ill-conditioned
  direction (McDonald H104) or in a barely constrained CO2 column (H116, H118) it
  can end elsewhere, by up to 0.66 in objective. A stage's `seconds` is the
  batch's time shared equally (`batch_seconds`, `batch_frames` alongside), and the
  batch is padded to the run's frame count so a failed frame compiles nothing new.

**`--jitter proportional` is opt-in and not the default** (variance sigma^2 +
(j model)^2, a fractional error; `OrderObjective(jitter=)`). Tried on DCT 2018,
2026-12-19, against the constant jitter. With the blaze (TRF) it is no better
anywhere: median z 1.217 against 1.216 (H) and 1.419 against 1.391 (K), with 64 H
and 73 K rows worse by more than 0.05 and none better. The losses are the deep
orders (H121-124, K86-93), because a jitter that vanishes where the model is dark
weights line cores the model misses. It also leaves more rows unconverged, and K
CO2 scatters twice as much from frame to frame (0.016 against 0.008). Without the
blaze it fixes H117 under L-BFGS-B (z 56 to 0.95) but breaks H104 of frame 0084
(z 127) and H99 of frame 0108 (z 52), with 116 rows unconverged against 87. The
blaze with a constant jitter is the only setup with no outright failure on this
night.

**What is left after blaze and pattern depends on the night's S/N, and some of
it on the epoch -- do not generalize from one night**
(`docs/igrins_residual_structure.md`, `analyze_igrins_residual_structure.py`).
At S/N ~150 (DCT 2018) line-free pixels fit at z = 0.98 (H) and 0.83 (K) and the
wiggles show only after binning. At S/N 400-900 (McDonald 2015-12-01 and -03)
line-free pixels fit at 2.4-4.6 sigma, carried by three things. (1) **Bad
pixels that recur between nights**: under 15 pixels, frames share their
residual at r ~ +0.87 in H, and half of that is the top 1% of pixels -- isolated
columns that spike on every night (95% shared between the two 2015 nights,
92-94% with DCT 2018, fewer on later nights), not lamp, telluric or stellar.
**Mask them** with another night's spike pixels (`pixel_scale_spikes`): it does
as well as subtracting that night's template and never hurts where a template
does (K from DCT 2018). (2) **A detector patch noisy in some exposures**: H
columns >~1536 over H106-H120 at z 15-26 in one frame, at the same place on both
2015 nights; K columns ~130-640 over K80-K83 -- not count level, not OH, not
telluric; needs the 2-D frames. (3) **The 2.75-2.80 cm-1 etalon fringe** (n*d 1.8 mm): in H it is
~0.15% on both epochs with a phase common to all frames; in **K in 2015 it is
~1% (lamp to 2.2%), four to six times DCT 2018's, and its phase changes between
pointings**, so a template from other frames can double the damage and it must
be fitted per frame (K 0054: 3.30 -> 1.94 sigma). The blaze's filters copy
17-32% of the lamp's fringe into the star. **A fit cache (npz) runs in
ascending wavenumber, `IGRINSOrder.pixel` in ascending wavelength** -- map a
cached array to detector columns by wavenumber, never by position.

`NightCalibration` (`night.py`) carries per physical order the standards'
median dry columns, LSF and velocity zero point, water as a time series, and the
response pattern taken over *all* the standards -- a science frame is none of
them, so no leave-one-out, but the 51-pixel smoothing guard still applies. The
science fit refits **one velocity shift and one water scale per frame**, the
median over orders, and never keeps per-order water, which chases a target's
lines. Held-out standards of DCT 2018 fit at 0.9-1.1 sigma that way. The
check that matters is **H against K**: both bands measure the same water, so
their frame shifts must agree -- to 0.005-0.006 rms on held-out standards
once the K airmass is right (the 0.018-0.021 first measured was mostly the
header defect), 0.009 at worst for four more standards, and 0.022 for the
worst of six line-rich targets, an M dwarf -- and a disagreement past 0.02 is
flagged. It caught the zenith-
angle header defect below before anything else did, because a fit absorbs a
slant-path error into the columns and its residual does not move.
`validate_igrins_transfer.py` builds its calibration through the same class,
so the transfer test tests the production code.

`fit_igrins_standard.py` takes **several `--spec` frames at once** and loops
orders outside, frames inside. That is worth 70% of the runtime and is specific
to this instrument: within a night the PLP uses one wavelength solution, so
order N covers a bit-identical wavenumber range in every frame (measured spread
across ten frames: 0.0000 cm-1), and across nights it moves at most 0.16 cm-1
against a 5 cm-1 grid margin. Everything expensive -- grid, lines, opacity,
precompute, and both XLA compilations -- therefore belongs to the order, not the
frame. Profiled before this: 13.1 s of a 31.7 s order-frame was compilation
(4.9 s gradient, 8.2 s Hessian), the Hessian half invisible because `fit_order`
computed the covariance unconditionally and the lazy `jax.hessian` compile
landed on stage 1. `OrderObjective` now takes flux, mask, uncertainty and the
zenith angle as jit **operands** rather than captured constants, so one
executable serves every frame; `rebind` checks the wavelength grid and source
match first, and `fit_order(covariance=False)` lets the intermediate stages skip
the Hessian entirely. Do **not** add warm-starting across frames: it would pull
each fit toward its neighbour and shrink the very frame-to-frame scatter the
airmass ladder measures.

Three things differ from the Arcturus driver and all three are load-bearing.
The instrument is the **default Gaussian**, not `BoxcarFTSInstrumentProfile` --
a grating spectrograph's LSF is the fitted `lsf_sigma_kms` itself, so there is
no MOPD to measure. `pixel_integration` is `"simpson"`, because IGRINS pixels
integrate while the FTS point-samples. And `igrins_spectral_order` **normalizes
the order** to `continuum_level`: the continuum's constant term is a log flux,
so raw PLP counts put it near 10, its bound has to span the counts scale, and
L-BFGS-B's rescaling onto that bound drives the continuum to zero (measured:
220 sigma against 2.7). The continuum degree is 9, not 3 -- an order spans
77-96 cm-1 and carries the blaze.

The dominant residual is a **repeatable instrument response**, not the line
spread function. |residual| in continuum units triples between the middle third
of an order and the last sixth, and by the same factor in orders with no
telluric absorption at all. Across a night it is the *same* pattern: 56-76% of
each frame's residual variance is common to all ten frames of five different
stars over airmass 1.07-2.50, its amplitude does not grow with airmass, and it
is fixed in detector coordinates (stars separated by tens of km/s could not
correlate at r~0.7 unshifted). `leave_one_out_patterns` (`igrins.py`) measures
it per order from a night's frames and the driver runs **two passes**: fit,
build each frame's pattern from the *others*, divide flux and uncertainty by
1 + pattern, refit. Dividing the data equals multiplying the model, so the
forward model is untouched. Worth 1.9 to 1.30 sigma on the H ladder, 1.8x in
runtime, and it needs at least five frames.

**Two guards, and the second is the one that is easy to miss.** Never build a
frame's pattern from that frame -- it would fit that frame's noise. And always
smooth the pattern (`--pattern-smooth-pixels`, default 51): leave-one-out does
nothing about a systematic *every* frame shares, and our own telluric model
error is exactly that, since every frame looks through the same sky with the
same line list. Measured: the unsmoothed pattern's high-frequency component
correlates with absorption depth at r = +0.44 and scales with how much
absorption an order has, while the smooth component correlates at +0.05.
Splitting orders by whether they have lines shows what each half is worth --
line-free orders go 2.16 -> 1.34 sigma smoothed and 0.80 unsmoothed, absorbing
orders 2.28 -> 1.94 -> 1.02. The extra in absorbing orders is the line list.
Running with `--pattern-smooth-pixels 0` reports 0.80 sigma instead of 1.30 and
makes the residual meaningless as a test of the telluric model.

Two things that looked like the cause and are not: the continuum coefficient
bound was binding on 218 of 248 order-frames yet loosening it changes the
residual by 0.01 sigma (it is 5.0 now so `at_bound` stays meaningful); and the
fitted LSF really does narrow by 10-33% along an order, but freeing it per
segment is worth a median 1.02. `throughput_floor` is back to 0.25 -- it used to
carry the red edge and no longer has to.

Fitting with `--stellar <a0v npz>` adds a **stellar stage** (`stages_for()`):
these are different A0V stars with radial velocities tens of km/s apart, so
`stellar_velocity_kms` must be fitted or the Brackett lines land in the wrong
place. Fitted velocities repeat per star to 1-2 km/s, which is a check the flat
source cannot give. The A0V ladder fits 41% more H pixels than flat+mask,
including the Brackett cores, and the residual moves by 0.03 sigma.

`mask_hydrogen_kms` is 600 and that is **too narrow**: measured against the A0V
model, a Brackett line is still 6-8% deep at that offset, and only reaches 1% by
±1800 km/s. It does not show in the residual -- the degree-9 continuum absorbs a
broad wing -- so it biases the continuum and the columns instead, by a few
percent. Widening it is not the fix: ±1800 km/s is ±880 pixels per line and
leaves 269 pixels of an order. Use `--stellar <a0v npz>`, which lifts the mask
entirely and keeps 60% more pixels at the same residual. The bias is common to
every frame of a night, so it cancels in an airmass slope but not in an absolute
column.

Three nights are fitted: DCT 2018-12-20 (~2 mm PWV), McDonald 2017-04-20
(~10 mm, and the only one that exercises the degF/inHg branch end to end) and
DCT 2016-12-08 (~7 mm). With first-exposure airmasses they gave CH4 slopes of
+0.010, +0.046 and -0.027 per unit airmass (chi-squared 7.7 on 2 dof), CO2 the
same, and a 3.5-sigma dependence on time of night; **that was the exposure
sequence's airmass** (below), and with sequence airmasses the three agree at
chi-squared 0.6 (CO2) and 2.0 (CH4), weighted slopes -0.0016 and +0.0006. Separately, the response
pattern **is** stable: DCT 2016 and 2018 agree at median r = +0.943 across 26
orders, their difference only 34% of the pattern, so nine tenths of it belongs
to the instrument rather than the night. The
wetter night fits about 1.4x worse at *every* transmission level, not only in
deep lines, which points at the water continuum and the weak-line forest rather
than at line depth alone. Two operational lessons from it: an order that is
opaque end to end (2.0 um CO2 at high water) is now skipped rather than writing
a NaN row (`minimum_reliable`); and the precipitable-water seed should be within
about a factor of two of the truth, because `precompute_opacity` linearizes
self-broadening about the profile's own water and a x1.7 scaling sits outside
the +-25% it is built for. (Reseeding did not improve this night's residual, so
that was not the limit here.) Do not choose it by eye: `igrins_site_profile.py`
reads a night's frames and fills in all three of `make_site_profile.py`'s
surface arguments, taking the column from the dewpoint via
`precipitable_water_mm` -- an exponential profile with an *effective* 1.4 km
scale height, which is not the 2.0 km the layer profile uses and is calibrated
on three nights. Worst case 1.6x against 2.0x by hand.

`scripts/era5_site_profile.py` replaces the analytic profile with a real one
from ERA5, writing the same CSV with the same layer edges so only T(z) and q(z)
change. It anchors at the **station pressure from the frame's own header** and
integrates upward, which is why the 0.25-degree cell's orography (1844 m where
DCT is at 2360 m) does not matter. Measured: ERA5's water column agrees with the
fitted one to 0.4% and 4.5% on the two DCT nights, and the real lapse rate is
4.5-8.3 K/km against the assumed 6.5. It **reduces CO2's inter-night
inconsistency to borderline** (chi-squared 8.2 to 5.7 on 2 dof, p 0.02 to 0.06;
it read 6.8 to 3.4 before the zenith-angle fix) but does not fix CH4 and does
not improve the residual at all. The strongest reason to use it is coverage: 31%
of the archive (Gemini South from 2020) carries no weather cards, and ERA5 needs
only a position and a time. Two backends -- ARCO-ERA5 on Google Cloud needs no
credentials and costs 150 MB a profile because its chunks are global; CDS needs
`~/.cdsapirc`, charges by fields (times x levels x variables) and is 4x faster
and 1.5 kB a profile once batched, with a limit near 8,000 fields a request.

The response pattern belongs to the **spectrograph, not the telescope or the
night**: IGRINS moved McDonald -> DCT -> Gemini South, its order centres agree to
0.04 nm across four nights spanning 2016-2021, and the patterns correlate at
median r = +0.89 to +0.95 for every pair, including McDonald 2017 against Gemini
South 2021. One master pattern captures 74-88% of each night's own. So a single
pattern measured once can serve nights with too few standards and the science
targets, which have none.

ERA5 also supplies the **station pressure** via `station_pressure_from_era5`,
matching the header's `BARPRESS` to 0.2% on the three nights that carry it.
That is what makes the no-weather nights work at all, since the column has to be
anchored somewhere; `--anchor auto` prefers the header and falls back.

**A PLP spectrum is a sequence of exposures; its header is one of them**
(GitHub #1, `docs/igrins_a0v.md` "What moves the well-mixed columns",
`analyze_igrins_dry_systematic.py`). The catalog's `FILES` lists 4-10
exposures combined into one spectrum, up to 37 minutes, while `DATE-OBS`,
`DATE-END` and `ZDSTART/ZDEND` describe the first; at airmass 3 a setting star
gains 9% of air over the sequence. Uncorrected, every gas in the exposure is
scaled by that factor -- CO2 and CH4 in H and K moved together by up to +-6%,
which read as inconsistent airmass slopes between nights and a "time of night"
trend; the fit absorbs it into the columns and the residual never moves.
**Run `igrins_pointing.py --spec ... --sequence --write all` on every night
before fitting**: it writes `pointing.json` with the mean-airmass zenith
(`sequence_zenith_angle_deg`), the overhead taken from the catalog's `JD`, which
is the sequence midpoint (24-46 s per exposure; DCT 2018's JD is off by a
constant 241 s, so it falls back to the archive's 38 s). Predicted against the
measured factor: r = 0.995 and 0.992, slope 0.97 and 1.09, no free parameter.
Done for DCT 2018, McDonald 2017 and DCT 2016 (`seq_*` runs); everything else
-- ERA5 runs, calibrations, master pattern, transfer and science runs, Gemini
2021, McDonald 2015 -- still has first-exposure airmasses. `--dry-shift` was
this effect seen from the science side and may now be unnecessary; measure it.
Ruled out on the way, do not redo: blaze, fringe, veiling, a per-frame
atmosphere, nonlinearity, the response pattern, a water/dry trade
(`--fix-columns-from` pins species at a record's per-order night median).
That script reads only `record.h5`; **the K run directories still hold the pre-zenith-fix shard summaries** (`*.s0_summary.json`)
beside the refit's merged ones. Read a run's summaries with
`tellurix_igrins.summary_paths`, never a bare glob: it drops shards a
whole-frame summary superseded (the ladder, residual-structure, review-export
and run-comparison scripts use it; the committed reports were checked and did
not change).

An airmass ladder is confounded by its targets: a night observes few stars, each
over a limited airmass span. On the DCT night chi Cap is the only target above
airmass 1.82. `analyze_igrins_ladder.py` reports `leave_one_object_out` for this
reason. Quote a slant-path bound only over the range several stars cover.

`igrins.py` reads the RRISA reduced products. Two of its rules exist because
the archive is not self-describing. `surface_conditions` normalizes the weather
cards from the `TELESCOP` card -- McDonald is degF/inHg, DCT is
sea-level-reduced hPa, Gemini South is station hPa, and nothing in the file says
which -- then checks the result against the site's hydrostatic expectation and
raises past 8%, so a convention change fails instead of placing the observatory
at sea level. And the PLP's own `MASK` is **not** used (it flags 56% of H and
76% of K by its own flattening criterion); the throughput cut at a quarter of
peak, on the *smoothed* flux, is ours and is asymmetric because the blaze
roll-off is. `reduced_log.csv`'s `AM` column writes `-1` for missing and carries
impossible values -- the airmass comes from the header. And the header's *end*
cards are not always the exposure's: in 9 of 111 archive files, all K band,
`ZDEND`/`HAEND`/`DATE-END` describe another frame (`DATE-END` precedes
`DATE-OBS` in most), while the H file of the same exposure and every `ZDSTART`
are right. Averaging a foreign `ZDEND` moved the K slant path by up to 6% --
including the airmass-3 top of the McDonald ladder and a DCT 2018 calibrating
standard -- so `zenith_angle_deg` uses `ZDEND` only if the sidereal rate over
the exposure could have produced it, and `ZDSTART` alone otherwise. Every K run
fitted before this fix carries at least one such frame. **McDonald 2015 breaks
both rules further.** Its weather is Celsius and station hPa where 2017 is
Fahrenheit and inHg, so `Site.alternatives` lists both and `surface_conditions`
keeps whichever the frame's own numbers support (hydrostatic pressure, and
temperature/dewpoint/humidity agreeing by Magnus); four -1 cards are missing
weather. And 12 of its 13 frames carry a zenith distance that is -1 or 2-24 deg
wrong, with the catalog's RA/Dec empty or wrong too: `scripts/igrins_pointing.py`
resolves the target by SIMBAD name, computes the zenith distance from geometry
(`geometric_zenith_angle_deg`, 0.2 deg from the header on every later night) and
writes a `pointing.json` beside the frame, which the reader prefers and records
as `zenith_source`. Run it in check mode on any new night before fitting.

**An IGRINS order is named by its physical echelle order, never its row.**
`H109`, `K71`; `order(109)`; `--orders 109`; the record's `order_number`. Row
position means nothing across files: K ships 24, 25 or 26 rows depending on the
reduction, the PLP's `invert_order` reverses rows for wavelength-ascending
output, and a custom extraction range drops the WAT cards altogether.
`identify_orders` takes the order from each WAT2 `specN` entry's `beam` field,
matching entries to rows **by wavelength, not position**, checks every match
against `IGRINS_ORDER_CENTRES_UM` (centres repeat to 0.15 nm across 2014-2021;
neighbours are 11 nm or more apart), and falls back to that table alone when
the cards are missing or describe other rows -- which is not hypothetical: the
test fixture was cut from a 28-order frame, kept its WAT, and so read as orders
98-99 when its rows are 100 and 109. `order_source` records which path named
the rows. Products written before this named orders by row (`H05`,
`order_index`); `scripts/migrate_igrins_order_names.py` relabels them from each
frame's own header, checks every renamed npz against the order's wavelength,
and is idempotent. The PLP's own reader and writer for these cards are in the
untracked `igrins_aux/`, for reference only.

What the two bands can measure, from the peak vertical optical depth reached
anywhere in an exposure: H2O and CO2 and CH4 yes; CO and N2O peak at 0.115 and
0.125, just under the 0.15 the ladder analysis requires; **O2 is exactly zero in
both bands** and is not measurable with this instrument at all, its near-infrared
bands being at 0.76 and 1.27 um. `analyze_igrins_ladder.py` merges H and K of one
exposure, and merges order-shards of one band, by the date and frame number in
the filename -- sharding one band by order needs `--summary-suffix`, or every
shard writes the same per-frame summary and they overwrite each other.

`scripts/generate_payne_zero_a0v.py` synthesizes the A0V source, in Payne Zero's
own environment for the same reason the Arcturus one does. Its metadata reports
`atmosphere_converged: false`, and at 9,500 K the hydrogen lines are the whole
spectrum, so this was expected to be the weak link -- measured, it removes a
factor of six from the residual inside the Brackett windows and leaves 2.33
sigma, at the floor the rest of the band reaches. Use `--stellar flat` when the
point is to measure the atmosphere, since it depends on no stellar model at all;
use the A0V model to recover the 22% of H-band pixels the hydrogen mask discards.

**A science frame's telluric model can come from the night's standards, but not
by interpolation alone** (`scripts/validate_igrins_transfer.py`,
`docs/igrins_transfer.md`). Held out one at a time over five night-bands, a
standard given the others' per-order columns and LSF, and water linear in time,
fits within 2-9% of its own full fit in the median, but absorbing orders are
40-90% worse at the 90th percentile and the correction is off by 1.2-1.8x the
noise: water moves on timescales the standards do not sample (13% between
standards 42 and 78 minutes apart). Adding **one velocity shift and one water
scale per frame** -- the median over orders -- recovers nearly all of it: under 2%
in the median, 0.3-0.8x the noise in absorbing orders. The water error is the
frame's, not the order's (0.04-0.08 in log column before the frame shift,
0.009-0.014 after), and H and K measure the same shift independently at
r = +0.95-0.97, so it can be measured in whichever band the target's lines spoil
less. With a target's own lines injected (`--inject`, Arcturus at +37 km/s),
**per-order water becomes unsafe** -- each order's is pulled by its stellar
lines -- while the per-frame scale survives with a ~2% floor: biased -1.5% in H
and +1.8% in K, so the bands disagreeing by ~3% is the warning sign. Clipping
pixels 3 sigma below the model (`--clip-sigma`) fixes H and not K, whose CO
blends and weak-line forest never cross the threshold. Separately, the
per-order `stellar_velocity_kms` rails at +-60 in 42% of the *full* fits'
order-frames in a pattern set by the order, not the star: each order's offset
from its frame's median repeats across four nights (H115 +45, H119 +39, H106
-24 km/s) and follows whether its Brackett line sits at an edge of the usable
pixels, where one wing is fitted against a degree-9 continuum. The free shift is
absorbing a wing mismatch -- measured without the blaze. **With the lamp blaze
(2026-12-20) the velocity barely matters to the product**: held at each star's
Gaia DR3 velocity less the barycentric correction on five DCT 2018 frames, z
moved by a median 0.001 (worst H107 +0.07), the correction by 0.2-0.7% of the
noise, and the water by under 0.01 except H111 (+0.10-0.13, further from its
frame). **A fitted A0V velocity is not the star's**: against Gaia every
sensitive order keeps its own offset (K82 ~+10, H103 ~-5, H109 ~-10, H107 ~+40
km/s). The velocity is now fitted only where the star can tell
(`stellar_velocity_sensitivity`, order-rule `stellar_velocity_min_chi` 3: the
fit moves by under 3 sigma when the A0V model is shifted to either bound, after
a degree-9 continuum takes what it can) and held at 0 elsewhere -- on DCT 2018
202 of 246 K and 92 of 270 H order-frames, recorded per row as
`stellar_velocity_fitted` and `stellar_velocity_chi`; a record without them
predates the rule and fitted it everywhere. That took the rows on the +-60 bound
from 53-81 to 15-16 in K and from 75 to 44 in H without moving z (median 0,
worst H124 +0.06) or the correction (median 0.1-0.3% of the noise). The rows
still on the bound (H101, H111, H114, H121, K78, K84, K92) are the sensitive,
biased orders. `--stellar-velocity-kms <json>` holds given frames at given
velocities, a diagnostic for when catalogue velocities exist
(`docs/igrins_a0v.md`, "With the lamp blaze").

**`--line-coupling`** (`StandardFitSettings.line_coupling`, recorded in the
run's settings, physics and record config, restored from a calibration's config
by the science fit) applies AER's first-order CO2 line mixing. On DCT 2018 it
takes K89, the 2.0 um band centre, from z 1.97 to 1.68 in all ten frames, costs
1-3% in K86 and K92 at the band edges -- where tellurix still matches LBLRTM's
coupling to 0.03-0.06%, so the loss is AER's, not ours -- does nothing in H, and leaves every CO2
column and airmass slope within 0.0016 -- it is not the per-night systematic
(`docs/igrins_a0v.md`, "Line coupling on a real night"). Off by default.

## Science products: two things learned while building the targets page

- **The clip mask is saved** (`clipped` in each npz of a `--clip-sigma` run).
  It cannot be recomputed afterwards: it is cut against the unclipped model, and
  the final continuum, refitted without those pixels, sits higher and flags about
  1.7x as many (3.3% against 2.0%).
- **A science run does not reproduce to the last digit, and the clip amplifies
  it.** Three runs of frame 0059 on the published calibrations (2026-12-20, two
  with the same code and a warm cache) gave frame water shifts up to 9e-4 apart in
  H and 4.5e-4 in K, with two to four `--clip-sigma` pixels flipping between runs
  -- the GPU's last-bit differences decide a pixel sitting at the 3-sigma line,
  and a flipped pixel moves the clipped shift. The corrected spectrum moved by
  under 0.05 sigma on reliable pixels. Compare science runs at that tolerance,
  not bit for bit.
- **A science run is stale once its calibration is rebuilt.** The first
  `science_dct2018*` products predated the K calibration rebuilt after the
  zenith-angle fix; rerun, the water shifts moved by at most 4e-4 and the
  corrected spectra by a median 0.001 of the noise, but nothing had flagged it.
  Compare the run's mtime with its calibration's before trusting one. And with a
  target model in the source slot, pass `--stellar-velocity-kms` (now recorded in
  the settings): from 0, LkCa 15's H98, H102 and H123 settle 40 km/s from the
  star. `science_dct2018_model/` holds one record per target
  (`record_0059_{H,K}.h5`, `record_0092_{H,K}.h5`), because two runs into one
  `--record` path overwrite each other.
