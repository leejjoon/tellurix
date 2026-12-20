# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`tellurix` (repo directory `lblrtm/`) is a
differentiable JAX forward model for terrestrial (telluric) absorption in
high-resolution spectra such as IGRINS. It wraps ExoJAX opacity calculators
with a layered atmosphere, slant-path transmission, an instrument model, and a
bounded MAP fitter. LBLRTM 12.17 is the accuracy reference, not a runtime
dependency — LBLRTM is only executed offline to produce fixtures and
correction templates.

The repository is a uv workspace of three packages under `packages/`, each
with its own `pyproject.toml`, source and tests:

- `tellurix` (`packages/tellurix/`) -- the core: forward model, opacity,
  continua, fitter, stellar source, run records, species scans, site profiles
  from the AFGL atmospheres it ships (`site_profile.py`, `afgl/`), the
  upper-bound quality rule (`quality.py`), and the LBLRTM reference tooling.
  It knows no instrument.
- `tellurix-fts` (`packages/tellurix-fts/`, import `tellurix_fts`) -- FTS
  atlases: `atlas.py` (Arcturus), `nso.py` (NSO Kitt Peak solar atlases),
  `ils.py` (MOPD measured from the spectrum), `window.py` (the window fit of the
  solar atlases and, since 2026-10-29, the Arcturus atlas: `WindowSettings`,
  `prepare_window`, `fit_window`).
- `tellurix-igrins` (`packages/tellurix-igrins/`, import `tellurix_igrins`) --
  `igrins.py` (RRISA reader), `night.py` (night calibration), `flat.py`
  (lamp-flat blaze), `standard.py` (the per-order fit: `StandardFitSettings`,
  `build_order_context`, `fit_one`, and the order rule `ORDER_RULE`).

Code that more than one script needs lives in a package, never in `scripts/`:
no script imports another. A fit takes a frozen settings object and a
`tellurix.DataPaths` -- where the AER line files and MT_CKD are, either
`DataPaths.bootstrapped(checkout)` (what `bootstrap_lblrtm.sh` builds) or
`DataPaths.downloaded()` (what `tellurix-download-data` fetches) -- never an
argparse namespace or the repository root. The scripts are the command lines:
they parse arguments, build those two objects from this checkout, and write
the summaries and records. A run's order rule is its own copy
(`StandardFitSettings.order_rule`); restore a recorded run's rule by building
one from its `config`, never by mutating `ORDER_RULE`, which is read-only.

The root `pyproject.toml` is not a package (`tool.uv.package = false`): it
installs all three, editable, into one `.venv` for what stays at the top level
-- the pipeline `scripts/`, `benchmarks/`, `docs/`, `data/`, and `tests/` for
what spans packages. A package's tests read only their own fixtures, under `tests/data/` beside
them, so they run from any directory. Tests of the repository's own data or
scripts (the AFGL profiles, a script's defaults) belong in the root `tests/`.
Three profiles in `packages/tellurix/tests/data/profiles/` are copies of
`data/profiles/` and are inputs, not products; the two validation reports there
(`aer_co_validation.json`, `native_mt_ckd_validation.json`) are written in place
by `validate_aer_co.py` and `validate_mt_ckd.py`.

The direction is one way: an instrument package imports `tellurix`, never the
reverse, and neither instrument imports the other.
`tests/test_package_boundary.py` enforces it, including imports inside function
bodies. Put new instrument-specific code in its package, not in the core, and
import those names from their package (`from tellurix_igrins import
read_igrins_observation`) -- the core does not re-export them. A new
dependency goes in the `pyproject.toml` of the package whose code imports it.

## Commands

```bash
UV_CACHE_DIR=.uv-cache uv sync --dev --extra gpu   # environment (.venv, Python 3.12, JAX 0.11)
# Plain `uv sync --dev` REMOVES the CUDA wheels and leaves jax CPU-only; the extra is
# what keeps the GPU working, and every fit driver defaults to --platform gpu.
UV_CACHE_DIR=.uv-cache uv run pytest          # full suite, ~3 min on CPU, no external data needed
UV_CACHE_DIR=.uv-cache uv run pytest packages/tellurix-igrins   # one package
UV_CACHE_DIR=.uv-cache uv run pytest packages/tellurix/tests/test_model.py::test_name   # one test
```

Always prefix with `UV_CACHE_DIR=.uv-cache`; the default cache location is not
used in this project. Set `JAX_PLATFORMS=cpu` to keep test/benchmark runs off
the GPU. A fit driver run in the background with its output redirected to a log
needs `PYTHONUNBUFFERED=1`, or the log stays empty until the run ends; pin one
job per GPU with `CUDA_VISIBLE_DEVICES`.

## Instrument notes -- read the one you are working on

Most of what this project has learned is about particular data, and it lives
beside the package for that data rather than here. These files are not loaded
automatically when you work on a script, because the scripts are in the
top-level `scripts/`: read the relevant one before changing or running anything
it covers.

- `packages/tellurix-fts/CLAUDE.md` -- the Arcturus atlas and the NSO solar
  atlases: `fit_arcturus_*`, `fit_fts_*`, `measure_*_ils`, `measure_line_depth_ratios`, `fit_baker_telluric`,
  `analyse_baker_telluric`, `diagnose_baker_residuals`, `vet_baker_line_corrections`, `build_line_strength_table`, `rebuild_*`,
  `export_atlas_*`, `export_photatl_*`, `export_spectra_hdf5`,
  `export_transmission_hdf5`, `scan_*`, `generate_payne_zero_{arcturus,solar}`,
  `build_arcturus_notebook` and `docs/arcturus_walkthrough.ipynb`, the sibling
  project and the solar products it is asking for, rerunning and promoting a solar
  run (`merge_fts_shards`, `compare_fts_runs`), and the O2 checks (`compare_o2_*`,
  `o2_*`, `fit_atlas_o2` for the IAG and Wallace 2011 flux atlases), and the IAG
  co-add fit (`fit_fts_batch --iag --coadd`, `make_iag_coadd`, `score_iag_against_baker`, `compare_iag_nir_file5`), and the Kurucz et al. 1984 flux atlas (`fit_fts_batch --fluxatl`, `make_fluxatl_coadd`), and the solar coverage figure (`plot_solar_coverage` -> `docs/solar_coverage.{png,json}`).
- `packages/tellurix-igrins/CLAUDE.md` -- IGRINS: `*igrins*`,
  `download_rrisa_standard`, `era5_site_profile`, `generate_payne_zero_{a0v,star}`,
  the night calibrations under `data/calibration/`.
- `docs/review_page/CLAUDE.md` -- the claude.ai review pages and their
  exporters, for both instruments.

Benchmarks and the offline LBLRTM workflows. All need `./scripts/bootstrap_lblrtm.sh`
to have been run first; `benchmark.py` and `validate_mixed_precision.py` use only the
AER line files it downloads, the rest also execute the LBLRTM binary:

```bash
UV_CACHE_DIR=.uv-cache uv run python benchmarks/benchmark.py --platform cpu --output benchmarks/results/cpu.json
UV_CACHE_DIR=.uv-cache uv run python benchmarks/benchmark_fit.py   # staged-fit cost -> docs/precomputed_opacity_results.json
UV_CACHE_DIR=.uv-cache uv run python benchmarks/compare.py baseline.json candidate.json
UV_CACHE_DIR=.uv-cache uv run python scripts/run_lblrtm_reference.py      # rebuild the core test fixture
UV_CACHE_DIR=.uv-cache uv run python scripts/build_lblrtm_correction.py   # rebuild data/corrections template
UV_CACHE_DIR=.uv-cache uv run python scripts/validate_aer_co.py           # writes packages/tellurix/tests/data/aer_co_validation.json
UV_CACHE_DIR=.uv-cache uv run python scripts/validate_mt_ckd.py           # writes packages/tellurix/tests/data/native_mt_ckd_validation.json
UV_CACHE_DIR=.uv-cache uv run python scripts/validate_mixed_precision.py [--resume]
UV_CACHE_DIR=.uv-cache uv run python scripts/attribute_lblrtm_gap.py      # reads run_corrections -> docs/lblrtm_gap_attribution.json
UV_CACHE_DIR=.uv-cache uv run python scripts/compare_lblrtm_layers.py     # LBLRTM given tellurix's layers -> docs/lblrtm_identical_layers.json
UV_CACHE_DIR=.uv-cache uv run python scripts/compare_layering.py          # ERA5 + AER lines, ~20 min GPU -> docs/layering_comparison.json
```

## Two toolchains

- `.venv/` — the `uv` Python environment for the package.
- `.conda-lblrtm/` — a conda-forge gfortran/netCDF-Fortran toolchain used only
  to build LBLRTM/LNFL. Never mix the two. `scripts/bootstrap_lblrtm.sh` creates
  it, clones and builds LBLRTM 12.17 + LNFL, downloads AER Line File 3.9, and
  runs LNFL to make `data/lblrtm/run_lnfl_igrins/TAPE3`.

Scripts hardcode the bootstrapped paths relative to the repo root:
`data/lblrtm/LBLRTM/lblrtm_v12.17_linux_gnu_sgl`,
`data/lblrtm/run_lnfl_igrins/TAPE3`,
`data/lblrtm/LBLRTM/data/absco-ref_wv-mt-ckd.nc`,
`data/lblrtm/AER_Line_File/aer_v_3.9/line_files_By_Molecule/`.
All of `data/lblrtm/`, `data/databases/`, `data/corrections/`, and
`benchmarks/results/*` are gitignored — only compact fixtures under
each package's `tests/data/` and JSON reports under `docs/` are committed.

The fitted results -- run records, night calibrations, the species-scan cache
under `data/corrected/`, `data/calibration/` and `data/scans/` -- are not in
git either. They are published as a GitHub release asset (tag `results-<date>`) and pinned by
`data/results_manifest.json` (the archive's sha256 and every file's), and
`scripts/results_archive.py fetch` puts them back at the paths every script and
doc uses; `check` compares the tree with the manifest. A run that writes a new
product changes the tree, not git: when results are worth publishing, `pack`
a new archive with `--release results-<date>`, commit the manifest, and attach
the archive to a new release of that tag (`gh release create`).

The package was `jax-telluric` until 0.2.0. The import is now `tellurix`, the
console script `tellurix-download-data`, and the environment variable
`TELLURIX_DATA`; `download.py` still honours `JAX_TELLURIC_DATA` and a non-empty
`~/.local/share/jax-telluric` so an existing download is not orphaned. Records
written before the rename carry `physics["jax_telluric"]` rather than
`physics["tellurix"]` -- that is the honest provenance of those runs and nothing
reads the key back, so it is left alone.

For installed users, `tellurix-download-data {mt-ckd,aer-lines,hitran-h2o,all}`
(`download.py`) fetches SHA-256-pinned copies into `$TELLURIX_DATA` or
`~/.local/share/tellurix` -- all but `hitran-h2o`, which builds
`hitran/h2o_pressure_shift.npz` from whatever HITRANonline serves and records the
edition and date (a checkout keeps it in `data/databases/hitran/`).

**H2O pressure shifts are HITRAN's by default, not AER's** (`tellurix.hitran`;
`AERLineDatabase(pressure_shift_table=...)`, `DataPaths.pressure_shift_table`).
AER v3.9 gives some 0.8-1.1 um water lines a shift of the wrong sign
(docs/solar_fit_plan.md §4q). Every fit setting and driver takes
`h2o_pressure_shift` / `--h2o-pressure-shift {hitran,aer}`, and every record states
it with the table's SHA-256. A reader that rebuilds a record takes
`.get("h2o_pressure_shift", "aer")`: a record without the key predates the choice.
The LBLRTM comparisons (`compare_lblrtm_*`, `validate_aer_co`,
`build_lblrtm_correction`, `attribute_lblrtm_gap`) stay on AER's, because LBLRTM
reads AER's; so do the synthetic checks (`validate_fts_fit`, `validate_arcturus_fit`),
which fit their own model back.

**Per-line strength factors are opt-in** (`tellurix.LineStrengthTable`,
`AERLineDatabase(line_strength_table=...)`, `--line-strength-table`): measured from
observed spectra by `scripts/build_line_strength_table.py`, because where AER's strengths
are wrong HITRAN2024 agrees with it (docs/line_intensity_corrections.md). A record
states the table with its SHA-256; a reader that rebuilds one takes
`recorded_line_strength_table(physics, checkout / "data/line_strength")`, None for a
record without the key, and a held-out test builds its table without the fit it scores.

## Architecture

The forward model is composed from three duck-typed seams declared as
`Protocol`s in `model.py` — `OpacityBackend`, `ContinuumBackend`, and
`CorrectionBackend`. Anything satisfying them can be swapped in, which is how
tests run without spectroscopic data.

```
AtmosphereProfile (types.py)      layered, top-to-bottom, validated in __post_init__
        +
OpacityBackend                    ExoJAXOpacityBackend (exojax_backend.py) -> OpaDirect /
                                  SparseCoreDirect (direct.py) / OpaPremodit;
                                  ArrayOpacityBackend for fixtures
        + optional ContinuumBackend  MTCKDWaterContinuum (mt_ckd.py), ReferenceWaterContinuum
        + optional CorrectionBackend LBLRTMOpticalDepthCorrection (corrections.py)
        ->
TelluricModel (model.py)          .transmission()  = exp(-sum_layers tau / cos z)
                                  .predict(order, params) adds velocity/stretch, LSF
                                  convolution, Simpson pixel integration, Chebyshev
                                  log-continuum
        ->
fit_order (fit.py)                L-BFGS-B over jax.value_and_grad, bounded and rescaled
```

### What a fit costs

XLA compilation happens once per distinct jitted function and costs seconds,
while one evaluation costs milliseconds, so a staged fit is dominated by how
many times it compiles. Two seams exist for that, and both drivers use them:

- `OrderObjective(model, order, continuum_size)` compiles once over the *full*
  parameter vector and is passed to `fit_order(..., objective=...)` for every
  stage. Bounds, the free set, and the rescaling stay outside the compiled
  function, which is why they may change between calls. Without it `fit_order`
  builds a fresh `jax.jit` closure per call and recompiles the same graph.
- `TelluricModel.precompute_opacity()` evaluates the line-by-line kernel once
  and carries it as fixed arrays, expanded to first order in the
  self-broadening partial pressure (`LinearizedOpacityBackend`) -- the only
  route a fitted parameter takes into the kernel, and a weak one. Column scales
  stay free and differentiable. `self_broadening="frozen"` drops that term and
  is 23x less accurate in maximum error (70x in rms); a fit using it must be
  repeated from its own result.

Measured together: 61 s to 3.3 s for a three-stage fit, 8.1x end to end
including the precompute, with fitted parameters agreeing to 1.8e-5.

The least-squares solvers need not leave the device: `fit_order(...,
solver="lm")` and `fit_orders` (several observations of one order, vmapped) run a
bounded Levenberg-Marquardt as one `lax.while_loop` (`levenberg_marquardt.py`),
bounds and free set as operands; on an IGRINS night it does TRF's work in a
quarter of the stage time (`docs/performance.md`). Keep a parameter whose step
points out of the box held, not clipped -- clipping it is what lost IGRINS K95.

A third, for many profiles on one grid: `jax.jit` bakes every array a function
closes over into its program, so a second profile on the same window compiled the
objective afresh and the persistent cache (`tellurix.compiled.enable_compilation_cache`,
`.jax-cache/`) never hit. `OrderObjective` now traces once and takes the model's
arrays as operands (`hoist_constants`): the second profile loads it, 2.2 s to
0.06 s on the Baker et al. fits, objectives unchanged to the printed digits. **Do
not do the same to the opacity precompute.** With temperature and pressure as
operands the sparse kernel's out-of-range `lax.cond` can no longer be resolved at
compile time, and the dense Direct fallback is compiled and given memory: 0.54 GB
to 4.6 GB a window, and slower.

Two traps follow from this. **Never call the forward model eagerly on a live
opacity backend** — an uncompiled kernel dispatches operation by operation and
one call costs more than the whole fit (measured: 37 s of a 57 s page). For
final products, call `precompute_opacity(fitted_parameters)` instead: refreezing
at those parameters is *exact* there, because the expansion's offset from its
own reference is zero, and it reuses the evaluator cached on the model. And
**`velocity_step_kms` is the same for every page** at a fixed resolving power
and sampling, which is what makes one grid spacing shared across the atlas.

### Two margins, not one

`constant_velocity_grid(..., margin_cm1=25)` pads so that outside lines
contribute their wings — a property of the *line list*. The grid only has to
cover the window plus what the model reaches back for (LSF kernel, Doppler
shifts, instrument edge padding), under 2 cm-1 anywhere in this atlas. Sharing
one margin put 70% of every grid where there is no data, and 90% on the narrow
2 micron pages. Select lines over `(v1, v2)` with the wide margin, then cut the
grid with `trim_wavenumber_grid(grid, v1, v2, 5.0)`, which trims rather than
regenerating so the samples keep their spacing *and* phase. 3.3x fewer grid
points atlas-wide; maximum pixel-flux difference 2.5e-4 against 5.5e-3 noise.

`select_significant_lines(database, profile, species, budget)` is available and
off by default: it discards the weakest lines whose bounded contributions sum to
`budget` of optical depth, which bounds the transmission error by the same
amount. It buys little once the opacity is precomputed — see
`docs/performance.md` for when it does.

Observed data and the stellar source enter through two adapters: an instrument
reader such as `tellurix_fts.atlas`
(`read_arcturus_page` / `arcturus_spectral_order`, a self-contained reader for the
Hinkle, Wallace & Livingston 1995 IR atlas) and `stellar.py` (`StellarSpectrum`,
`prepare_stellar_source` — resample onto the model grid, broaden, normalize).

A source spectrum may be given on the pixel grid (`SpectralOrder.source_flux`) or on
the model's high-resolution grid (`source_flux_model_grid`); only the latter can
represent structure narrower than a pixel, and only it activates the separate
`TelluricParameters.stellar_velocity_kms`. `InstrumentProfile` is a fourth seam:
the default is the built-in Gaussian, and `BoxcarFTSInstrumentProfile` applies an
unapodized FTS sinc by FFT (a truncated kernel is invalid for a sinc at any width).
`pixel_integration="point"` turns off Simpson pixel averaging, which is wrong for
point-sampled FTS data.

A spectrum averaged over several observations (the IAG solar atlas: nine days, each shifted
into the solar frame) is `CoaddedTelluricModel` (`coadd.py`). It is a `TelluricModel`
whose `transmission` is the weighted mean over components (one per profile) and their
`CoaddNode`s, each node with its own zenith angle and velocity. Each node is moved by a
Fourier phase ramp, which is exact where a cubic shift is not for a line under three samples
wide. `predict`, `OrderObjective` and `precompute_opacity` work on it unchanged. It
**ignores the zenith angle it is given**, and it has no single `vertical_optical_depth`
(that raises). Code that rebuilds a single `TelluricModel` from a record will silently
fit the wrong thing for a co-add run (`physics["coadd"]` set).

Line data reaches ExoJAX through `AERLineDatabase` (`aer.py`), a minimal
HITRAN-shaped adapter over AER 100-character per-molecule line files (it
exposes `nu_lines`, `logsij0`, `gamma_air/self`, `n_air`, `delta_air`,
`qr_interp`, `dbtype="hitran"`). The files carry no index, so it builds one per
file in numpy — offset, molecule id and wavenumber of every possible record —
memory maps the file and caches both by path, size and mtime. That index is a
**superset**: anything it cannot classify with certainty stays a candidate and
the ordinary per-line parser still makes every accept/reject decision, which is
what keeps it byte-identical. Keep that property if you touch it. Note AER
right-justifies the molecule field (`" 2"`, not `"02"`); reading only two-digit
forms silently matches nothing and is *slower* than no index at all. LBLRTM inputs/outputs live in `lblrtm.py`
(TAPE5 writer, subprocess runner) and `reference.py` (binary TAPE12 reader for
the GNU single-precision build, resolution degradation, `compare_transmission`
metrics). `io.py` loads CSV layer profiles and TelFit/RFM MIPAS level profiles.

### accuracy_mode

`TelluricModel(..., accuracy_mode=...)` selects the physics, and the
constructor enforces a strict combination matrix:

- `"fast"` (default) — lines only, plus an explicitly supplied `continuum`;
  a `correction` is rejected.
- `"mt_ckd"` — exactly one of `continuum` (runtime `MTCKDWaterContinuum`,
  differentiable across pressure/temperature/abundance) or `correction`
  (only its isolated H2O self/foreign terms via `mt_ckd_optical_depth`).
- `"lblrtm_corrected"` — requires a `correction` and forbids `continuum`;
  adds the continua plus per-species empirical line residuals and the fixed
  reference background. Valid only for the exact profile and grid the template
  was built for; `validate()` re-checks the profile and
  `validate_opacity()` refuses a backend without `pressure_shift=True` when the
  template needs it.

### Performance path

`SparseCoreDirect` subclasses `OpaDirect` and statically splits line/grid pairs
into a compact core list, keeping ExoJAX's exact formulas and branch selection.
Outside its configured temperature (default 150–400 K) or pressure bounds it
falls back to full Direct via `jax.lax.cond`.
Nothing of shape (line, grid) is stored: ExoJAX's dense offset matrix and the
core/wing test are exact functions of two 1-D vectors and are recomputed inside
the kernel, which cut what the calculators hold from 426 MB to 1.8 MB and the
opacity compile from 22 s to 4 s on the Arcturus window, bit-for-bit. Keep it
that way — `packages/tellurix/tests/test_direct.py` asserts no 2-D array survives construction.
The kernel is compute-bound, not bandwidth-bound, so steady state is unchanged.
XLA now fuses the whole wing sum into one reduction and never materializes it,
so **`layer_chunk_size` is obsolete**: peak memory is the same at every chunk
size while chunking multiplies compile time (40.8 s at chunk 2 against 8.0 s
unsplit). Both drivers default to no chunking; the option remains for a grid
fine enough to break that fusion. Do not reach for `vectorize_layers=False`
either — a Python layer loop unrolls the whole calculation per layer (24 s
chunked against ~400 s looped). A JVP through `xsvector` is worse than both:
`vmap` turns the out-of-range `lax.cond` into a select that evaluates the dense
fallback branch, which is why `precompute_opacity` uses a central difference.
`mixed_precision=True` evaluates only the asymptotic wing value and its
derivative in float32 — the JVP is algebraically rewritten to avoid the
catastrophic float32 cancellation in ExoJAX's identity. Coordinates, cores,
line physics, accumulation, and the whole instrument model stay float64.
`line_coupling=True` adds AER's first-order (Rosenkranz) line mixing in
`direct_sparse`, read from `lncpl_lines` (`AERLineDatabase(line_coupling=
DataPaths.line_coupling)`); LBLRTM applies it to about half the CO2 lines near
2 um, and it is the whole of what separated the two codes there
(`docs/lblrtm_corrected_mode.md`). Off by default. Its Im w uses a custom JVP:
differentiating Algorithm 916's series directly stores every term.
`pressure_shift=True` adds HITRAN `delta_air` shifts scaled like LBLRTM's
RHORAT (`delta_air * P/1 atm * 296 K/T`); ExoJAX 2.5 omits these, so it is
opt-in to keep the default numerically identical to ExoJAX.
`speed_dependence=r` (`WindowSettings.speed_dependence`, `--speed-dependence`)
gives a species' lines a quadratic speed-dependent Voigt, Gamma2 = r Gamma0, exact
via two Faddeeva evaluations and a cancellation-free asymptotic series for their
difference; off by default, and LBLRTM has none. Two traps it hit: XLA keeps every
intermediate of a complex (or long real) series over (line, grid, layer) -- 34 GB
on one Baker window -- so its wing is real arithmetic summed in blocks of lines
under `lax.scan` (2 GB); and a fallback `lax.cond` on anything the precompute passes
as an operand (the self pressure) becomes a select under `vmap` that evaluates the
dense branch every call, so the self-pressure bound is not checked.

## Conventions

- `tellurix/__init__.py` enables `jax_enable_x64` at import. Import
  `tellurix` **before** ExoJAX so calculators are built in float64. The
  instrument packages import `tellurix` first in their own `__init__` for the
  same reason. It also turns off XLA's CPU YNNPACK fusion through `XLA_FLAGS`
  (JAX 0.11: 2x the gradient's memory and 1.3-2x slower without it,
  `docs/performance.md`), which only takes effect if `tellurix` is imported
  before the first computation.
- Public data classes are frozen dataclasses/NamedTuples that validate and
  normalize in `__post_init__` (species names uppercased, arrays coerced,
  physical ordering checked) and raise `ValueError` with a short message.
  Follow that pattern rather than validating at call sites.
- Atmosphere arrays are ordered top-to-bottom: pressure edges increase,
  altitude decreases. Wavenumber grids are strictly increasing and evenly
  spaced in log wavenumber (constant velocity step) — `constant_velocity_grid`
  builds them with padding for line wings.
- Profiles are built with LBLRTM-style weighted layers by default
  (`site_profile.weighted_layers`; `--layering centre` reproduces the profiles
  made before 2026-10 byte for byte). A weighted CSV carries a `pressure_bar`
  column, `AtmosphereProfile.mean_pressure_bar`, used by lines and continua
  alike; without it lines keep the geometric mean of the edges and continua the
  arithmetic mean, so old records reproduce. Copy a profile with
  `dataclasses.replace`, never field by field, or that pressure is dropped.
  The choice is worth under 0.2% after a fit (`docs/layering_comparison.json`).
  ERA5 fetching and layering are `tellurix.era5` (the `era5` extra, which the
  workspace installs); `era5_site_profile.py` is only its command line.
- Units are in names: `_bar`, `_hpa`, `_cm1`, `_km`, `_kms`, `_k`, `cm2`.
- Comments explain *why* (a numerical or LBLRTM-compatibility reason), not what.
  Keep that density; the existing comments are load-bearing.
- LBLRTM is the regression reference, not the truth. Whether a physics change
  is *better* is judged against the observations, under the guards in
  `docs/validation.md`, "Beyond LBLRTM" -- an open item to revisit, with the
  candidate physics and the proposed scorecard.
- Accuracy and performance claims are backed by a committed JSON report under
  `docs/` plus a prose companion (`docs/validation.md`,
  `docs/performance.md`, `docs/lblrtm_corrected_mode.md`,
  `docs/mixed_precision_validation.md`). `packages/tellurix/tests/test_lblrtm.py` asserts on
  `packages/tellurix/tests/data/aer_co_validation.json` and `packages/tellurix/tests/data/native_mt_ckd_validation.json`,
  so regenerating those reports requires a working LBLRTM build. Update the
  numbers in README/docs prose whenever a report is regenerated.
- `mt_ckd.py` carries an AER copyright notice; keep it with any derived code.
- `FitResult.covariance` now inverts the objective's actual Hessian over the
  parameters that were free and not on a bound (`_uncertainty` in `fit.py`) --
  under `solver="trf"` the expected Hessian, `OrderObjective.fisher_information`,
  built from the Jacobian with no Hessian compile (columns within 2% of the
  Hessian's on an IGRINS K night, correlations typically within 0.02 and at
  most 0.1, the jitter's own
  error not comparable); the
  old `hess_inv` value was a line-search byproduct and was out by two orders of
  magnitude. It is a *formal* covariance and still must not be quoted as an
  uncertainty — it assumes independent pixel errors, and this residual is
  dominated by correlated stellar error, so it comes out 3–9x too small
  (measured: 0.76% formal on the water column against 6.5–9% of sub-window
  scatter). Use `FitResult.correlation` for degeneracies, which survives a wrong
  noise model, and an empirical study for an actual error bar.
- A run's product is its HDF5 record (`packages/tellurix/src/tellurix/record.py`), not the
  `.npz` arrays, which are a cache. `docs/using_the_corrected_spectra.md` is the
  user-facing guide -- point a consumer there, not at the development records in
  `arcturus_fit.md` or `igrins_a0v.md`. `scripts/export_spectra_hdf5.py` packs a
  run into one self-contained file readable with h5py alone (15.8 MB for the whole
  atlas against 127 MB of npz); it is gitignored and produced on demand, and it
  names the correction operator `effective_transmission` so the unconvolved-
  transmission trap is hard to fall into from the file. `write_record` takes `key_fields` naming the
  columns that identify a row -- `("page", "epoch")` for the atlas, `("frame",
  "order")` for an IGRINS night -- and `extra_columns` for what the shared
  schema has no place for. A file written before that was configurable reads
  back as `("page", "epoch")`, so the superseded `fit_arcturus_batch` records
  still work. Two traps when adding a pipeline: an order's parameter vector is not
  the run's when the species present depend on the window, so remap each row's
  sigma and correlation into the union rather than assuming one length; and
  `ils_fingerprint(None, ...)` is the built-in Gaussian branch, for a model with
  no `InstrumentProfile` object. A record's `inputs` hold paths as the run saw
  them, and runs made in a git worktree recorded that worktree's absolute path,
  which no longer exists: find an input by name and hold it to the recorded
  `*_sha256` (`analyze_igrins_dry_systematic.py` does this for the profile).
  `scripts/rebuild_arcturus_page.py --check` reconstructs a page from a
  `fit_arcturus_batch` record (the run superseded on 2026-10-29) alone and agrees
  to 1e-13. It shares no code with the fitting driver on
  purpose — an independent reconstruction is the evidence; calling one function
  twice is not. Keep it that way.
- Commit subjects are short imperative lines with no body (`Add native JAX
  MT_CKD continuum`).
