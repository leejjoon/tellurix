# CLAUDE.md -- tellurix-fts

Notes for the Fourier-transform spectrometer pipelines: the Hinkle, Wallace &
Livingston Arcturus atlas and the NSO Kitt Peak solar atlases. The package
(`src/tellurix_fts/`) holds the readers and the solar window fit
(`window.py`); the drivers that run them are in the repository's `scripts/`, and
the core's notes -- commands, architecture, what a fit costs, conventions -- are
in the root `CLAUDE.md`.

## The Arcturus atlas pipeline

**The promoted atlas run is `fit_fts_batch.py --arcturus`** (2026-10-29; the command,
scores and limits are in `docs/arcturus_fit.md`, "The solar-era refit"): the solar
window fit (`fit_window`) on whole pages, one job per page and epoch, with the solar
settings -- clean-pixel telluric fit, coupling both ways, O2 CIA, HITRAN shifts, the
`step3_iter1` strength table, width x1.00 -- plus one AFGL 1994 profile per epoch
(`--epoch-profile`), a sinc at R = 115,700, zenith 0 and each epoch's stellar velocity
bounded within 5 km/s of its readme value. Its record and `.npz` are in
`data/corrected/atlas/`. What it taught:

- **Summer has no data below 2014 cm-1**: those 22 pages ship zeros, and a job whose
  epoch is all NaN is skipped, not failed. 598 rows, not 620.
- **Shard by page** (`--shard` does in Arcturus mode): both epochs share a window, so
  sharding jobs runs every species scan twice. `merge_fts_shards.py` keys rows on
  (v1, epoch) and resume on `job_key`.
- **The `.npz` is not in page units**: `flux` and the model arrays are over the window's
  99th percentile, `observed_raw` is raw, and all run in ascending wavelength.
  `arrays_in_page_units` is the one conversion; the spectra export and the review
  exporter use it.
- **`--minimum-snr` reaches the fit** through `WindowSettings.minimum_continuum_snr`;
  ab2119_ (26 sigma) needs 20. Rows that failed stay in the summary and `--resume`
  skips them: drop them from the summary to refit.
- **Below 2200 cm-1 Payne Zero's CO lines are ~25% too weak**: every page refuses the
  clean-pixel fit (over 60% stellar line), the continuum settles 1-5% low, and telluric
  CO or O3 rails on a few pages. The winter stellar velocity sits near -30.5 km/s at both
  ends of the atlas against -26.1 elsewhere (the superseded run found it too), so the
  5 km/s bound is touched on 5 pages. Left as is on 2026-10-29, by the user's choice.
- **The transmission export** groups a page's two rows by line coupling too (the epochs
  can choose differently) and writes `/profile_<epoch>`.

Everything below in this section is the **superseded** `fit_arcturus_batch` pipeline,
kept because the walkthrough notebook, `rebuild_arcturus_page.py --check` and the paper
figure `fig_arcturus_pages.py` follow it. Its record and arrays are in
`data/corrected/superseded_pre_solar_era/atlas/` (out of the results archive from
results-2026-10-29; results-2026-10-26 has them), and every tool listed defaults there,
so none can overwrite the promoted run. It needs the AER
line files and the MT_CKD file from `bootstrap_lblrtm.sh`, but not the LBLRTM binary:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/measure_atlas_ils.py          # FTS MOPD per page/epoch
UV_CACHE_DIR=.uv-cache uv run python scripts/make_site_profile.py          # site + epoch atmosphere CSV
UV_CACHE_DIR=.uv-cache uv run python scripts/validate_arcturus_fit.py      # synthetic checks L0-L2
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_arcturus_page.py --stellar <npz>
UV_CACHE_DIR=.uv-cache uv run python scripts/fit_arcturus_batch.py         # resumable, whole atlas
UV_CACHE_DIR=.uv-cache uv run python scripts/trim_atlas_summary.py         # -> docs/arcturus_atlas_summary.json
UV_CACHE_DIR=.uv-cache uv run python scripts/rebuild_arcturus_page.py --page ab5000_ --epoch summer --check
```

`docs/arcturus_walkthrough.ipynb` is the end-to-end explanation of that pipeline
-- every component on one page, then the same thing across all 598 -- and it is
**generated, not hand-edited**, so the prose and the code stay in one reviewable
file. Rebuild and re-execute it after changing anything it describes; the
committed copy carries its outputs so it renders without being run.

```bash
uv run --with nbformat python scripts/build_arcturus_notebook.py
CUDA_VISIBLE_DEVICES=0 uv run --with nbformat --with nbconvert --with ipykernel \
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 docs/arcturus_walkthrough.ipynb
quarto render docs/arcturus_walkthrough.ipynb --to html   # standalone page, gitignored
```

Quarto reads the stored outputs rather than re-executing, so render it *after*
`nbconvert --execute` or it will publish stale figures. Verified with Quarto
1.10.18: 4.06 MB self-contained HTML, all 20 figures embedded with their
`#| fig-cap:` captions, the table of contents and the MathJax equation intact,
no warnings.

It runs the real `fit_arcturus_page.py` on ab5000_ rather than reimplementing
it, which is what makes it a test as well as a document: the live fit reproduces
the committed record's 3.61 sigma to 3.62. Notebook tooling is deliberately not
a project dependency -- `--with` keeps it out of the lock, the same way
`era5_site_profile.py` takes `--with aiohttp`.

The batch driver writes its full summary to `data/corrected/superseded_pre_solar_era/atlas/summary.json`
(gitignored — 1.6 MB at atlas scale, mostly per-page timings and a per-stage
optimizer log). `trim_atlas_summary.py` reduces it to the 0.39 MB record under
`docs/`, keeping the window, the fitted parameters and the quality numbers, and
lifting per-page fields that never vary into `settings`.

Both fit drivers default to `--precompute-opacity` (see *What a fit costs* in the root `CLAUDE.md`);
`--no-precompute-opacity` restores the exact-kernel-per-iteration path and is
the control to reach for when a fitted value looks wrong.

## The sibling project, and the solar work it is asking for

`/home/jjlee/work/differentiable_stellar_spectroscopy` is where the observed
spectra come from and where this package's output goes. Its
`docs/solar_data_status.md` (2026-09-26) names **running this package on a solar
atlas as "the single highest-value piece of data work available"**, for a reason
that is this package's own result handed back: the NSO solar atlases ship a
telluric column *at atlas resolution*, which can only mask, and cannot be
multiplied inside a convolution. The deliverable would be the solar analogue of
`data/corrected/arcturus_transmission.h5`.

`docs/solar_atlases.md` here is the survey -- what the data is, the traps
measured on disk, and which of their documents to read for detail. Do not
duplicate their content into this repository; they are the authority. The
first thing to know supersedes much of the rest: **`photatl` is
`ftsspec_901218_5`**, rescaled per page as `gain * file 5 + offset` to 0.06
sigma of file 5's noise, so it has file 5's air mass (1.985) and refitting it is
refitting file 5. Its product, `photatl_corrected.h5`, is built from the file-5
fit by `scripts/export_photatl_from_ftsspec.py`; the one thing photatl adds is
the authors' zero level, which zeroes saturated cores and measurably improves
the fit only across 5298-5402 cm-1, whose four pages the product therefore takes from
a fit of photatl itself (`--patch`, `docs/solar_fit_plan.md` §4j). The telluric
lines also put the wavelength scale +141 m/s red, against the +260 m/s solar
lines gave them. **`niratl`** (8900-13600 cm-1) is independent data and is fitted
page by page: air mass 1.10 from the O2 A-band, its own sinc (FWHM 0.01859, not
photatl's 0.01753 -- pass `--fwhm-cm1`), the June 1983 profile and the `nir`
Payne Zero band; products `niratl_corrected.h5` and `niratl_transmission.h5`
(§4k). Its residual reads ~76 sigma only because its noise is 5x lower than
file 5's; in flux units the fit is as good. The 1983 raw pair
`ftsspec_830626_{2,3}` (8516-20735 cm-1, to 482 nm) is fitted too (§4l). Header air
masses are **Kasten & Young 1989** at the Sun's position -- recomputing them from the
UT times reproduces every header to 0.02 -- which is how `_3`, whose header prints
`?.??`, gets 3.53 -> 2.64 (pass `--airmass 3.085`). **Its B-band O2 columns are ~5%
high relative to its A-band, and that belongs to this file pair** (§4n, closed
2026-10-05): not the line list (AER's B-band is 2.4% *above* the lab CRDS intensities),
not widths or line shape (weak and saturated lines want the same excess), not the
temperature profile, water, zero level or fitted line-spread width; the IAG atlas and
Kitt Peak 1989 (`scripts/fit_atlas_o2.py`) both give the lab's weak-line B/A ratio. Do
not quote that pair's B-band columns. niratl's air mass, from the A-band, is 1.10 to
the ~2-3% the A-band line physics allow.
**`--stellar-broadening` (off by default) moves the solar lines' extra width off the
telluric lines, and buys little.** `stellar_broadening_kms` is a Gaussian on the model-grid
source alone; without it `lsf_sigma_kms` is the only free width and also broadens the
telluric lines. Refitting 14 niratl windows (81 isolated H2O lines, 2026-10-11): telluric
FWHM model/observed 1.056 -> 1.020, per-line correction misfit 0.522% -> 0.509% (better on
72% of lines), window rms unchanged. `lsf_sigma_kms` still settles at 0.27-0.66 km/s and the
source term at 0.05-1.7: the telluric lines want ~0.5 km/s beyond the 0.01859 cm-1 sinc on
their own, as Arcturus's sinc does (R 115,700 against 100,000). What over-corrects niratl's
water lines is their strength, line by line: observed/model equivalent width scatters
0.85-1.16 (p16-p84) over 481 lines, with a trend in lower-state energy of +12 +- 3% per
1000 cm-1 that a 4.5 K warmer profile reverses without narrowing the scatter.
Where it matters is the windows whose `lsf_sigma_kms` runs high. That Gaussian follows the
*window*, not the instrument: across niratl, Wallace 2011 and IAG fits of the same windows it
correlates at r = 0.75-0.97, so the solar model's mismatch sets it. Model water lines are
6-10% wider than observed at the median, and 40-56% wider where it exceeds 0.9 km/s. With
`--stellar-broadening` ph09900 went from 1.11 to 0.49 km/s. Do not pin it low instead: at
0.26 km/s the water lines come out 6% too narrow and the per-line misfit rises 0.52% -> 0.56%;
they want ~0.4-0.5 km/s beyond the sinc.
**That scatter is mostly the line list's.** The same lines measured in niratl's pages
fitted in the Wallace 2011 and IAG flux atlases (`data/corrected/solar/floor/`, 10822-13447
cm-1; other dates, another site and instrument) misfit together: per-line log(obs/model) EW,
window median removed, correlates at r = 0.70 niratl-Wallace (56 lines), 0.66 Wallace-IAG
(57), 0.40 niratl-IAG (105), with 8-12% rms shared. The shared part does not follow
intensity, gamma_air, E'' or depth (|r| <= 0.11): per-line errors, not a parameter law.
**O2's collision-induced continuum is ported from LBLRTM** (`tellurix.o2_cia`,
`--o2-cia`, validated to 0.13%, §4o). It barely moves columns -- the fitted Chebyshev
had been absorbing it; at 1.27 um, its strongest band, O2 moves by up to 8% but inside
its error -- but without it the corrected spectra keep its dimming, up to 9.3% at 1.27
um in photatl. **Every solar run and product was regenerated with it on 2026-10-05**
and promoted to the usual paths (`docs/solar_fit_plan.md`, "Done 2026-10-05"; the old
ones are in `data/corrected/superseded_pre_o2cia/`). "Open work" there lists the rest.
**The ~1% residual floor is mostly Payne Zero's, not the flux/intensity mismatch**
(§4p, `docs/solar_floor_split.json`): fitting niratl's pages in the Wallace 2011 and
IAG flux atlases (`scripts/fit_solar_floor.py`, readers in `tellurix_fts.flux_atlas`)
leaves 3.2% in solar lines against niratl's 3.8%, so the mismatch is 28% of the variance;
the rest is shared at r = 0.996 by the two flux atlases. Wallace's interferograms give
R 577,000 and 441,000 (regions 1, 2), not the paper's 676,000 and 698,000.
**H2O pressure shifts are HITRAN's (HITRAN2024) by default** (§4q,
`docs/h2o_pressure_shift_check.json`): fitted to niratl's own atmospheric column in 148
windows, AER v3.9's shifts want a scale of ~0.63 and leave lines it gives a positive
shift 4.6 mK off; HITRAN's want ~0.91 and leave 1.0 mK. Solar runs and records made
before 2026-10-13 used AER's; their records lack `h2o_pressure_shift`.
**niratl's lines are 11% broader than AER's, and a solar line can set the water column**
(§4r, `docs/niratl_correction_score.json`). `--pressure-width-scale 1.11` (H2O, O2; 1.06
for the 1983 pair, **1.00 for the 1990 files**, where any widening is worse --
`docs/kitt_peak_clean_trial.json`) and `--telluric-from-clean-pixels` (columns, velocity and
`lsf_sigma_kms` from pixels clear of solar lines, then pinned; three fits a window) took
niratl from 24 to 46 of 71 pages at or below the authors' own correction
(`scripts/score_telluric_correction.py`, the yardstick). A window more than 60% "solar
line" keeps the all-pixel fit, and a broad wing counts as line against the 3 cm-1 running
maximum; `--clean-envelope closing` follows the wing instead. It is opt-in and used only
in Wallace 2011's 11680 (Ca II 8542, 66% -> 19% masked) and 15220 (H-alpha, 83% -> 21%),
spliced into the x1.00 runs 2026-10-20 (the rows before are in
`data/corrected/superseded_wallace2011_trials/pre_closing_splice/`); it would also rescue 17 of the
June 1983 pair's 30 refused windows, not tried. **Since 2026-10-24 Wallace 2011 regions 1-2, niratl
and the June 1983 pair are fitted with per-line strength factors** (`--line-strength-table
data/line_strength/step3_iter1.npz`, `docs/solar_fit_plan.md`, "Done 2026-10-24"; old runs in
`data/corrected/superseded_pre_strength_table/`); a rerun of any of them must pass it, and the 1983
file 3 `--airmass 3.085`, which its record states and its file does not. **Wallace 2011 regions 1-2 at x1.00 were
promoted 2026-10-20** to `data/corrected/solar/wallace2011/` (records, npz and scores; median
flatness 0.61% and 0.60% on the authors' pixels against their 0.71%); the x1.05 trial and
the closing refits are in `data/corrected/superseded_wallace2011_trials/`. **Region 3**
(17400-22530 cm-1, 1989/10/01 #4) is there too, fitted 2026-10-20: air mass 1.23 and the
time come from the NSO archive header (`FTS_cdrom/FTS23/891001R0.004`; the paper gives
neither), the sinc is 0.0578 cm-1 (header RESOLUTN x 1.207 matches all three regions'
measured widths), the profile `kitt_peak_19891001_era5.csv`. Its water lines are 1-4%
deep against 2-4% of solar-model error, and a window-by-window fit drove water to its
x0.01 bound outside the 571 nm band, so water, velocity and `lsf_sigma_kms` were measured
on 17410-17500 (clean-pixel fits; log H2O 0.035, -0.36 km/s, 0.43 km/s) and **pinned**
for the whole region (`fit_fts_batch.py --pin`, recorded as `physics["pin"]`). 25 of 171
windows have a species above 1%; nothing does past 19900 at this air mass, so MT_CKD's
20000 cm-1 end never matters. Flatness on the authors' pixels at T < 0.99
(`score_telluric_correction.py --telluric-below 0.99`): 0.42% against their 0.52%, 4 of 6
windows at or below theirs; the 505 nm band is worse than theirs, from solar-model error. The refit is in
`data/corrected/solar/niratl/`, promoted 2026-10-18 (the old run is in
`data/corrected/superseded_pre_widthscale/`). The 1983 pair was refitted the same way at x1.06 and promoted the same day
(median flatness 1.44 -> 1.06% and 1.40 -> 1.00%). **Files 4 and 5 were refitted the same way at
x1.00 and promoted 2026-10-25** (file 5 0.853 -> 0.738%, now flatter than photatl's own
correction; file 4 1.275 -> 1.240%), with CO pinned in the six 2.3 um CO windows at the 4.6 um
windows' median, because there telluric CO sits under solar CO and the clean-pixel fit drove
it to its bound (rows carry `pin`; `docs/solar_fit_plan.md`, "Done 2026-10-25"). **They were refitted again and promoted 2026-11-09 with the water of the lowest 1 km scaled on its own** (`--lower-column-species H2O --pin H2O_LOW=`, file 4 -1.5703, file 5 -0.4659, and the four photatl band pages refitted with file 5's): one ERA5 profile serves both times of day and its boundary-layer water was what made the water cores too shallow (the sibling's Stage 0c failure); file 4 1.237 -> 1.047%, file 5 0.717 -> 0.707%, water-line core bias -1.6 -> -0.3% and -0.8 -> -0.4% (`docs/solar_fit_plan.md`, "Done 2026-11-09"; old run in `data/corrected/superseded_pre_lowcol/`). What stays behind is per-line
line-list error, mostly in the 0.89 um band. It repeats from fit to fit (r 0.82-0.92 across
Wallace 2011, the 1983 pair and niratl; `scripts/measure_line_depth_ratios.py` ->
`docs/line_depth_ratios.json`), so a per-line strength table could remove half of it --
proposed, not built: `docs/line_intensity_corrections.md`.
**Baker, Blake & Reiners 2020's telluric spectra test that without our solar model**
(`tellurix_fts.baker`, `scripts/fit_baker_telluric.py`, `scripts/analyse_baker_telluric.py`
-> `docs/baker_telluric_ratios.json`). They are Goettingen 2015-16 spectra with the Sun and
the iodine cell divided out by the authors; fitted with `stellar="flat"`, H2O and O2 only.
Three traps: the table's `v` is float32, off its exact linear grid by up to 1e-3 cm-1
(`baker_wavenumber_grid` restores it); 35 of the 106 distinct spectra appear in more than
one group, each copy divided by that group's solar model; and the site is below ERA5's
1000 hPa level on high-pressure days, which `station_pressure_from_era5` now extrapolates
up to 300 m. Profiles are `data/profiles/baker2020/goettingen_<hour>.csv`; the fits
(`data/corrected/baker2020/`) are measurements, not products, and are not in the results
archive. The per-feature ratio and offset are one definition for both
(`tellurix_fts.line_depth`). Result (2026-10-20, 53 spectra x 146 windows): the ratios
repeat at r 0.98, grow with air mass as a line-list error must, and match the solar fits'
at r 0.79, 155 of 164 large outliers in sign; Baker alone predicts the solar fits 1-1.5%
worse than the other solar fits do (`docs/line_intensity_corrections.md`). The run took
about an hour on one GPU at 12 workers: a fit is mostly CPU compilation, so run several
workers a GPU with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. What else could be common to every
spectrum (`scripts/diagnose_baker_residuals.py` -> `docs/baker_residual_causes.json`): their
iodine template is 0.5-1% of its depth too deep, so the analysis cuts pixels under it
(`--keep-iodine` does not); the E'' slope is each date's temperature, the strength slope
follows the width scale, and isolated lines show a speed-dependent shape (Gamma2/Gamma0 ~ 0.1)
that no strength table can fix. Refitted at x1.06 (`--pressure-width-scale`,
`data/corrected/baker2020_w106/`), Baker's spectra fit worse in 89% of windows and grow a
far-wing residual: the Kitt Peak width excess is not the database's. `--stack` runs the same
isolated-line stack on Kitt Peak fits; they are one spectrum each (60-160 lines, +-0.3%) and
cannot tell a wider instrument from wider lines. The SDV check in the same script puts each
isolated line's SDV change through the model's own grid and kernel: at Gamma2/Gamma0 0.09-0.13
it accounts for the whole core-and-shoulder residual (a = 1.03 +- 0.05 at 0.13). HITRAN 2024
lists no H2O Gamma2 above 6575 cm-1. Refitted with it (`--speed-dependence 0.13`,
`data/corrected/baker2020_sdv13/`), the stacked core residual halves but the window rms
improves only 0.6% at the median, and the free `lsf_sigma_kms` takes part of the narrowing
(0.23 to 0.35 km/s): marginal, so the option stays off (2026-10-22).
`scripts/vet_baker_line_corrections.py` (`docs/baker_line_corrections.{json,csv}`) decides which
ratios are line-list strength errors: the air-mass trend (weak lines), a joint fit of the
profile across spectra in optical depth (deep lines, where -eps/T and tau separate) and the
Kitt Peak ratios. 1576 of 1908 features are vetted, 22 have a fixed reduction artefact. Two
traps it found: Baker's quoted uncertainties are 2.1x too small and correlated over two
pixels, which errors from a pixel-independent fit must carry (x1.59); and the profile's rho,
with a fixed term and the width free, is a poor strength (0.07-0.35 against Kitt Peak) --
it detects, it does not correct.
**The IAG VIS flux atlas is fitted as a co-add** (`docs/solar_fit_plan.md` §4s,
`data/corrected/solar/iag/iag_vis.h5`, 2026-10-24). It averages nine days of 2014, each
package shifted into the solar frame, so its telluric lines are a mean of atmospheres
0.6 km/s apart. `fit_fts_batch.py --iag --coadd data/profiles/iag2014/coadd_vis.json`
builds a `tellurix.CoaddedTelluricModel`, one ERA5 profile a day with hour-long nodes
about transit (`scripts/make_iag_coadd.py`), and fits at zenith 0. A co-add ignores the
zenith it is given. Pass `--scan-column-ratio`, or the cached Kitt Peak scans (a fifth of
IAG's water) drop water from ~50 windows. `--iag` defaults to 2.2 samples per resolution,
because Payne Zero's visible grid cannot go finer. Baker et al.'s telluric-free IAG atlas
is the yardstick (`scripts/score_iag_against_baker.py`): on the 15 pilot windows the
co-add takes telluric pixels from 1.94% to 1.55% and deep ones from 3.70% to 2.94%; the
full run is 1.10% and 2.84% at the median. About half of that residual's variance repeats in our fits of Baker's single spectra (`scripts/attribute_iag_residuals.py`, §4s): model error Baker's empirical per-line fit absorbs. Only a third of it is the core strengths a strength table can fix; the rest is in wings and weak lines. Products of a co-add (2026-10-25): `export_transmission_hdf5.py` rebuilds the record's
`CoaddedTelluricModel` and writes the node-weighted mean with the days and nodes in `/coadd`
(no `/profile`); `export_atlas_corrected.py` packs a run over windows of one long spectrum, a
row per window; the review exporter reads the species split the windows saved.
`rebuild_fts_window.py` rebuilds `fit_fts_window.py` reports, which have no co-add.
**A solar record's window holds only its `free_species`**: the record stores 0 for the rest
of the run's union, and the transmission export built those in at full column until
2026-10-25 (up to 0.8% of fake absorption in file 5). Arcturus and IGRINS records keep every
species in the model, so there the union is right; the export tells them apart by the key
fields (`file`, `window`).
**The IAG NIR atlas is fitted the same way** (§4t, `data/corrected/solar/iag_nir/iag_nir.h5`,
2026-10-25): `fit_fts_batch.py --iag nir --coadd data/profiles/iag2014/coadd_nir.json`, six
days (`make_iag_coadd.py --setting nir`), sinc 0.00295 cm-1 from the paper's 204.5 cm MOPD,
2.0 samples per resolution and windows from 4366 (file 5's tiling). Its solar source is four
finer Payne Zero bands in `data/stellar/iag_nir/`, which `--iag nir` selects
(`--stellar-directory`); a band in `data/stellar/` would change every other fit's source.
Median flatness 1.19% (deep 2.32%). On file 5's pixels it is less flat than file 5
(`scripts/compare_iag_nir_file5.py`), but cut to file 5's sinc it is unchanged, and it carries
four times file 5's optical depth: per unit depth it is the better correction in 62 of 63
windows (rerun 2026-11-26 against the promoted file 5). Its saturated cores sit ~0.2% above zero, and at 7216 and 7336 the atlas has a
12-19% pedestal: do not use those windows. The flatness score's helpers, and the sinc
truncation, are `tellurix_fts.flatness`.
**The Kurucz et al. 1984 flux atlas (`fluxatl`) is fitted scan by scan** (§4u,
`data/corrected/solar/fluxatl/fluxatl_{109,111,113,115}.h5`, 2026-10-25). It is a page
directory in air wavelengths (`read_flux_atlas("fluxatl", dir)`, Edlén 1966) splicing eight
1980-81 McMath scans; Table 1 (`FLUXATL_SCANS`, from `kurucz2005/fluxscans.dat`) gives each
scan's date, MST times, air mass and R. `fit_fts_batch.py --fluxatl SCAN --coadd
data/profiles/fluxatl1981/coadd_scanSCAN.json` (`make_fluxatl_coadd.py`: one ERA5 profile, nodes
over the scan's two hours). Flatness 0.55-1.0% at telluric pixels; O2 +0.03 in every scan.
Scan 109 (501-577 nm) has water 1-4% deep, so, as for Wallace region 3, its water, velocity
and `lsf_sigma_kms` are pinned at its 571 nm band's values. **The authors' correction is
Kurucz's `irradrelwl.dat`** (from `sun/irradiance2005`, `read_kurucz_irradiance`, which flags his
hand-drawn straight stretches), not the `fluxatlas2005` files beside `fluxscans.dat`: those are
the scans before the division and still hold every telluric line. `score_telluric_correction.py
--authors kurucz2005` aligns it per page (about -0.1 km/s); it was released smoothed at three
times each scan's dispersion, so compare with `--smooth-fwhm-cm1` too. At one resolution ours
and his are level at telluric pixels (`docs/fluxatl_kurucz_score.json`).
**Which ranges have a correction, ours or anyone's**, is `docs/solar_coverage.png` (`scripts/plot_solar_coverage.py`,
every range read from the data and the promoted summaries, with `docs/solar_coverage.json`); rerun it after promoting a
solar run. ACE-FTS (Hase et al. 2010, 700-4430 cm-1; Bhusal et al. 2026, 1829-4440 cm-1; the sibling project's
`references/aux/`) is the only telluric-free reference beside our 2.25-5.3 um correction.
**The released solar products** are one `*_corrected.h5` (`export_atlas_corrected.py`) and one
`*_transmission.h5` (`export_transmission_hdf5.py`) per promoted run in `data/corrected/`, plus
`photatl_corrected.h5`; re-export both after promoting a run, and keep the user guide's "The
solar spectra" table (`docs/using_the_corrected_spectra.md`) in step with them.
Ozone's Chappuis band and NO2 are cross-section absorbers AER does not carry: the
corrected visible spectra keep their broadband dimming. **A column at its
upper bound makes a window unusable** -- the fit is absorbing the solar model's error
into it, 5-13% of fake absorption -- while one at the lower bound is harmless; the
transmission files flag the former per row (`column_at_upper_bound`) and the
corrected files mark it unreliable (`tellurix.quality`, §4m). The survey's original four points, as it wrote them: `photatl` (1.11-5.41 um, 87% overlap with the
Arcturus pages already fitted) **interpolates pixels where the sky is opaque**;
its **ILS is the weakest input in their programme** -- R = 300,000 quoted once
for four atlases, no MOPD, no apodization; its **wavelength scale is +260 m/s**
off two independent ACE atlases that agree with each other to 2 m/s; and the NSO
telluric atlases have **no loader** anywhere. Their W4.1 also found that telluric
lines can measure an instrument profile where stellar lines cannot, which is a
lever on the `lsf_sigma_kms` railing documented below and has not been tried
here.

Their status document cites our export under a stale name
(`arcturus_transmission_full.h5`); the file is `arcturus_transmission.h5` and
comes from the promoted record.

## Rerunning a whole solar run

How the 2026-10-05 regeneration was done; reuse it for any physics change.

- **The command is the record's own**: its `config` and `physics`, plus the change.
  Air masses the header lacks are passed (`_3` 3.085, file 4 4.73, niratl 1.10), the
  1983 pair takes `--v1 8530 --v2 20740` and `_3` `--scan-fwhm-cm1 0.04167`. Species
  scans are keyed on window, profile and scan settings, not on the fit physics, so a
  physics change reuses all of `data/scans/`; check a profile's sha256 has not
  changed first, or every scan reruns (~6 min a window).
- **Shards**: `--shard I/N` with a per-shard `--summary` and `--record`, one GPU each
  (`CUDA_VISIBLE_DEVICES`). Then `scripts/merge_fts_shards.py`, and the same command
  without `--shard` (on CPU is fine): `--resume` skips every window and writes one
  record. Two GPUs took 4 h for all five runs. Ask which GPUs are free -- the user
  shares the machine.
- **Check before promoting**: `scripts/compare_fts_runs.py old new --sigma`. Expect a
  few columns to move by percents with identical residuals in ill-conditioned windows;
  judge them against `sigma`.
- **Exports are CPU-bound** (a model rebuilt per window): a 1990 file's
  `export_transmission_hdf5.py` takes ~80 min on GPU or CPU alike. Run it on a GPU
  only if no fit worker holds that GPU -- a worker preallocates 75% and the export ran
  out of memory beside one. Exports record their source record's path, so export
  *after* moving the record to its final place.
- **Promote** by moving the old records, products and review bundles to
  `data/corrected/superseded_pre_<change>/` (gitignored, never packed) and the new ones
  to the canonical paths; then `results_archive.py check` should list exactly the
  replaced records, `pack --release results-<date>`, commit the manifest, push, and
  `gh release create` with the archive. A Zenodo mirror is wanted but no longer
  required (the test was relaxed 2026-10-05): Zenodo's GitHub integration archives
  only the release's source zip, so the tarball has to be added to that Zenodo
  version by hand, with the user's account, and its file URL passed to `pack` as
  `--mirror` (or written into the manifest's `mirrors`). `git push` over SSH fails inside these
  sessions (no agent); push over HTTPS with `gh auth git-credential` as the helper.

## The Arcturus record and its products

The Arcturus atlas is **not fetched by this repository**. Runs read it from a
sibling project (`differentiable_stellar_spectroscopy/data/atlases/arcturus/ir`)
and the record pins it by that absolute path plus a per-page sha256 -- which
catches a changed file, not a moved directory. It is Hinkle, Wallace &
Livingston 1995 (ASP, ISBN 1-886733-04-X; PASP 107, 1042), whose README asks for
a citation in any publication. The `ftp://ftp.noao.edu/catalogs/arcturusatlas/`
URL every paper cites is dead; start from
https://noirlab.edu/science/data-services/other. README.md and
`docs/arcturus_fit.md` carry the full provenance.

The promoted record (`data/corrected/atlas/arcturus_atlas.h5`) is the solar-era
refit above; it fits whole pages too. The superseded `fit_arcturus_batch` record was
the **full-coverage** run: `page_windows`
no longer trims the ~5 cm-1 the atlas pages overlap by, so every pixel the atlas
ships is fitted (822,928 against 636,444) and adjacent pages overlap in every
product. `--trim-overlap-cm1 2.5` restores the old tiling and reproduces the
trimmed record (`arcturus_atlas_trimmed.h5`, now beside it in the superseded directory).
The residual median moves 4.22 -> 4.48 sigma, which is the page edges being
harder, and the at-bound rate improves 21.6% -> 19.4%. **Nothing in the products
tiles now**, so concatenating adjacent pages double-counts. The duplication is
the point: the *data* differs between two pages over the same wavenumbers by a
median 0.0128 against a 0.0045 pixel sigma, because each page carries its own
scalar normalization, so the two copies are two reductions of one measurement
rather than one measurement twice -- do not average them, use them as a
consistency check. It works: ab6250_ landed on `lsf_sigma_kms` = 1.278 km/s
against its neighbour's 0.110 with twice the residual, and only the overlap
showed it.

A sharded run writes one record per process; `scripts/merge_atlas_records.py`
joins them at the HDF5 dataset level rather than through `write_record`, because
the row dtype packs the column scales into `log_column_*` fields and unpacking
them is where a merge would put a value in the wrong column. Splitting the
598-row record three ways and merging it back is byte-identical. It warns, and
does not refuse, when shards disagree on `ils_velocity_kms`: that array is
**not** a per-run constant, since `ils_fingerprint` sizes its grid from each
page's own sinc first zero and `write_record` keeps only the last page's, so
every row's `ils_profile` is on its own grid while one grid is stored. That is
true of a single-process run too.

The stellar source is **already continuum-normalized** and the pipeline throws
that away. Payne Zero ships `flux = flux_total / flux_continuum` (exact to
6.7e-16), sitting at 1.0 where there is no line, and `prepare_stellar_source`
then divides by the *median*, which replaces a physical zero point with an
arbitrary one 2.8% off and is why the fitted continuum sits below the data's
envelope. The divisor is a scalar exactly degenerate with `continuum_0`, so
`--source-already-normalized` changes nothing measurable -- reduced chi2
identical to four decimals, columns to five -- and moves the continuum from
0.9554 to 0.9833 on ab6225_. Both committed npz files also store `flux_total`
and `flux_continuum` **reversed** against `wavenumber_cm1` (the generators
reordered only `flux`); the generators are fixed, and `StellarSpectrum.from_npz`
detects the orientation from the identity rather than assuming one, so it reads
both the broken and the fixed files. `resample_stellar_continuum` puts that
continuum on any grid and the drivers save it as `stellar_continuum`. Keep the
two apart: `continuum` is a free polynomial fitted jointly with fixed Payne Zero
gf values and is circular for anyone measuring line strengths, while
`stellar_continuum` is a prediction and carries the bound-free edges a
polynomial cannot represent -- the Brackett edge at 1458.8 nm is a 0.19% step
for Arcturus and **5.6%** for the A0V model, and the two IGRINS H orders
straddling it fit at a median 3.76 sigma against 1.79 for the other 25.
`corrected` itself is safe: it is exactly `observed / effective_transmission`,
so the source enters only through the convolution weighting, worth a median
0.00016 against 0.0137 of noise.

The batch driver's saved `transmission` is the **unconvolved** transmission at
pixel wavenumbers, not the operator the correction applied. That is
`model_flux / stellar_only`, the convolved effective transmission; the two
differ by up to 0.126 against 0.0059 of noise. `docs/arcturus_fit.md` lists
every saved array and the summary's `physics` block.

`scripts/export_transmission_hdf5.py` writes the unconvolved transmission on the
model's own grid -- 4 samples per resolution element, no interpolation -- for a
consumer who wants the atmosphere as a multiplicand inside *their* synthesis
rather than our corrected spectrum. It rebuilds per **window**, not per row: both
epochs of a page share one (v1, v2), so 598 rows need 310 grids, line
selections, opacity backends and compilations. `--check` interpolates back to the
pixels and reproduces the cached `transmission` to 3e-16.

Three things the atlas ILS is not. **`mopd_cm` varying by a factor of 5 across
the atlas is correct, not a defect**: the compilation holds a constant resolving
power, so the path difference must track 1/nu, and it does -- corr(mopd, nu) =
-0.93, and the residual scatter about the constant-R law is 27% p16-p84, not the
factor of 3 the raw spread suggests. **The atlas's documented R = 100,000 is
right and the sinc alone does not measure it**: R from the measured MOPD is
115,700, but the fitted Gaussian carries the rest and the two in quadrature give
100,504. Quoting the sinc alone reports ~117,000 and looks like a discrepancy.
**The remaining +-12% scatter in the measured MOPD is what the per-page Gaussian
is absorbing**, which is why `lsf_sigma_kms` is the dominant at-bound parameter
(13.4% of converged pages, 76 of them railed at the 0.05 minimum, against 22.2%
at-bound overall). `fit_arcturus_page.py --sinc-resolving-power 115700` replaces
the per-page measurement with the atlas-wide law. Measured on 16 pages spanning
1868-10951 cm-1: the median residual moves by 0.2% (5.223 to 5.266 sigma, worst
page 1.8%) and `lsf_sigma_kms` at bound falls from 7/16 to 4/16. One fewer
free-floating per-page input at no cost in fit quality, so prefer it for new
runs; the committed record predates it.

`stellar_only / continuum` is **not** the source normalized to its continuum and
must not be read as one. `prepare_stellar_source` normalizes by the *median* over
the page, which is exactly degenerate with the Chebyshev's constant term and so
free to the fit, but it puts the unity level about 1.3% below the true continuum
where the star is blanketed. Measured over 1500-1540 nm: mean depth 0.0278 for
`stellar_only / continuum` against 0.0431 for the Payne Zero source against its
own `flux_continuum` -- but renormalizing that same source by its median gives
0.0304, so most of the gap is the zero point and only about 9% of it is anything
the continuum absorbed. The visible consequence is that ~16% of
`corrected / continuum` pixels sit above 1.02 at 1.5 um. Separately, **fitted column scales are not comparable between pages.** The
atlas runs with `zenith_angle_deg = 0`, so air mass is absorbed wholly into the
column scale, and the atlas is not one exposure -- 0.92-5.36 um at R = 100,000
comes from at least five FTS configurations (five distinct sampling intervals,
each in its own spectral region) and its two epochs are two dates. A fitted
scale is `true column x air mass / profile column` and a single page cannot
separate them. The p16-p84 spread over 4000-9000 cm-1 is 1.34x/1.29x for H2O,
1.31x/1.55x for CO2, 1.81x/1.95x for CH4 (summer/winter); those bound air mass
*plus* model error and are not an accuracy. One feature survives: above
9000 cm-1 the water scale runs 2.4x/2.3x above the bulk in both epochs, on pages
that are better constrained than the bulk (median transmission 0.950 vs 0.981,
formal sigma 0.0059 vs 0.0071, residual 2.94 vs 3.34 sigma) -- but **CO2 and CH4
have no measurable band above 9000 cm-1**, so no second species shares the path
and air mass cannot be ruled out there. Do **not** attribute any of this to line
blanketing, as earlier notes did: the raw split reproduces (-4.3%/-6.4%) but
blanketing, page width and wavenumber are mutually confounded and the partial
correlation swings from -0.24 to +0.16 with the control set. The
continuum-source degeneracy is separately ruled out by `--continuum-anchor 0.98`
(median H2O shift +0.4%, residual 1.1% worse).

`scripts/generate_payne_zero_arcturus.py` makes the stellar source and does **not**
run in this environment: it needs Payne Zero's 7 GB runtime tree. It runs in Payne
Zero's own venv and writes an npz that
`StellarSpectrum.from_npz` reads back; the script's docstring has the invocation.

**`--line-coupling`** on `fit_fts_window.py` and `fit_fts_batch.py`
(`WindowSettings.line_coupling`) applies AER's first-order line mixing (CO2, CH4,
O2). The batch records it in `physics.line_coupling` and hashes `lncpl_lines` into
the inputs; `export_transmission_hdf5.py` and `export_solar_review.py` rebuild with
it from the record, a record without the key meaning off. With it, `fit_window`
fits each window that has coupled lines **both ways and keeps the lower residual**,
because coupling is right at the CO2 Q-branches and wrong in the 4.3 um band wing
(where tellurix has no CO2 continuum and the depth depends on the line margin); the
record's per-row `line_coupling` says what each window used and the exporters read
it. **Files 4 and 5 were refitted this way and promoted 2026-10-11**
(`docs/solar_fit_plan.md`, `docs/solar_line_coupling.json`): about 70 windows a file
kept coupling, none got worse, the 2.0 um band centre improved 34-41% and the 2076
Q-branch 27-33%. niratl and the 1983 pair are still uncoupled.
`fit_arcturus_batch.py` takes it too, and `rebuild_arcturus_page.py` and
`export_arcturus_review.py` rebuild with it. Measured on every Arcturus page with
CO2 free (`docs/arcturus_line_coupling.md`): ab4975_ (2.0 um band centre) 12%
better, the 2076 cm-1 Q-branch pages 1.5-3%, nothing worse than +1.6%; +14% wall
time, all in the precompute and the refreeze. It **fails** on 17 page-epochs:
the precompute refuses negative cross sections, and at ab2400_ (4.3 um band
wing) coupled CO2 goes to -0.24 vertical optical depth -- physically wrong --
while the 3.3 um CH4 pages, ab8300_ and ab1951_ winter go negative only at the
1e-8 to 7e-4 level. The committed record stays uncoupled.
