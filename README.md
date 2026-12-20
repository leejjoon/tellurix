# tellurix

`tellurix` is an experimental differentiable forward model for terrestrial
absorption in high-resolution spectra. It wraps ExoJAX opacity calculators with
a layered Earth atmosphere, slant-path transmission, and an observation model
for wavelength corrections, continuum, and a Gaussian line-spread function.

The first validation target is LBLRTM 12.17 in representative IGRINS H- and
K-band intervals. See `docs/lblrtm_exojax_research.md` for the rationale and
`docs/validation.md` for the reference-data workflow.

The repository is a uv workspace of three packages under `packages/`. The core
is `tellurix` and knows no instrument. Readers and calibrations for particular
data are in `tellurix-fts` (import `tellurix_fts`: the Arcturus and NSO solar
FTS atlases) and `tellurix-igrins` (import `tellurix_igrins`: IGRINS reduced
spectra), which build on it. `uv sync` installs all three; another project can
depend on the core alone.

## Environment

```bash
UV_CACHE_DIR=.uv-cache uv sync --dev
UV_CACHE_DIR=.uv-cache uv run pytest
```

JAX runs in 64-bit mode inside this package. Database downloads and LBLRTM
binaries belong under the ignored `data/` directories.

After installing from PyPI or GitHub, download only the runtime data you need:

```bash
# Small MT_CKD 4.3 coefficient file
tellurix-download-data mt-ckd

# AER line file 3.9 (approximately 406 MB compressed)
tellurix-download-data aer-lines

# HITRAN's H2O pressure shifts, which the fits use in place of AER's (~75 MB fetched,
# a 5 MB table kept)
tellurix-download-data hitran-h2o

# Or all three
tellurix-download-data all
```

The default location is `$TELLURIX_DATA`, when set, or
`~/.local/share/tellurix`. Use `--output /path/to/data` to choose another
location. Downloads use version-pinned official AER sources and are verified
with SHA-256 before use. The HITRAN table cannot be pinned that way: HITRANonline
serves the current edition (HITRAN2024 since January 2026) and corrects it in
place, so the table records the edition and date it was fetched, and every fit
records the table's SHA-256. The line archive is extracted with path and file-type
checks.

The resulting runtime paths are:

```text
~/.local/share/tellurix/mt_ckd/absco-ref_wv-mt-ckd.nc
~/.local/share/tellurix/aer_v_3.9/line_files_By_Molecule/
```

To reproduce the reference compilers, builds, and line-file download:

```bash
./scripts/bootstrap_lblrtm.sh
```

After bootstrapping, generate the committed-style LBLRTM reference fixture
from the bundled atmospheric profile with:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/run_lblrtm_reference.py
```

The high-resolution TAPE files remain under `data/lblrtm/run_reference/`; the
script writes an IGRINS-resolution spectrum and provenance JSON under
`packages/tellurix/tests/data/`.

Run the first end-to-end comparison, using AER 3.9 CO parameters in both
LBLRTM and ExoJAX, with:

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/validate_aer_co.py
```

The script records the error metrics in `packages/tellurix/tests/data/aer_co_validation.json`.
The `AERLineDatabase` adapter can likewise load the H2O, CO2, O3, N2O, CH4,
and O2 files extracted by the bootstrap script.

## Performance benchmark

The benchmark measures a six-layer, water-dominated 5000--5020 cm-1 sub-order,
including about 1,900 AER lines after wing padding, ExoJAX Direct opacity,
slant transmission, LSF convolution, and 512 detector pixels. It reports
compilation separately from synchronized steady-state calls:

```bash
UV_CACHE_DIR=.uv-cache uv run python benchmarks/benchmark.py \
  --platform cpu --output benchmarks/results/cpu.json
CUDA_VISIBLE_DEVICES=0 UV_CACHE_DIR=.uv-cache uv run python benchmarks/benchmark.py \
  --platform gpu --output benchmarks/results/gpu.json
```

See `docs/performance.md` for the measured CPU/GPU results and interpretation.
Its latest section measures a whole night of IGRINS standards (ten frames, both
bands) on an NVIDIA RTX PRO 5000 Blackwell: 482 s to 224 s in K and 564 s to
341 s in H against the code before 2026-12-19, compiles included, with
`--solver trf` (the default since 2026-12-20); 351 s and 416 s with L-BFGS-B, the
solver before then, and 172 s and 265 s when the persistent compilation cache is
warm. `--solver lm` (opt-in), a bounded Levenberg-Marquardt that runs on the GPU
and fits an order's frames together, brings a warm night to 96 s in K and 116 s
in H at the same fit quality (`docs/igrins_device_solver_2026-12-20.json`).

For faster terrestrial HITRAN/AER Direct opacity with the same line and wing
formulas, prepare the backend with:

```python
backend = ExoJAXOpacityBackend.prepare(
    databases, nu_grid, methods="direct_sparse", vectorize_layers=True
)
```

This selects a compact list of possible line-core pairs and batches the
atmospheric layers. Temperatures above 400 K automatically use original Direct.
Use `methods="direct"` to retain the reference path.

Add `mixed_precision=True` to this preparation call for float32 wing
calculations with float64 line centers, cores, accumulation, and instrument
model. On the tested full H2O order this gives another roughly 11x forward
and 8x gradient speedup with a maximum flux change of 3.5e-8. See the
mixed-precision section in `docs/performance.md` for scope and reproduction,
and [extended accuracy validation](docs/mixed_precision_validation.md) for
multi-species, atmospheric-state, spectral-derivative, and fit-recovery checks.
The extended checks pass, including paired mixed-precision and float64 fits.

## Optional pressure shifts, MT_CKD, and LBLRTM correction

The default `accuracy_mode="fast"` preserves the optimized behavior above.
For runtime MT_CKD 4.3 physics across pressure-temperature profiles, load the
official coefficient file distributed with LBLRTM:

```python
from tellurix import MTCKDWaterContinuum, TelluricModel, default_data_directory

continuum = MTCKDWaterContinuum.from_netcdf(
    default_data_directory() / "mt_ckd/absco-ref_wv-mt-ckd.nc", nu_grid
)
model = TelluricModel(
    profile, nu_grid, backend,
    accuracy_mode="mt_ckd", continuum=continuum,
)
```

This path evaluates the self and foreign continua from each layer's pressure,
temperature, H2O VMR, and molecular column in JAX. The prepared continuum can
therefore be supplied to models with different atmospheric profiles and remains
differentiable with respect to fitted H2O column scales. The coefficient file
itself remains an external AER/LBLRTM input with its original license terms.

For a fixed atmospheric profile and order grid, an offline LBLRTM correction
template can add MT_CKD H2O continuum, remaining continua, and empirical
per-species differences from LBLRTM while retaining JAX derivatives during
fitting. Prepare its sparse Direct backend with the same pressure-shift option
used by the builder:

```python
backend = ExoJAXOpacityBackend.prepare(
    databases, nu_grid, methods="direct_sparse", vectorize_layers=True,
    temperature_range_k=(profile.temperature_k.min(), profile.temperature_k.max()),
    maximum_pressure_bar=profile.pressure_layer_bar.max(),
    pressure_shift=True,
)
correction = LBLRTMOpticalDepthCorrection.load("data/corrections/order.npz")
model = TelluricModel(
    profile, nu_grid, backend,
    accuracy_mode="mt_ckd", correction=correction,
)
```

`mt_ckd` applies only the physics-derived H2O self and foreign continua. Use
`accuracy_mode="lblrtm_corrected"` with the same template to additionally add
the profile-calibrated line residuals and fixed background. In the tested
order, MT_CKD alone changed the 99th-percentile LBLRTM error from 0.0581 to
0.0569. That gap is mostly not line physics: the comparison gave LBLRTM 12%
less water than tellurix (see [the corrected-mode guide](docs/lblrtm_corrected_mode.md)).
Given identical layers, with the column scales fitted as any fit does, the two
agree to 0.05% median and 0.69% at the 99th percentile at R=45,000, and to
0.010% and 0.039% with tellurix's first-order line coupling switched on
(`line_coupling=True`), which LBLRTM applies to CO2.

Generate a template with `scripts/build_lblrtm_correction.py`. In the tested
5000--5020 cm-1 order, the correction reduced the 99th-percentile absolute
error against full LBLRTM from 0.0581 to 4.75e-5. The correction arrays have
negligible overhead; the pressure-shifted GPU forward path costs about 2 ms
more in the measured order. See [the corrected-mode guide](docs/lblrtm_corrected_mode.md)
for usage, assumptions, and reproduction.

## Optional per-line strength corrections (8800--17600 cm-1)

Some AER 3.9 H2O strengths are off by several percent, and HITRAN2024
agrees with AER on them. tellurix ships an empirical correction table,
`step3_iter1`, measured from Kitt Peak solar spectra (Wallace et al. 2011, the
1983-06-26 file pair, `niratl`) and 53 of Baker et al. (2020)'s IAG telluric
spectra: 1,771 features, 3,465 lines (all but 3 of them H2O), factor rms 4.5%. It is off by default;
name it when loading the lines to use it:

```python
db = AERLineDatabase(line_file, "H2O", window, line_strength_table="step3_iter1")
```

The FTS scripts take `--line-strength-table step3_iter1`. The table multiplies
the strengths of the lines it lists and leaves every other line at AER's; it
changes nothing outside 8800--17600 cm-1, so the IGRINS and Arcturus pipelines
do not use it. A path to another table built by
`scripts/build_line_strength_table.py` works the same way. A fit records the
table's name and SHA-256, and `rebuild_fts_window.py` and the exporters refuse a
table whose hash differs. How the factors were measured and vetted (held-out
tests, an air-mass test separating strength errors from reduction artefacts) is
in [docs/line_intensity_corrections.md](docs/line_intensity_corrections.md).

## Fitted results

The run records, night calibrations and species-scan cache the pipelines
produced (`data/corrected/`, `data/calibration/`, `data/scans/`) are published as
a GitHub release asset rather than kept in git. `data/results_manifest.json` pins the archive
and every file in it; fetch and verify them with

```bash
UV_CACHE_DIR=.uv-cache uv run python scripts/results_archive.py fetch
UV_CACHE_DIR=.uv-cache uv run python scripts/results_archive.py check
```

The manifest pins `results-2026-10-05`, whose solar records include O2's
collision-induced continuum (`docs/solar_fit_plan.md`, "Done 2026-10-05"). Zenodo's
GitHub integration archived that release's source as record 23156334, but not yet the
results archive itself, so the manifest names no mirror and `fetch` downloads from the
GitHub release only.

The previous release, `results-2026-10-03`, is archived on Zenodo as
[10.5281/zenodo.23121557](https://doi.org/10.5281/zenodo.23121557) (all
versions: [10.5281/zenodo.23121556](https://doi.org/10.5281/zenodo.23121556)).
That record holds both the repository at the release's tag -- the code and the
manifest -- and its results archive, `tellurix-results-2026-10-03.tar.gz`
(sha256 `d60d0790...48ef`). Cite the DOI for that version.

## Observational data, and how to cite it

The package downloads its own spectroscopy (AER line files, MT_CKD) but **not**
the observed spectra it is validated against. Those come from elsewhere and
carry their own terms.

### The Arcturus infrared atlas

Hinkle, K., Wallace, L., & Livingston, W. 1995, *Infrared Atlas of the Arcturus
Spectrum, 0.9-5.3 um*, San Francisco: ASP (ISBN 1-886733-04-X). The accompanying
paper is PASP **107**, 1042, doi
[10.1086/133660](https://doi.org/10.1086/133660).

Ken Hinkle's README that ships with the data asks:

> We would appreciate a citation to the appropriate ASP atlas if this data is
> used in a publication.

**Where to get it.** The URL every paper cites,
`ftp://ftp.noao.edu/catalogs/arcturusatlas/ir/`, **is dead** -- NOAO became
NOIRLab and the FTP host no longer resolves. It is not in VizieR under an
Arcturus title, and not on the NSO archive, which is solar-only. Start instead
from NOIRLab's data-services page,
<https://noirlab.edu/science/data-services/other> ("High resolution spectral
atlas of Arcturus"); as retrieved on 2026-09-12 the files sat in the Google
Drive folder `1m7Vstoh6uTMmPb7b5FcflDA_OqWf19M9`, subfolder `ir`. The `ir`
volume is 282 files, 34 MB, one per page of the printed monograph.

This repository has no downloader for it, and a run record pins it by absolute
path plus a per-page sha256 -- so the hash will catch a changed file but not a
moved directory. `docs/arcturus_fit.md` has the rest of the provenance and what
the data's structure implies for interpreting a fit.

### Solar atlases

Not used yet. The NSO Kitt Peak FTS solar atlases live in the sibling project
`differentiable_stellar_spectroscopy`, which is asking for a solar telluric
retrieval from this package; `docs/solar_atlases.md` is the survey and points at
their documentation. Any publication using those data must carry the NSO
acknowledgement: *NSO/Kitt Peak FTS data used here were produced by NSF/NOAO.*

### IGRINS A0V standards

From the RRISA reduced archive; `scripts/download_rrisa_standard.py` fetches
them and records each file's sha256. See `docs/igrins_a0v.md`.

## License

tellurix is released under the [MIT License](LICENSE), with one exception:
`mt_ckd.py`, `o2_cia.py` and `_o2_cia_tables.py` in the core package are derived
from AER's MT_CKD and LBLRTM continuum code and stay under AER's terms. Those
terms allow use, modification and redistribution for scientific and research
purposes, but not inclusion in proprietary or commercial software without AER's
consent; see [LICENSE](LICENSE). The AER line files and MT_CKD coefficients that
`tellurix-download-data` fetches carry AER's own license, saved beside them.
