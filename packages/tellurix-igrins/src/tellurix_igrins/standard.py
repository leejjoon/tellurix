"""Fitting the telluric absorption of an IGRINS order, frame by frame.

``scripts/fit_igrins_standard.py`` runs a night of A0V standards through this
module; the science-frame driver, the transfer validation and the review export
build their order contexts here too, so all of them describe one fit.

This is the Arcturus pipeline's structure applied to a different kind of data,
and the differences are the point:

* the reduction ships a per-pixel ``variance``, so the uncertainty is measured
  rather than estimated from second differences;
* the header carries the standard's own zenith distance, so the slant path is
  known and a fitted column scale measures the atmosphere instead of absorbing
  the airmass;
* an A0V is featureless across H and K once the hydrogen series is masked, so a
  flat source carries no stellar model error at all.

Everything expensive belongs to the order, not the frame: within a night the
PLP uses one wavelength solution, so order N covers a bit-identical wavenumber
range in every frame. :func:`build_order_context` builds it once and
:func:`fit_one` fits each frame against it, rebinding one compiled objective.
What is deliberately *not* shared is the starting point: warm-starting a frame
from its neighbour would shrink exactly the frame-to-frame scatter an airmass
ladder exists to measure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
import time
from types import MappingProxyType, SimpleNamespace
from typing import Mapping

import numpy as np

from tellurix.download import DataPaths

from .igrins import continuum_level, igrins_spectral_order
from .flat import divide_out_blaze

MOLECULE_IDS = {"H2O": 1, "CO2": 2, "N2O": 4, "CO": 5, "CH4": 6, "O2": 7}
STAGES = ("continuum", "velocity", "columns")
# With a real stellar source the star's own velocity matters and has to be
# fitted: these standards are different A0V stars with radial velocities tens of
# km/s apart, and the Brackett lines land wherever the star puts them. A flat
# source has no lines, so the parameter is meaningless there and stays pinned.
STELLAR_STAGE = "stellar"


def stages_for(stellar: str) -> tuple[str, ...]:
    return STAGES if stellar == "flat" else STAGES + (STELLAR_STAGE,)


# Everything about the physics that is the same for every order. Named here and
# read from here, so the summary records what ran rather than a second
# description of it that can drift away from the code. Read-only: a caller that
# wants a variation copies it.
PHYSICS = MappingProxyType({
    "accuracy_mode": "mt_ckd",
    "opacity_method": "direct_sparse",
    "mt_ckd_file": "absco-ref_wv-mt-ckd.nc",
    "pressure_shift": True,
    "mixed_precision": True,
    "vectorize_layers": True,
    # IGRINS pixels integrate the spectrum across their own width; the FTS the
    # Arcturus atlas came from point-samples it, which is why that pipeline
    # sets "point" and this one must not.
    "pixel_integration": "simpson",
    # A grating spectrograph's line spread function is the fitted Gaussian, not
    # a residual on top of an FTS sinc, so there is no BoxcarFTSInstrumentProfile
    # here and no MOPD to measure.
    "instrument": "gaussian",
    "max_lsf_sigma_kms": 10.0,
    "macroturbulence_kms": 0.0,
    "limb_darkening": 0.6,
    "normalize_stellar_source": True,
    "stages": list(STAGES),
})

# How an extracted order becomes a fittable one. The default rule; a run that
# overrides part of it carries its own copy in StandardFitSettings.order_rule,
# and a run's record stores the copy it used.
ORDER_RULE = MappingProxyType({
    "saturation_floor": 0.02,
    # The floor's job is only to drop genuinely unusable pixels. It used to do
    # more: without the fixed-pattern correction, the red edge of every order
    # corrupted the whole-order continuum, and raising this to 0.45 took the
    # residual on a fixed middle-third reference set from 1.86 to 1.67 for 16%
    # fewer pixels. The pattern handles that far better -- at 0.25 it takes one
    # order from 2.59 to 0.89 -- and with it in place 0.25 and 0.45 land within
    # 0.08 sigma of each other, so the pixels are worth keeping.
    "throughput_floor": 0.25,
    "continuum_percentile": 95.0,
    "mask_hydrogen_kms": 600.0,
    "minimum_pixels": 256,
    "minimum_reliable": 64,
    # How far a Chebyshev coefficient above the constant may move. The blaze
    # spans a factor of ten or more in log flux across an order, so this has to
    # be generous: at 1.5 it was binding on 218 of 248 order-frames, with
    # coefficient 3 sitting at its bound in 103 of them, which strangles the
    # continuum rather than regularising it.
    "continuum_bound": 5.0,
    "continuum_constant_bound": 2.0,
    # The stellar velocity is fitted only where the star can tell: in an order
    # where shifting the A0V model across the whole +-60 km/s bound changes the
    # fit by less than this many sigma -- once the continuum has absorbed what
    # its polynomial can -- the velocity is held at its start instead. On DCT
    # 2018 that is about 20 of 52 orders (most of K, H110, H115-H119,
    # H122-H124), where it otherwise sat at its start under L-BFGS-B and
    # wandered to the bounds under TRF with formal errors of 100-3000 km/s,
    # moving nothing else. 0 fits it everywhere, as every run before
    # 2026-12-20 did.
    "stellar_velocity_min_chi": 3.0,
})


@dataclass(frozen=True)
class StandardFitSettings:
    """How each order is fitted. The defaults are the command line's."""

    # 'flat' for a featureless source with the hydrogen series masked, or the
    # path of a stellar npz -- recorded as given.
    stellar: str = "flat"
    vsini_kms: float = 0.0
    resolving_power: float = 45_000.0
    samples_per_resolution: float = 4.0
    # Line selection: how far outside lines still reach in.
    margin_cm1: float = 25.0
    # Grid: what the LSF and Doppler shifts reach back for.
    grid_margin_cm1: float = 5.0
    # An IGRINS order spans four times an atlas page and carries the blaze;
    # degree 5 leaves twice the residual of degree 9, and past 9 the gain is small.
    continuum_degree: int = 9
    min_optical_depth: float = 0.02
    min_transmission: float = 0.15
    precompute_opacity: bool = True
    self_broadening: str = "linear"
    # The formal errors, and with them the 8.2 s Hessian compile.
    covariance: bool = True
    # AER's first-order line coupling, which LBLRTM applies to about half the
    # CO2 lines in both the 2.0 and the 1.6 um bands. Off reproduces every run
    # made before it existed.
    line_coupling: bool = False
    # Whose H2O air pressure shifts: "hitran" (DataPaths.h2o_pressure_shift) or
    # "aer", LBLRTM's. A record without the key used AER's.
    h2o_pressure_shift: str = "hitran"
    # Where the continuum starts: "linear", a least-squares fit of the log flux
    # against the model at its initial columns (tellurix.log_continuum_start),
    # or "constant", the order's median level. Both are fitted afterwards. On
    # DCT 2018 (flat source) linear cut continuum iterations by a third at the
    # same fit quality; constant stays the default until it is checked with the
    # A0V source. A record without the key started from the constant.
    continuum_start: str = "constant"
    # Each stage's minimizer: "trf", bounded least squares on the same objective
    # (tellurix.fit_order), or "lbfgsb". TRF since 2026-12-20: on eight
    # band-nights it left 1-12 rows unconverged against L-BFGS-B's 48-87, at the
    # same or lower median z, in 65-75% of the wall time. A record without the
    # key used L-BFGS-B.
    solver: str = "trf"
    # The extra noise's form (tellurix.OrderObjective): "constant" in flux, or
    # "proportional" to the model, a fractional error. A record without the key
    # fitted a constant.
    jitter: str = "constant"
    order_rule: Mapping = field(default=ORDER_RULE)
    # {order number: {species: log column scale}} held fixed in that order
    # rather than fitted. A diagnostic: pinned at each order's night median, it
    # takes away only the frame-to-frame freedom, so what moves instead -- the
    # water, the residual -- shows what that freedom was absorbing.
    fixed_columns: Mapping = field(default_factory=dict)
    # {frame ('20181220_0033', both bands): stellar velocity in km/s} held fixed
    # in that frame's stellar stage rather than fitted. A diagnostic: pinned at
    # the star's catalogue velocity less the barycentric correction, what moves
    # instead shows what the free velocity was absorbing.
    stellar_velocity_kms: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.continuum_start not in ("linear", "constant"):
            raise ValueError(f"unknown continuum start {self.continuum_start!r}; "
                             "use 'linear' or 'constant'")
        if self.solver not in ("lbfgsb", "trf", "lm"):
            raise ValueError(f"unknown solver {self.solver!r}; use 'lbfgsb', 'trf' or 'lm'")
        if self.jitter not in ("constant", "proportional"):
            raise ValueError(f"unknown jitter {self.jitter!r}; use 'constant' or 'proportional'")
        unknown = set(self.order_rule) - set(ORDER_RULE)
        if unknown:
            raise ValueError(f"unknown order-rule keys: {', '.join(sorted(unknown))}")
        object.__setattr__(self, "order_rule",
                           MappingProxyType({**ORDER_RULE, **self.order_rule}))
        object.__setattr__(self, "fixed_columns", MappingProxyType({
            int(number): MappingProxyType({str(s).upper(): float(v) for s, v in values.items()})
            for number, values in self.fixed_columns.items()}))
        object.__setattr__(self, "stellar_velocity_kms", MappingProxyType({
            str(frame): float(v) for frame, v in self.stellar_velocity_kms.items()}))


_SHARD = re.compile(r"\.s\d+(?=_summary\.json$)")


def summary_paths(directory: Path, pattern: str = "*_summary.json") -> list[Path]:
    """A run directory's per-frame summaries, without the shards a later run superseded.

    A run sharded by order writes ``<frame>.s0_summary.json``, ``.s1`` ...; a
    later whole-frame refit into the same directory writes
    ``<frame>_summary.json`` and leaves the shards behind. Every K run refitted
    for the zenith-angle fix (2026-09-30) is like that, and reading both counts
    each order twice, half of it at the defective angle -- and a frame's
    ``observation`` taken from the first file read is the stale shard's. Shards
    stay where no whole-frame summary exists, so a sharded run still reads.
    """

    paths = sorted(Path(directory).glob(pattern))
    whole = {p.name for p in paths if not _SHARD.search(p.name)}
    return [p for p in paths if not (_SHARD.search(p.name) and _SHARD.sub("", p.name) in whole)]


def stage_bounds(stage, model_species, free_species, parameters, degree, fit_stellar,
                 continuum_bound=ORDER_RULE["continuum_bound"], fixed_columns=None,
                 constant_bound=ORDER_RULE["continuum_constant_bound"]):
    """Which parameters each stage frees, and within what range.

    A species in ``fixed_columns`` is pinned at its value in every stage.
    """

    free = {
        "continuum": {"continuum", "log_jitter"},
        "velocity": {"continuum", "log_jitter", "velocity_kms", "lsf_sigma_kms"},
        "columns": {"continuum", "log_jitter", "velocity_kms", "lsf_sigma_kms", "species"},
        "stellar": {"continuum", "log_jitter", "velocity_kms", "lsf_sigma_kms", "species",
                    "stellar_velocity_kms"},
    }[stage]
    pinned = lambda value: (float(value), float(value))  # noqa: E731
    bounds = {}
    for species in model_species:
        if fixed_columns and species in fixed_columns:
            bounds[species] = pinned(fixed_columns[species])
        else:
            bounds[species] = ((-2.0, 2.0) if ("species" in free and species in free_species)
                               else (0.0, 0.0))
    bounds["velocity_kms"] = (-8.0, 8.0) if "velocity_kms" in free else pinned(parameters.velocity_kms)
    bounds["wavelength_stretch"] = (0.0, 0.0)
    # The whole line spread function is this Gaussian: R = 45,000 puts it near
    # 2.8 km/s, and the slit and the focus move it by tens of percent, not by
    # the factor the atlas's residual-broadening term needed.
    bounds["lsf_sigma_kms"] = (1.0, 6.0) if "lsf_sigma_kms" in free else pinned(parameters.lsf_sigma_kms)
    for index in range(degree + 1):
        value = float(np.asarray(parameters.continuum_coeffs)[index])
        if "continuum" not in free:
            bounds[f"continuum_{index}"] = pinned(value)
        else:
            # The order is normalized to its own continuum level, so the
            # constant term sits near zero. The blaze shape the rest describe
            # runs over a factor of a few across an order, which is wider than
            # the atlas needed but far short of the counts scale.
            bounds[f"continuum_{index}"] = ((-constant_bound, constant_bound) if index == 0
                                            else (-continuum_bound, continuum_bound))
    bounds["log_jitter"] = ((np.log(1e-5), np.log(0.5)) if "log_jitter" in free
                            else pinned(parameters.log_jitter))
    bounds["stellar_velocity_kms"] = ((-60.0, 60.0) if ("stellar_velocity_kms" in free and fit_stellar)
                                      else pinned(parameters.stellar_velocity_kms))
    return bounds


def stellar_velocity_sensitivity(source_flux, grid_cm1, order, degree, bound_kms=60.0):
    """How many sigma the stellar model moves when shifted to either velocity bound.

    The source is the broadened stellar model on the model's grid. Its shift
    to +-``bound_kms`` is compared on the order's fitted pixels, relative to
    the flux and in units of each pixel's fractional noise, after removing the
    degree-``degree`` Chebyshev that the fit's own continuum would take up: a
    broad wing the continuum can follow tells the fit nothing about velocity.
    The telluric spectrum and the line spread function are left out -- at
    vsini 150 km/s the star is far broader than either.
    """

    mask = np.asarray(order.mask, dtype=bool)
    nu = 1.0e7 / np.asarray(order.wavelength_vacuum_nm, dtype=float)
    grid_cm1 = np.asarray(grid_cm1, dtype=float)
    source_flux = np.asarray(source_flux, dtype=float)
    if mask.sum() <= degree + 1:
        return 0.0
    x = np.linspace(-1.0, 1.0, mask.size)[mask]
    noise = (np.asarray(order.uncertainty, dtype=float) / np.abs(np.asarray(order.flux, dtype=float)))[mask]
    still = np.interp(nu[mask], grid_cm1, source_flux)
    chi = 0.0
    for velocity in (-bound_kms, bound_kms):
        # A source moving away at v is seen at nu (1 + v/c) in its own frame.
        moved = np.interp(nu[mask] * (1.0 + velocity / 299792.458), grid_cm1, source_flux)
        change = moved / still - 1.0
        change = change - np.polynomial.chebyshev.chebval(
            x, np.polynomial.chebyshev.chebfit(x, change, degree))
        chi = max(chi, float(np.sqrt(np.sum((change / noise) ** 2))))
    return chi


def build_order_context(observation, number, settings: StandardFitSettings, paths: DataPaths,
                        profile, stellar):
    """Everything about one echelle order that no frame can change.

    The window comes from one frame's wavelength solution, which within a night
    is every frame's wavelength solution. Across nights it moves far less than
    the grid margin, so a context built on one night still covers another -- but
    the objective compiled against it will refuse to rebind onto a different
    pixel grid, which is what keeps that assumption honest rather than silent.
    """

    import jax.numpy as jnp
    from tellurix import (
        AERLineDatabase, ExoJAXOpacityBackend, MTCKDWaterContinuum, StellarSpectrum,
        TelluricModel, constant_velocity_grid, prepare_stellar_source, trim_wavenumber_grid,
    )

    timing, started = {}, time.time()

    def mark(name):
        nonlocal started
        timing[name] = round(time.time() - started, 2)
        started = time.time()

    extracted = observation.order(number)
    v1, v2 = extracted.wavenumber_range_cm1

    # Two different margins. Lines are selected over the full reach of their
    # wings; the grid only has to cover the window plus what the LSF, the
    # Doppler shifts and the instrument profile reach back for.
    grid = trim_wavenumber_grid(
        constant_velocity_grid(1.0e7 / v2, 1.0e7 / v1,
                               resolving_power=settings.resolving_power,
                               samples_per_resolution=settings.samples_per_resolution,
                               margin_cm1=settings.margin_cm1),
        v1, v2, settings.grid_margin_cm1)

    databases, absent = {}, []
    for species, molecule_id in sorted(MOLECULE_IDS.items()):
        try:
            databases[species] = AERLineDatabase(
                paths.line_file(species, molecule_id), species, (v1, v2),
                margin_cm1=settings.margin_cm1,
                line_coupling=paths.line_coupling if settings.line_coupling else None,
                pressure_shift_table=paths.pressure_shift_table(species, settings.h2o_pressure_shift))
        except ValueError as exc:
            if not str(exc).startswith(f"no {species} lines found"):
                raise
            absent.append(species)
    if not databases:
        raise RuntimeError(f"no molecular lines in order {number}")
    mark("line_files")

    opacity = ExoJAXOpacityBackend.prepare(
        databases, grid,
        temperature_range_k=(float(np.min(profile.temperature_k)),
                             float(np.max(profile.temperature_k))),
        maximum_pressure_bar=float(np.max(profile.pressure_layer_bar)),
        methods=PHYSICS["opacity_method"], vectorize_layers=PHYSICS["vectorize_layers"],
        mixed_precision=PHYSICS["mixed_precision"], pressure_shift=PHYSICS["pressure_shift"],
        line_coupling=settings.line_coupling)
    mark("opacity_prepare")

    continuum_backend = MTCKDWaterContinuum.from_netcdf(paths.mt_ckd, grid)
    # No `instrument=`: the default Gaussian is the whole line spread function
    # of a grating spectrograph.
    model = TelluricModel(profile, grid, opacity, continuum=continuum_backend,
                          accuracy_mode=PHYSICS["accuracy_mode"],
                          max_lsf_sigma_kms=PHYSICS["max_lsf_sigma_kms"],
                          pixel_integration=PHYSICS["pixel_integration"])
    mark("continuum")

    spectrum = StellarSpectrum.flat(grid) if stellar is None else stellar
    source = prepare_stellar_source(
        spectrum, model, vsini_kms=settings.vsini_kms,
        limb_darkening=PHYSICS["limb_darkening"],
        macroturbulence_kms=PHYSICS["macroturbulence_kms"],
        normalize=PHYSICS["normalize_stellar_source"])
    mark("stellar_source")

    fit_model = (model.precompute_opacity(self_broadening=settings.self_broadening)
                 if settings.precompute_opacity else model)
    mark("precompute")

    # Decide which species the data can actually measure. Everything stays in
    # the model; only what is constrained is freed. This depends on the profile
    # and the grid, not on the frame, so it belongs here too.
    pressure = jnp.asarray(profile.pressure_layer_bar)
    partial = {s: pressure * jnp.asarray(profile.vmr[s]) for s in model.species}
    cross_sections = fit_model.opacity.cross_sections(
        jnp.asarray(profile.temperature_k), pressure, partial)
    air_column = np.asarray(profile.air_column_cm2)
    optical_depth = {
        s: float(np.max(np.sum(np.asarray(cross_sections[s])
                               * (air_column * np.asarray(profile.vmr[s]))[:, None], axis=0)))
        for s in model.species
    }
    mark("species_scan")

    return {
        "number": number, "v1": v1, "v2": v2, "grid": grid, "model": model,
        "fit_model": fit_model, "source": source, "profile": profile,
        "stellar": spectrum if stellar is not None else None,
        "databases": databases, "absent": absent, "optical_depth": optical_depth,
        "free_species": sorted(s for s, t in optical_depth.items()
                               if t >= settings.min_optical_depth),
        "mt_ckd_version": continuum_backend.version,
        "setup_timing": timing,
        "setup_seconds": round(sum(timing.values()), 2),
    }


MAXIMUM_Z_OVER_FRAME = 4.0
MAXIMUM_Z_OVER_NEIGHBOURS = 3.0


def flag_suspect_rows(rows, maximum_over_frame=MAXIMUM_Z_OVER_FRAME,
                      maximum_over_neighbours=MAXIMUM_Z_OVER_NEIGHBOURS, neighbours=2):
    """Mark one frame's rows whose fit is not to be trusted, in place.

    Convergence is no guarantee. On DCT 2018-12-20 H117, L-BFGS-B stopped with
    the continuum ~20% low over one fitted window, where its log-continuum
    gradient vanishes, and the jitter grew to 40x the noise to absorb the rest;
    eight of nine frames reported success at per-pixel z 40-83 (TRF, or the
    lamp blaze, fits them at z ~1). A row is suspect when its per-pixel z
    exceeds ``maximum_over_frame`` times the median z of its frame, or
    ``maximum_over_neighbours`` times the median of the ``neighbours`` orders
    either side in the same frame -- within the frame, not across frames,
    because there the failure was shared by almost every frame. Relative to
    the frame, not absolute: z grows with S/N where the model's own error
    dominates, and a fixed z > 5 flagged 61 of 346 rows of the McDonald
    2015-12-01 night, 58 in its S/N ~1000 frames, against 5 at 4x the frame.
    The failed H117 rows sat at 29-42x their frame.

    Sets ``suspect`` and ``suspect_reason`` on each row and its record.
    """

    ordered = sorted(rows, key=lambda r: r["order"])
    z = np.asarray([r["residual_z_rms"] for r in ordered], dtype=float)
    frame = float(np.median(z[np.isfinite(z)])) if np.isfinite(z).any() else np.nan
    for index, row in enumerate(ordered):
        reasons = []
        if not np.isfinite(z[index]):
            reasons.append("z not finite")
        elif z[index] > maximum_over_frame * frame:
            reasons.append(f"z {z[index]:.1f} > {maximum_over_frame:g}x frame {frame:.2f}")
        around = [z[j] for j in range(max(0, index - neighbours),
                                      min(len(ordered), index + neighbours + 1))
                  if j != index and np.isfinite(z[j])]
        if around and z[index] > maximum_over_neighbours * float(np.median(around)):
            reasons.append(f"z {z[index]:.1f} > {maximum_over_neighbours:g}x neighbours "
                           f"{float(np.median(around)):.2f}")
        row["suspect"] = bool(reasons)
        row["suspect_reason"] = "; ".join(reasons)
        if "_record" in row:
            row["_record"]["suspect"] = row["suspect"]
            row["_record"]["suspect_reason"] = row["suspect_reason"]
    return rows


def fit_one(context, observation, settings: StandardFitSettings, objective, *, response=None,
            write_arrays=True, blaze=None, blaze_fallback=False, output_dir=None):
    """Fit one order of one frame, reusing whatever the context already built.

    ``response`` is a fractional instrument-response correction for this order,
    measured from the *other* frames of the night (see
    :func:`leave_one_out_patterns`). Dividing the flux and its uncertainty by
    ``1 + response`` is algebraically identical to multiplying the model by it,
    and needs no change to the forward model. ``blaze`` is a
    :class:`FlatBlaze` to divide out first; an order it gives no blaze for
    raises unless ``blaze_fallback``, which fits that order without one. With ``output_dir`` the order's
    arrays are cached there as an npz.

    Returns the row and the objective -- the compiled one when it could be
    rebound onto this frame, a fresh one when it could not.
    """

    from tellurix import fit_order

    frame = _prepare_frame(context, observation, settings, objective, response=response,
                           blaze=blaze, blaze_fallback=blaze_fallback)
    fit_model, order, objective = context["fit_model"], frame.order, frame.objective
    parameters = frame.parameters
    stages = []
    schedule = stages_for(settings.stellar)
    for position, stage in enumerate(schedule):
        began = time.time()
        result = fit_order(
            fit_model, order, parameters,
            _frame_bounds(context, settings, frame, stage, parameters),
            objective=objective,
            # Under L-BFGS-B only this call ever compiles the Hessian, and that
            # compilation costs 8.2 s against 3.1 ms to run it (TRF uses its
            # Jacobian instead). The intermediate stages' covariances are thrown
            # away, so only the last stage asks.
            covariance=(position == len(schedule) - 1) and settings.covariance,
            solver=settings.solver)
        parameters = result.parameters
        stages.append({"stage": stage, "success": bool(result.success),
                       "objective": result.objective, "iterations": result.iterations,
                       "seconds": round(time.time() - began, 1)})
    _mark(frame, "stages")
    return _finish_frame(context, observation, settings, frame, result, stages,
                         write_arrays=write_arrays, output_dir=output_dir), objective


def fit_frames(context, observations, settings: StandardFitSettings, objective, *,
               responses=None, write_arrays=True, blaze=None, blaze_fallback=False,
               output_dir=None, pad_to=None):
    """Fit one order in several frames; under ``solver="lm"`` all at once.

    Returns ``(outcomes, objective)``: one ``(observation, row)`` or
    ``(observation, exception)`` per frame, in order -- a frame that fails is
    reported, never fatal, as with :func:`fit_one` -- and the objective to
    carry to the next call.

    With the device solver every stage of every frame that shares the compiled
    objective is one :func:`tellurix.fit_orders` call: each frame keeps its own
    start, bounds and free set, and the stages run in lockstep. A stage's
    ``seconds`` in each row is then the batch's time shared equally, and
    ``batch_seconds`` / ``batch_frames`` say what was shared. ``pad_to`` fixes
    the batch size so that a frame that failed does not compile a new program.
    Any other solver fits the frames one by one exactly as :func:`fit_one` does.
    """

    from tellurix import fit_orders

    responses = [None] * len(observations) if responses is None else list(responses)
    outcomes = [None] * len(observations)

    def timed(index, observation, began, row):
        row["seconds"] = round(time.time() - began, 1)
        outcomes[index] = (observation, row)

    if settings.solver != "lm":
        for index, (observation, response) in enumerate(zip(observations, responses)):
            began = time.time()
            try:
                row, objective = fit_one(context, observation, settings, objective,
                                         response=response, write_arrays=write_arrays,
                                         blaze=blaze, blaze_fallback=blaze_fallback,
                                         output_dir=output_dir)
            except (RuntimeError, ValueError) as exc:
                outcomes[index] = (observation, exc)
                continue
            timed(index, observation, began, row)
        return outcomes, objective

    began = time.time()
    frames = {}
    for index, (observation, response) in enumerate(zip(observations, responses)):
        try:
            frame = _prepare_frame(context, observation, settings, objective,
                                   response=response, blaze=blaze, blaze_fallback=blaze_fallback)
        except (RuntimeError, ValueError) as exc:
            outcomes[index] = (observation, exc)
            continue
        objective = frame.objective
        frames[index] = frame
    prepared = time.time() - began

    # Frames batch only when they share one compiled objective; one that could
    # not be rebound (another wavelength grid) is a batch of its own.
    groups = {}
    for index, frame in frames.items():
        groups.setdefault(id(frame.objective), []).append(index)
    schedule = stages_for(settings.stellar)
    results, stages = {}, {index: [] for index in frames}
    parameters = {index: frame.parameters for index, frame in frames.items()}
    failed = {}
    for members in groups.values():
        shared = frames[members[0]].objective
        for position, stage in enumerate(schedule):
            members = [i for i in members if i not in failed]
            if not members:
                break
            started = time.time()

            def solve(chosen):
                return fit_orders(
                    context["fit_model"], [frames[i].order for i in chosen],
                    [parameters[i] for i in chosen],
                    [_frame_bounds(context, settings, frames[i], stage, parameters[i])
                     for i in chosen],
                    shared, covariance=(position == len(schedule) - 1) and settings.covariance,
                    pad_to=pad_to)

            try:
                fitted = solve(members)
            except (RuntimeError, ValueError):
                # One frame's bad start or bounds must not cost the others
                # their fit: solve each alone (the same padded batch size, so
                # nothing compiles) and report the one that fails, as a frame
                # that fails under any other solver is.
                fitted = []
                for i in list(members):
                    try:
                        fitted.extend(solve([i]))
                    except (RuntimeError, ValueError) as exc:
                        failed[i] = exc
                members = [i for i in members if i not in failed]
            seconds = time.time() - started
            for i, result in zip(members, fitted):
                results[i] = result
                parameters[i] = result.parameters
                stages[i].append({"stage": stage, "success": bool(result.success),
                                  "objective": result.objective,
                                  "iterations": result.iterations,
                                  "seconds": round(seconds / len(members), 2),
                                  "batch_seconds": round(seconds, 2),
                                  "batch_frames": len(members)})
        for i in members:
            frames[i].timing["stages"] = round(sum(s["seconds"] for s in stages[i]), 2)

    for index, exc in failed.items():
        outcomes[index] = (observations[index], exc)
        del frames[index]
    share = prepared / max(len(frames), 1)
    for index, frame in frames.items():
        observation = observations[index]
        started = time.time()
        # Each frame's later timings start when its own finishing does.
        frame.clock[0] = started
        try:
            frame.objective.rebind(frame.order)
            row = _finish_frame(context, observation, settings, frame, results[index],
                                stages[index], write_arrays=write_arrays, output_dir=output_dir)
        except (RuntimeError, ValueError) as exc:
            outcomes[index] = (observation, exc)
            continue
        row["seconds"] = round(share + sum(s["seconds"] for s in stages[index])
                               + time.time() - started, 1)
        outcomes[index] = (observation, row)
    return outcomes, objective


def _prepare_frame(context, observation, settings: StandardFitSettings, objective, *,
                   response=None, blaze=None, blaze_fallback=False):
    """Everything of one frame's fit that comes before the stages.

    The order cut and masked, the blaze and response divided out, the start,
    the stellar-velocity rule, and the compiled objective rebound onto this
    frame (or built). Returned as a namespace the stages and
    :func:`_finish_frame` read.
    """

    from tellurix import (
        ArrayOpacityBackend, OrderObjective, TelluricModel, TelluricParameters, SpectralOrder,
        chebyshev_continuum, fit_order, ils_fingerprint, log_continuum_start,
        resample_stellar_continuum,
    )

    rule = settings.order_rule
    timing, clock = {}, [time.time()]

    def mark(name):
        timing[name] = round(time.time() - clock[0], 2)
        clock[0] = time.time()

    number = context["number"]
    model, fit_model = context["model"], context["fit_model"]
    profile, grid = context["profile"], context["grid"]
    extracted = observation.order(number)
    level = continuum_level(extracted, rule["continuum_percentile"])
    order = igrins_spectral_order(
        extracted, source_flux_model_grid=context["source"],
        saturation_floor=rule["saturation_floor"],
        throughput_floor=rule["throughput_floor"],
        continuum_percentile=rule["continuum_percentile"],
        # With a flat source the hydrogen series is unmodelled and has to go.
        # With a real A0V model it is the thing being tested, so it stays.
        mask_hydrogen_kms=rule["mask_hydrogen_kms"] if settings.stellar == "flat" else None)
    if int(np.count_nonzero(order.mask)) < rule["minimum_pixels"]:
        raise RuntimeError(
            f"order {number} keeps {int(np.count_nonzero(order.mask))} pixels, "
            f"below the {rule['minimum_pixels']} this fit requires")
    blaze_pixels = None
    if blaze is not None:
        # The lamp's blaze, by detector column. Dividing it out leaves the
        # continuum only the lamp-to-star colour -- the steep order-end
        # roll-off a degree-9 polynomial cannot follow is most of what the
        # response pattern was absorbing (tellurix_igrins.flat).
        blaze_pixels = blaze.blaze_on(number, extracted.pixel)
        # An order the lamp cannot give a blaze for -- untraced, or its light
        # absorbed by the air it crossed -- is, under the fallback (the
        # driver's --blaze auto), fitted without one rather than dropped.
        # Those are the deepest telluric orders (DCT 2018: K72-73 water,
        # K89-95 CO2, H98 and H121-124), the ones a run is least able to lose.
        # A blaze named explicitly keeps the old refusal, so the published
        # blazeB9_* runs reproduce.
        if blaze_pixels is None and not blaze_fallback:
            raise RuntimeError(f"order {number} has no usable blaze in the {blaze.band} "
                               "flat (not traced, or the lamp's own absorption is too deep)")
    if blaze_pixels is not None:
        order, blaze_pixels = divide_out_blaze(order, blaze_pixels)
    if response is not None:
        scale = 1.0 + np.clip(np.asarray(response, dtype=float), -0.8, 5.0)
        order = SpectralOrder(
            order.wavelength_vacuum_nm, np.asarray(order.flux) / scale,
            np.asarray(order.uncertainty) / scale, mask=order.mask,
            zenith_angle_deg=order.zenith_angle_deg,
            source_flux_model_grid=order.source_flux_model_grid)
    mark("order")

    degree = settings.continuum_degree
    usable = np.asarray(order.flux)[np.asarray(order.mask)]
    fixed = settings.fixed_columns.get(number, {})
    frame_key = "_".join(observation.path.name.split(".")[0].split("_")[1:3])
    pinned_velocity = settings.stellar_velocity_kms.get(frame_key)
    fit_stellar = settings.stellar != "flat" and pinned_velocity is None
    parameters = TelluricParameters(
        log_column_scales={s: fixed.get(s, 0.0) for s in model.species},
        velocity_kms=0.0, wavelength_stretch=0.0,
        # R = 45,000 in FWHM is 6.66 km/s, so 2.83 km/s in sigma.
        lsf_sigma_kms=299792.458 / (settings.resolving_power * 2.3548200),
        continuum_coeffs=np.concatenate([[float(np.log(np.median(usable)))], np.zeros(degree)]),
        log_jitter=float(np.log(np.median(np.asarray(order.uncertainty)[np.asarray(order.mask)]))),
        stellar_velocity_kms=pinned_velocity if pinned_velocity is not None else 0.0)
    velocity_chi = None
    if settings.stellar != "flat":
        velocity_chi = stellar_velocity_sensitivity(
            context["source"], model.wavenumber_cm1, order, degree)
        if velocity_chi < rule["stellar_velocity_min_chi"]:
            fit_stellar = False

    reused = False
    if objective is not None:
        try:
            objective = objective.rebind(order)
            reused = True
        except ValueError:
            objective = None
    if objective is None:
        objective = OrderObjective(fit_model, order, degree + 1, jitter=settings.jitter)
        # Force the compilation here so the stage timings measure fitting, not
        # the one-time XLA cost that would otherwise land on the first stage.
        if settings.solver == "trf":
            # The least-squares solver uses the residuals and their Jacobian
            # only, never the value-and-gradient.
            objective.residuals(objective.codec.pack(parameters))
            objective.jacobian(objective.codec.pack(parameters))
        elif settings.solver == "lbfgsb":
            objective(objective.codec.pack(parameters))
        # The device solver ("lm") is one compiled program of its own, built on
        # its first call; compiling anything here would be wasted.
    mark("compile_objective")

    # From this frame's own flux only -- never another frame's fit, which would
    # pull frames together (see the package notes on warm-starting).
    if settings.continuum_start == "linear":
        first = stage_bounds(stages_for(settings.stellar)[0], model.species,
                             context["free_species"], parameters, degree,
                             fit_stellar=fit_stellar,
                             continuum_bound=rule["continuum_bound"], fixed_columns=fixed,
                             constant_bound=rule["continuum_constant_bound"])
        parameters = log_continuum_start(
            objective, parameters,
            bounds=[first[f"continuum_{index}"] for index in range(degree + 1)])
    mark("continuum_start")

    return SimpleNamespace(
        extracted=extracted, level=level, order=order, blaze_pixels=blaze_pixels,
        degree=degree, fixed=fixed, fit_stellar=fit_stellar, velocity_chi=velocity_chi,
        parameters=parameters, objective=objective, reused=reused,
        timing=timing, clock=clock, response=response)


def _frame_bounds(context, settings, frame, stage, parameters):
    rule = settings.order_rule
    return stage_bounds(stage, context["model"].species, context["free_species"], parameters,
                        frame.degree, fit_stellar=frame.fit_stellar,
                        continuum_bound=rule["continuum_bound"], fixed_columns=frame.fixed,
                        constant_bound=rule["continuum_constant_bound"])


def _mark(frame, name):
    frame.timing[name] = round(time.time() - frame.clock[0], 2)
    frame.clock[0] = time.time()


def _finish_frame(context, observation, settings: StandardFitSettings, frame, result, stages, *,
                  write_arrays=True, output_dir=None):
    """Everything of one frame's fit after the stages: products, arrays, the row."""

    from tellurix import (
        ArrayOpacityBackend, OrderObjective, TelluricModel, TelluricParameters, SpectralOrder,
        chebyshev_continuum, fit_order, ils_fingerprint, log_continuum_start,
        resample_stellar_continuum,
    )


    rule = settings.order_rule
    number = context["number"]
    model = context["model"]
    profile, grid = context["profile"], context["grid"]
    extracted, level, order = frame.extracted, frame.level, frame.order
    blaze_pixels, fit_stellar, velocity_chi = frame.blaze_pixels, frame.fit_stellar, frame.velocity_chi
    objective, reused, response, timing = frame.objective, frame.reused, frame.response, frame.timing
    parameters = result.parameters

    def mark(name):
        _mark(frame, name)

    # The star alone, compiled once per order and kept beside the objective it
    # belongs to: called eagerly, predict dispatches op by op and cost 70 ms an
    # order-frame. It reads only the wavelengths and the source, which reusing
    # the objective already guarantees are this order's.
    cached = context.get("_star_only")
    if cached is None or cached[0] is not objective:
        import jax
        star_only = TelluricModel(
            profile, grid,
            ArrayOpacityBackend({s: np.zeros((len(profile.temperature_k), grid.size))
                                 for s in model.species}),
            accuracy_mode="fast", max_lsf_sigma_kms=PHYSICS["max_lsf_sigma_kms"],
            pixel_integration=PHYSICS["pixel_integration"])
        codec, star_order = objective.codec, order
        cached = (objective, jax.jit(
            lambda vector: star_only.predict(star_order, codec.unpack(vector))))
        context["_star_only"] = cached
    fitted_vector = objective.codec.pack(parameters)
    stellar_only_pixels = np.asarray(cached[1](fitted_vector))
    mark("star_only")

    # Everything saved is re-evaluated without the precomputation's
    # approximation: the cross sections exactly at the fitted columns (one
    # kernel call on a compilation cached on the model), through the
    # objective's compiled products -- the same as predict on the model
    # refrozen there, whose first-order term is zero at that point.
    exact_cross_sections = model.precompute_opacity(
        parameters, self_broadening="frozen").opacity.values
    native_model, exact_transmission = objective.products(
        fitted_vector, cross_sections=exact_cross_sections)
    wavenumber = 1.0e7 / np.asarray(order.wavelength_vacuum_nm)
    axis = np.argsort(wavenumber)
    nu = wavenumber[axis]
    _stellar_continuum = (None if context.get("stellar") is None
                          else resample_stellar_continuum(context["stellar"], nu))
    mask = np.asarray(order.mask)[axis]
    observed = np.asarray(order.flux)[axis]
    model_flux = native_model[axis]
    star = stellar_only_pixels[axis]
    transmission = np.interp(nu, np.asarray(model.wavenumber_cm1), exact_transmission)
    # predict()'s own continuum axis runs over [-1, 1] with ascending
    # wavelength, which is descending wavenumber, so it reverses with the rest.
    native_continuum = np.asarray(chebyshev_continuum(
        parameters.continuum_coeffs, np.linspace(-1.0, 1.0, len(order.wavelength_vacuum_nm))))
    continuum = native_continuum[axis]
    reliable = mask & (transmission >= settings.min_transmission)
    if int(reliable.sum()) < rule["minimum_reliable"]:
        # A band that is opaque end to end -- the 2.0 um CO2 band at high water,
        # say -- is a legitimate outcome, but it has nothing to report. Skipping
        # it keeps a NaN row out of the record.
        raise RuntimeError(
            f"order {number} leaves {int(reliable.sum())} pixels above a transmission of "
            f"{settings.min_transmission}; nothing to measure")
    corrected = (observed / np.maximum(np.abs(model_flux), 1e-6)) * star

    plp_telluric = (np.asarray(extracted.telluric_model)[axis]
                    if extracted.telluric_model is not None else None)
    comparison = {}
    if plp_telluric is not None:
        both = reliable & np.isfinite(plp_telluric)
        if int(both.sum()) >= 64:
            difference = transmission[both] - plp_telluric[both]
            comparison = {
                "plp_pixels": int(both.sum()),
                "plp_median_difference": float(np.median(difference)),
                "plp_rms_difference": float(np.sqrt(np.mean(difference**2))),
                "plp_max_difference": float(np.max(np.abs(difference))),
            }

    residual = observed - model_flux
    sigma = np.asarray(order.uncertainty)[axis]
    pixel_sigma = float(np.median(sigma[mask]))
    residual_rms = float(np.sqrt(np.mean(residual[reliable] ** 2))) if reliable.any() else float("nan")
    mark("products")

    # The fractional model error on the order's own axis, which is what the
    # night's other frames are averaged over to find the fixed pattern. Only
    # where the model is well above zero: in a saturated core the ratio is
    # meaningless and would dominate a median.
    deep = native_model > 0.2 * native_continuum
    fractional = np.where(
        np.asarray(order.mask) & deep,
        (np.asarray(order.flux) - native_model) / np.maximum(native_model, 1e-12), np.nan)

    stem = observation.path.name.split(".")[0]
    if output_dir is not None and write_arrays:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Outside the fitted pixels the Chebyshev continuum is an
        # extrapolation, and over a masked stretch of a deep order it runs to
        # 1e10 or to 1e-34, so everything that carries it is blank there, as
        # observed is (DCT 2018 K93: corrected reached 1.6e12 where the
        # fitted pixels stay under 50). transmission carries no continuum.
        def fitted(values):
            return np.where(mask, values, np.nan)

        arrays = dict(
            wavenumber_cm1=nu, observed=fitted(observed),
            model_flux=fitted(model_flux), transmission=transmission,
            corrected=fitted(corrected),
            # The A0V model's own continuum. This band carries the Brackett
            # bound-free edge at 1458.8 nm, a 5.6% step at 9500 K, which no
            # fitted polynomial can represent and which lands inside the two
            # bluest H orders.
            **({} if _stellar_continuum is None else {"stellar_continuum": _stellar_continuum}),
            stellar_only=fitted(star), continuum=fitted(continuum), residual=fitted(residual),
            uncertainty=sigma, mask=mask, reliable=reliable)
        if plp_telluric is not None:
            arrays["plp_telluric"] = plp_telluric
        if extracted.plp_continuum is not None:
            arrays["plp_continuum"] = np.asarray(extracted.plp_continuum)[axis]
        if response is not None:
            arrays["response_pattern"] = np.asarray(response)[axis]
        if blaze_pixels is not None:
            arrays["blaze"] = np.asarray(blaze_pixels)[axis]
        np.savez_compressed(output_dir / f"{stem}_{extracted.name}.npz", **arrays)

    names = list(objective.codec.names)
    deviation = (np.sqrt(np.clip(np.diag(result.covariance), 0.0, None))
                 if result.covariance is not None else np.zeros(len(names)))
    row = {
        "order": number,
        "band": extracted.band,
        "name": extracted.name,
        "v1": context["v1"], "v2": context["v2"],
        "pixels": int(mask.size), "grid_points": int(grid.size),
        "kept": int(mask.sum()), "reliable": int(reliable.sum()),
        "blaze_applied": blaze_pixels is not None,
        "stellar_velocity_fitted": bool(fit_stellar),
        "stellar_velocity_chi": float("nan") if velocity_chi is None else velocity_chi,
        "continuum_level_counts": float(level),
        "zenith_angle_deg": float(order.zenith_angle_deg),
        "airmass": float(1.0 / np.cos(np.radians(order.zenith_angle_deg))),
        "lines": {k: int(np.asarray(v.nu_lines).size) for k, v in context["databases"].items()},
        "absent_species": context["absent"],
        "free_species": context["free_species"],
        "max_optical_depth": {k: round(v, 4) for k, v in context["optical_depth"].items()},
        "log_column_scales": {s: float(parameters.log_column_scales[s]) for s in model.species},
        "sigma": {n: float(d) for n, d in zip(names, deviation)},
        "at_bound": list(result.at_bound or ()),
        "condition_number": (float(result.condition_number)
                             if result.condition_number is not None else None),
        "velocity_kms": float(parameters.velocity_kms),
        "stellar_velocity_kms": float(parameters.stellar_velocity_kms),
        "lsf_sigma_kms": float(parameters.lsf_sigma_kms),
        "resolving_power_fitted": float(
            299792.458 / (2.3548200 * float(parameters.lsf_sigma_kms))),
        "log_jitter": float(parameters.log_jitter),
        # The fitted jitter in units of the median pixel uncertainty. Not a
        # failure test on its own: on K92-94 it sits near 30 on every run, the
        # jitter absorbing deep-line model error in pixels the z below excludes.
        # A proportional jitter is a fraction of the model: its typical size
        # in flux is that fraction of the median model.
        "jitter_over_noise": (float(np.exp(parameters.log_jitter))
                              * (float(np.median(model_flux[mask]))
                                 if settings.jitter == "proportional" else 1.0)) / pixel_sigma,
        "continuum_coeffs": [float(c) for c in np.asarray(parameters.continuum_coeffs)],
        "pixel_sigma": pixel_sigma,
        "residual_rms": residual_rms,
        "residual_rms_over_noise": residual_rms / pixel_sigma,
        # Per pixel, residual over its own uncertainty. residual_rms_over_noise
        # divides by the *median* uncertainty, so it moves when anything
        # reweights the order -- dividing out a blaze raised it 8% in K on
        # DCT 2018 while this fell 10%. Compare runs with different continuum
        # models by this one.
        "residual_z_rms": (float(np.sqrt(np.mean((residual[reliable] / sigma[reliable]) ** 2)))
                           if reliable.any() else float("nan")),
        "median_transmission": float(np.median(transmission[mask])),
        "all_stages_converged": all(s["success"] for s in stages),
        "mt_ckd_version": context["mt_ckd_version"],
        "reused_compilation": reused,
        "stages": stages,
        "timing": timing,
        **comparison,
    }

    # The record is the run's product; the .npz above is a regenerable cache.
    # Keyed on frame and order, because that is what identifies a row here --
    # the atlas keyed on page and epoch.
    correlation = (result.correlation if result.correlation is not None
                   else np.zeros((len(names), len(names))))
    ils_velocity, ils_profile = ils_fingerprint(
        None, float(parameters.lsf_sigma_kms), model.velocity_step_kms)
    row["_record"] = {
        "frame": stem, "order": extracted.name,
        "page_sha256": observation.sha256["spec"],
        "log_column_scales": row["log_column_scales"],
        "continuum_coeffs": np.asarray(parameters.continuum_coeffs, dtype=float),
        "v1": context["v1"], "v2": context["v2"], "mopd_cm": 0.0,
        "pixels": row["pixels"], "grid_points": row["grid_points"],
        "reliable": row["reliable"],
        "velocity_kms": row["velocity_kms"],
        "stellar_velocity_kms": row["stellar_velocity_kms"],
        "wavelength_stretch": 0.0, "lsf_sigma_kms": row["lsf_sigma_kms"],
        "log_jitter": row["log_jitter"], "pixel_sigma": pixel_sigma,
        "jitter_over_noise": row["jitter_over_noise"],
        "blaze_applied": row["blaze_applied"],
        "stellar_velocity_fitted": row["stellar_velocity_fitted"],
        "stellar_velocity_chi": row["stellar_velocity_chi"],
        "residual_rms": residual_rms,
        "residual_rms_over_noise": row["residual_rms_over_noise"],
        "residual_z_rms": row["residual_z_rms"],
        "reduced_chi2": 0.0, "median_transmission": row["median_transmission"],
        "continuum_level": row["continuum_level_counts"], "continuum_level_pixels": 0,
        "condition_number": row["condition_number"] or 0.0,
        "all_stages_converged": row["all_stages_converged"],
        "negligible_telluric": not context["free_species"],
        "free_species": "+".join(context["free_species"]),
        "at_bound": "+".join(row["at_bound"]),
        "sigma": deviation, "correlation": correlation,
        "ils_velocity_kms": ils_velocity, "ils_profile": ils_profile,
        # Columns the atlas had no use for.
        "band": extracted.band, "order_number": number,
        "order_source": observation.order_source,
        "airmass": row["airmass"], "zenith_angle_deg": row["zenith_angle_deg"],
        "mjd": observation.mjd, "telescope": observation.telescope,
        "object": observation.object_name, "date_obs": observation.date_obs,
        "surface_temperature_k": observation.surface["temperature_k"] or 0.0,
        "surface_pressure_hpa": observation.surface["pressure_hpa"] or 0.0,
        "surface_humidity_percent": observation.surface["relative_humidity_percent"] or 0.0,
        "reused_compilation": reused,
    }
    row["_parameter_names"] = tuple(names)
    row["_species"] = tuple(model.species)
    row["_fractional_residual"] = fractional
    row["response_pattern_rms"] = (
        float(np.sqrt(np.nanmean(np.asarray(response)[np.asarray(order.mask)] ** 2)))
        if response is not None else 0.0)
    row["_record"]["response_pattern_rms"] = row["response_pattern_rms"]
    return row




def run_provenance(driver: Path, paths: DataPaths, settings: StandardFitSettings, observations,
                   profile_path: Path) -> tuple[dict, dict]:
    """What produced this run, and the identity of everything that went into it.

    Paths alone are not provenance: a line list can be replaced under the same
    name. The hashes are what let a rebuild say whether it is looking at the
    same inputs. ``driver`` is the script that ran; it and this module are both
    hashed, because the driver delegates the fit here and a change in either
    changes the result.
    """

    import jax
    import tellurix
    from tellurix import file_sha256

    driver = Path(driver).resolve()
    fitter = Path(__file__).resolve()
    inputs = {
        "profile": str(profile_path), "profile_sha256": file_sha256(profile_path),
        "stellar": settings.stellar,
        "frames": [str(o.path) for o in observations],
        "frame_sha256": [o.sha256["spec"] for o in observations],
    }
    if settings.stellar != "flat" and Path(settings.stellar).exists():
        inputs["stellar_sha256"] = file_sha256(settings.stellar)
    if paths.mt_ckd.exists():
        inputs["mt_ckd"] = str(paths.mt_ckd)
        inputs["mt_ckd_sha256"] = file_sha256(paths.mt_ckd)
    inputs["aer_line_root"] = str(paths.line_root)
    for species, molecule_id in sorted(MOLECULE_IDS.items()):
        path = paths.line_file(species, molecule_id)
        if path.exists():
            inputs[f"aer_{species}_sha256"] = file_sha256(path)
    table = paths.pressure_shift_table("H2O", settings.h2o_pressure_shift)
    if table is not None:
        inputs["hitran_h2o_pressure_shift"] = str(table)
        inputs["hitran_h2o_pressure_shift_sha256"] = file_sha256(table)
    run = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "driver": driver.name, "driver_sha256": file_sha256(driver),
        "fitter": f"{fitter.parent.name}/{fitter.name}", "fitter_sha256": file_sha256(fitter),
        "tellurix": getattr(tellurix, "__version__", ""),
        "jax": jax.__version__,
    }
    return run, inputs
