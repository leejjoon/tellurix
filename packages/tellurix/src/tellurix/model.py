"""Differentiable transmission and per-order observation model."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Mapping, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from .interpolation import interp
from .types import AtmosphereProfile, SpectralOrder, TelluricParameters

_C_KMS = 299792.458
# Full width at half maximum of sinc(x) = sin(x)/x, in units of 1 / (2 L).
_BOXCAR_FWHM_CONSTANT = 1.20671


def constant_velocity_grid(
    wavelength_min_nm: float,
    wavelength_max_nm: float,
    resolving_power: float = 45_000.0,
    samples_per_resolution: float = 4.0,
    margin_cm1: float = 25.0,
) -> np.ndarray:
    """An ascending wavenumber grid with a constant velocity step, padded.

    Uniform in *log* wavenumber, which is what makes the step a constant
    velocity and lets one grid spacing serve a whole atlas. Nothing here is
    specific to an instrument: ``resolving_power`` and ``samples_per_resolution``
    fully determine the spacing, and every pipeline caller passes both. The
    45,000 default is IGRINS's resolving power and is a convenience for
    benchmarks and tests, not a statement about the grid.

    ``margin_cm1`` is the *line* margin -- padding so that lines outside the
    window still contribute their wings. It is not the grid margin; see
    :func:`trim_wavenumber_grid`, which cuts the result back down.
    """

    if not 0.0 < wavelength_min_nm < wavelength_max_nm:
        raise ValueError("wavelength limits must be positive and increasing")
    if resolving_power <= 0.0 or samples_per_resolution < 2.0 or margin_cm1 < 0.0:
        raise ValueError("invalid resolution, sampling, or margin")
    nu_min = 1.0e7 / wavelength_max_nm - margin_cm1
    nu_max = 1.0e7 / wavelength_min_nm + margin_cm1
    if nu_min <= 0.0:
        raise ValueError("margin extends below zero wavenumber")
    dlog = 1.0 / (resolving_power * samples_per_resolution)
    npoints = int(np.ceil(np.log(nu_max / nu_min) / dlog)) + 1
    return np.geomspace(nu_min, nu_max, npoints)


def trim_wavenumber_grid(
    wavenumber_cm1: np.ndarray, nu_min: float, nu_max: float, margin_cm1: float
) -> np.ndarray:
    """Keep the samples within ``margin_cm1`` of a window, preserving phase.

    Two margins are easily confused. A *line* margin decides which lines can
    reach the window and belongs to line selection; on this atlas 25 cm-1 of it
    leaves 70% of the grid outside any data, and up to 90% on a narrow page.
    A *grid* margin only has to cover what the forward model reaches back for:
    the LSF kernel, the Doppler shifts, and the instrument profile's edge
    padding. A few cm-1 covers all three.

    Trimming rather than regenerating keeps the spacing *and* the phase of the
    original grid, so the trimmed model samples the same wavenumbers and the
    only difference is what was cut. Measured against an untrimmed 25 cm-1
    grid at a 2 cm-1 margin: maximum pixel-flux difference 2.5e-4, confined to
    the outermost pixels, against 5.5e-3 of photon noise.
    """

    grid = np.asarray(wavenumber_cm1, dtype=float)
    if grid.ndim != 1 or np.any(np.diff(grid) <= 0.0):
        raise ValueError("the wavenumber grid must be one-dimensional and increasing")
    if not 0.0 < nu_min < nu_max or margin_cm1 < 0.0:
        raise ValueError("invalid window or margin")
    if grid[0] > nu_min or grid[-1] < nu_max:
        raise ValueError("the grid does not cover the requested window")
    # Take the bracketing sample on each side, so the result always spans the
    # window plus the margin rather than stopping just inside it.
    lower = max(0, int(np.searchsorted(grid, nu_min - margin_cm1, side="right")) - 1)
    upper = min(grid.size, int(np.searchsorted(grid, nu_max + margin_cm1, side="left")) + 1)
    trimmed = grid[lower:upper]
    if trimmed.size < 8:
        raise ValueError("trimming leaves too few samples")
    return trimmed


def chebyshev_continuum(coefficients, x) -> jnp.ndarray:
    """Multiplicative continuum: the exponential of a Chebyshev series on x.

    ``x`` runs over [-1, 1] across the order. Taking the exponential keeps the
    continuum positive for any coefficients, so the fitter never has to be
    stopped from walking through zero.
    """

    coefficients = jnp.asarray(coefficients)
    x = jnp.asarray(x)
    t0 = jnp.ones_like(x)
    total = coefficients[0] * t0
    if coefficients.size > 1:
        t1 = x
        total = total + coefficients[1] * t1
        for index in range(2, coefficients.size):
            t2 = 2.0 * x * t1 - t0
            total = total + coefficients[index] * t2
            t0, t1 = t1, t2
    return jnp.exp(total)


class OpacityBackend(Protocol):
    """Internal seam for prepared opacity implementations."""

    species: tuple[str, ...]

    def cross_sections(
        self,
        temperature_k: jnp.ndarray,
        pressure_bar: jnp.ndarray,
        partial_pressure_bar: Mapping[str, jnp.ndarray],
    ) -> Mapping[str, jnp.ndarray]:
        """Return cross sections in cm2/molecule with shape (layer, wavenumber).

        ``temperature_k`` and ``pressure_bar`` are per-layer arrays shared by
        every species, or mappings from species to its own arrays when the
        profile gives a species its own layer state (see :func:`_line_state`).
        """


class ContinuumBackend(Protocol):
    """Internal seam for continuum optical depth."""

    def optical_depth(
        self, profile: AtmosphereProfile, scaled_vmr: Mapping[str, jnp.ndarray]
    ) -> jnp.ndarray:
        """Return vertical optical depth with shape (layer, wavenumber)."""


class CorrectionBackend(Protocol):
    """Internal seam for an opt-in fixed-profile optical-depth correction."""

    species: tuple[str, ...]

    def validate(self, profile: AtmosphereProfile, wavenumber_cm1: np.ndarray) -> None: ...

    def optical_depth(
        self, profile: AtmosphereProfile, scaled_vmr: Mapping[str, jnp.ndarray]
    ) -> jnp.ndarray: ...

    def mt_ckd_optical_depth(
        self, profile: AtmosphereProfile, scaled_vmr: Mapping[str, jnp.ndarray]
    ) -> jnp.ndarray: ...


class InstrumentProfile(Protocol):
    """Internal seam for a non-Gaussian instrument line shape."""

    def convolve(
        self, spectrum: jnp.ndarray, parameters: TelluricParameters, velocity_step_kms: float
    ) -> jnp.ndarray:
        """Return the spectrum convolved with the instrument profile."""


def _catmull_rom(values: jnp.ndarray, position: jnp.ndarray) -> jnp.ndarray:
    """Interpolate a uniformly spaced array at fractional sample positions.

    Linear interpolation would make the objective's derivative a staircase in
    velocity: it changes slope every time the shift crosses a sample. This
    spline is C1, so the gradient a fitter sees stays continuous.
    """

    count = values.shape[0]
    lower = jnp.floor(position)
    fraction = position - lower
    index = lower.astype(jnp.int32)

    def at(offset: int) -> jnp.ndarray:
        return values[jnp.clip(index + offset, 0, count - 1)]

    p0, p1, p2, p3 = at(-1), at(0), at(1), at(2)
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * fraction
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * fraction**2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * fraction**3
    )


def _gaussian_convolve(
    spectrum: jnp.ndarray, sigma_kms: jnp.ndarray, velocity_step_kms: float, half_width: int
) -> jnp.ndarray:
    offsets = jnp.arange(-half_width, half_width + 1)
    sigma_pixels = jnp.maximum(jnp.asarray(sigma_kms) / velocity_step_kms, 1.0e-6)
    kernel = jnp.exp(-0.5 * (offsets / sigma_pixels) ** 2)
    kernel = kernel / jnp.sum(kernel)
    padded = jnp.pad(spectrum, (half_width, half_width), mode="edge")
    return jnp.convolve(padded, kernel, mode="valid")


@dataclass(frozen=True)
class BoxcarFTSInstrumentProfile:
    """Unapodized FTS sinc profile, with a Gaussian for residual broadening.

    A Fourier transform spectrometer truncates its interferogram at the maximum
    optical path difference, so its line shape is ``sinc(2 pi L dnu)`` and its
    transfer function is a boxcar in optical path difference. That is applied
    here by multiplying the transform of the spectrum, because the sinc decays
    only as 1/x and any truncated kernel would be wrong at every half width.

    The sinc is the measured, known part of the profile. ``lsf_sigma_kms``
    remains free and absorbs what is left -- coadd smearing, macroturbulence
    mismatch, and the residual apodization the measurement does not resolve.

    The model grid is uniform in log wavenumber, so this applies a profile of
    constant *velocity* width, while a real FTS profile has constant width in
    wavenumber. Across a window of fractional width w the resulting width error
    is w; it is 0.4% across a 20 cm-1 window at 5000 cm-1.
    """

    mopd_cm: float
    wavenumber_center_cm1: float
    max_residual_sigma_kms: float = 5.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.mopd_cm) or self.mopd_cm <= 0.0:
            raise ValueError("maximum optical path difference must be finite and positive")
        if not np.isfinite(self.wavenumber_center_cm1) or self.wavenumber_center_cm1 <= 0.0:
            raise ValueError("the profile's center wavenumber must be finite and positive")
        if not np.isfinite(self.max_residual_sigma_kms) or self.max_residual_sigma_kms < 0.0:
            raise ValueError("the residual broadening bound must be finite and nonnegative")

    @property
    def first_zero_kms(self) -> float:
        """Velocity offset of the first zero of the sinc."""

        return _C_KMS / (2.0 * self.mopd_cm * self.wavenumber_center_cm1)

    @property
    def fwhm_cm1(self) -> float:
        return _BOXCAR_FWHM_CONSTANT / (2.0 * self.mopd_cm)

    @property
    def resolving_power(self) -> float:
        return self.wavenumber_center_cm1 / self.fwhm_cm1

    def convolve(self, spectrum, parameters, velocity_step_kms):
        count = spectrum.shape[0]
        # Edge padding keeps the cyclic transform from folding the far end of
        # the order into the near end through the sinc's slowly decaying wings.
        pad = count // 2
        padded = jnp.pad(spectrum, (pad, pad), mode="edge")
        frequency = jnp.fft.rfftfreq(padded.shape[0], d=velocity_step_kms)
        transfer = (frequency <= 1.0 / (2.0 * self.first_zero_kms)).astype(padded.dtype)
        convolved = jnp.fft.irfft(jnp.fft.rfft(padded) * transfer, n=padded.shape[0])[pad : pad + count]
        if self.max_residual_sigma_kms <= 0.0:
            return convolved
        half_width = int(np.ceil(5.0 * self.max_residual_sigma_kms / velocity_step_kms))
        return _gaussian_convolve(convolved, parameters.lsf_sigma_kms, velocity_step_kms, half_width)


def _line_state(profile: AtmosphereProfile, species):
    """``(temperature, pressure, own_pressure)`` for the line opacity of ``species``.

    Shared arrays when no species has its own layer state, which hands the
    backend exactly what it was always given; per-species mappings otherwise.
    ``own_pressure`` maps every species to the pressure its self-broadening
    partial pressure is formed from.
    """

    if not profile.has_species_state:
        temperature = jnp.asarray(profile.temperature_k)
        pressure = jnp.asarray(profile.pressure_layer_bar)
        return temperature, pressure, {s: pressure for s in species}
    temperature = {s: jnp.asarray(profile.line_temperature_k(s)) for s in species}
    pressure = {s: jnp.asarray(profile.line_pressure_bar(s)) for s in species}
    return temperature, pressure, pressure


def _nonnegative(cross_sections):
    """Clip each species' cross sections at zero.

    A no-op without line coupling, whose cross sections are never negative. With
    it, ``Y p Im w`` dips below zero between lines; clipping here, where every
    path meets, keeps the live kernel, the precomputed arrays and every rebuild
    the same model. How negative is tolerable is decided once, by
    :meth:`TelluricModel.precompute_opacity`, which sees the values unclipped.
    """
    return {species: jnp.maximum(value, 0.0) for species, value in cross_sections.items()}


class NegativeOpacityError(ValueError):
    """A precomputed optical depth more negative than the caller tolerates.

    First-order line coupling adds ``Y p Im w``, which is negative on one side of
    every coupled line; far from a band's lines nothing outweighs it, and in the
    far wing of a very strong band (CO2 at 2400 cm-1) the sum goes clearly
    negative, which no transmission can represent. ``minimum`` is the most
    negative single-layer optical depth, at the reference columns.
    """

    def __init__(self, species: str, minimum: float, tolerance: float):
        super().__init__(f"{species} layer optical depth reaches {minimum:.3g}, "
                         f"beyond the {tolerance:.3g} tolerated")
        self.species, self.minimum, self.tolerance = species, float(minimum), float(tolerance)


@dataclass(frozen=True)
class ArrayOpacityBackend:
    """Fixed cross sections for fixtures and precomputed-opacity workflows."""

    values: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        normalized = {name.upper(): np.asarray(value, dtype=float) for name, value in self.values.items()}
        shapes = {value.shape for value in normalized.values()}
        if not normalized or len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError("cross sections must share one (layer, wavenumber) shape")
        if any(np.any(value < 0.0) or np.any(~np.isfinite(value)) for value in normalized.values()):
            raise ValueError("cross sections must be finite and nonnegative")
        object.__setattr__(self, "values", normalized)

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(self.values)

    def cross_sections(self, temperature_k, pressure_bar, partial_pressure_bar):
        del temperature_k, pressure_bar, partial_pressure_bar
        return {name: jnp.asarray(value) for name, value in self.values.items()}


@dataclass(frozen=True)
class LinearizedOpacityBackend:
    """Precomputed cross sections, first order in the self-broadening pressure.

    A fitted column scale reaches ``xsvector`` only through the self-broadening
    partial pressure, and only weakly: ``gamma_hitran`` is linear in it and the
    Voigt profile is smooth. Expanding about a reference partial pressure
    therefore captures almost all of that dependence with two fixed arrays,
    which removes the line-by-line kernel -- over 90% of a forward call -- from
    every optimizer iteration while leaving the column scales differentiable.

    Measured on the Kitt Peak profile at 5005-5025 cm-1 against the exact
    calculator, over water columns from 0.50x to 2.72x the reference: maximum
    transmission error 6.7e-4 and rms 2.9e-5, against 5.5e-3 of photon noise.
    Simply holding the cross sections fixed is 23x worse in maximum error
    (1.5e-2) and 70x in rms.
    Accuracy degrades away from the reference, so build this from a converged
    fit when the column is known to be far from the profile's own value.
    """

    values: Mapping[str, np.ndarray]
    derivative: Mapping[str, np.ndarray]
    reference_partial_pressure_bar: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        values = {name.upper(): np.asarray(v, dtype=float) for name, v in self.values.items()}
        derivative = {name.upper(): np.asarray(v, dtype=float) for name, v in self.derivative.items()}
        reference = {
            name.upper(): np.asarray(v, dtype=float)
            for name, v in self.reference_partial_pressure_bar.items()
        }
        if set(values) != set(derivative) or set(values) != set(reference):
            raise ValueError("values, derivative, and reference must cover the same species")
        shapes = {v.shape for v in values.values()} | {v.shape for v in derivative.values()}
        if not values or len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError("cross sections must share one (layer, wavenumber) shape")
        layers = next(iter(shapes))[0]
        if any(v.shape != (layers,) for v in reference.values()):
            raise ValueError("reference partial pressures must have one value per layer")
        if any(np.any(v < 0.0) or np.any(~np.isfinite(v)) for v in values.values()):
            raise ValueError("cross sections must be finite and nonnegative")
        if any(np.any(~np.isfinite(v)) for v in derivative.values()):
            raise ValueError("cross-section derivatives must be finite")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "derivative", derivative)
        object.__setattr__(self, "reference_partial_pressure_bar", reference)

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(self.values)

    def cross_sections(self, temperature_k, pressure_bar, partial_pressure_bar):
        del temperature_k, pressure_bar
        result = {}
        for species, value in self.values.items():
            delta = (
                jnp.asarray(partial_pressure_bar[species])
                - jnp.asarray(self.reference_partial_pressure_bar[species])
            )
            # A cross section cannot be negative. The expansion stays far from
            # this over any column a fit explores; the floor only stops an
            # extrapolated value from turning into a negative optical depth.
            result[species] = jnp.maximum(
                jnp.asarray(value) + jnp.asarray(self.derivative[species]) * delta[:, None], 0.0
            )
        return result


@dataclass(frozen=True)
class ReferenceWaterContinuum:
    """LBLRTM-derived MT_CKD H2O continuum terms at a reference profile.

    Foreign continuum scales linearly with H2O abundance. Self continuum
    scales quadratically. This keeps the fit differentiable while retaining
    the exact LBLRTM spectral shape for the fixed pressure-temperature profile.
    """

    reference_vmr: np.ndarray
    self_optical_depth: np.ndarray
    foreign_optical_depth: np.ndarray

    def __post_init__(self) -> None:
        vmr = np.asarray(self.reference_vmr, dtype=float)
        self_tau = np.asarray(self.self_optical_depth, dtype=float)
        foreign_tau = np.asarray(self.foreign_optical_depth, dtype=float)
        if self_tau.shape != foreign_tau.shape or self_tau.shape[0] != vmr.size:
            raise ValueError("continuum arrays must share shape (layer, wavenumber)")
        if np.any(vmr <= 0.0) or np.any(self_tau < 0.0) or np.any(foreign_tau < 0.0):
            raise ValueError("reference VMR must be positive and optical depths nonnegative")
        object.__setattr__(self, "reference_vmr", vmr)
        object.__setattr__(self, "self_optical_depth", self_tau)
        object.__setattr__(self, "foreign_optical_depth", foreign_tau)

    def optical_depth(self, profile, scaled_vmr):
        del profile
        scale = scaled_vmr["H2O"] / jnp.asarray(self.reference_vmr)
        return (
            jnp.asarray(self.self_optical_depth) * scale[:, None] ** 2
            + jnp.asarray(self.foreign_optical_depth) * scale[:, None]
        )


def lower_layer_mask(profile: AtmosphereProfile, depth_km: float) -> np.ndarray:
    """The layers a lower column of ``depth_km`` covers: the lowest, and those above it.

    Measured from the lowest layer's centre, the only height the profile states
    near the ground; only which layer boundary it falls between matters.
    """

    altitude = np.asarray(profile.altitude_km)
    return altitude <= altitude[-1] + float(depth_km)


class TelluricModel:
    """Prepared high-resolution atmosphere and instrument forward model."""

    def __init__(
        self,
        profile: AtmosphereProfile,
        wavenumber_cm1: np.ndarray,
        opacity: OpacityBackend,
        continuum: ContinuumBackend | None = None,
        max_lsf_sigma_kms: float = 20.0,
        accuracy_mode: str = "fast",
        correction: CorrectionBackend | None = None,
        pixel_integration: str = "simpson",
        instrument: InstrumentProfile | None = None,
        lower_columns: Mapping[str, float] | None = None,
    ) -> None:
        nu = np.asarray(wavenumber_cm1, dtype=float)
        if nu.ndim != 1 or len(nu) < 8 or np.any(np.diff(nu) <= 0.0):
            raise ValueError("wavenumber grid must be strictly increasing with at least eight points")
        dlog = np.diff(np.log(nu))
        if not np.allclose(dlog, dlog[0], rtol=1e-5, atol=0.0):
            raise ValueError("wavenumber grid must be evenly spaced in log wavenumber")
        if set(opacity.species) - set(profile.vmr):
            raise ValueError("the atmosphere has no VMR profile for an opacity species")
        if accuracy_mode not in ("fast", "mt_ckd", "lblrtm_corrected"):
            raise ValueError("accuracy_mode must be 'fast', 'mt_ckd', or 'lblrtm_corrected'")
        if pixel_integration not in ("simpson", "point"):
            raise ValueError("pixel_integration must be 'simpson' or 'point'")
        if accuracy_mode == "fast" and correction is not None:
            raise ValueError("a correction requires accuracy_mode='mt_ckd' or 'lblrtm_corrected'")
        if accuracy_mode == "lblrtm_corrected" and correction is None:
            raise ValueError("accuracy_mode='lblrtm_corrected' requires a correction template")
        if accuracy_mode == "lblrtm_corrected" and profile.has_species_state:
            # The template is LBLRTM minus tellurix on one shared state per layer.
            raise ValueError("an LBLRTM correction cannot be applied to a profile whose "
                             "species have their own layer state")
        if accuracy_mode == "lblrtm_corrected" and continuum is not None:
            raise ValueError("LBLRTM-corrected mode already includes the H2O continuum")
        if accuracy_mode == "mt_ckd" and (continuum is None) == (correction is None):
            raise ValueError(
                "accuracy_mode='mt_ckd' requires exactly one continuum backend or correction template"
            )
        if correction is not None:
            if accuracy_mode == "mt_ckd":
                validate_mt_ckd = getattr(correction, "validate_mt_ckd", None)
                if validate_mt_ckd is None or not hasattr(correction, "mt_ckd_optical_depth"):
                    raise TypeError("mt_ckd mode requires an MT_CKD correction template")
                validate_mt_ckd(profile, nu)
            else:
                correction.validate(profile, nu)
                validate_opacity = getattr(correction, "validate_opacity", None)
                if validate_opacity is not None:
                    validate_opacity(opacity)
        self.profile = profile
        self.wavenumber_cm1 = jnp.asarray(nu)
        self.opacity = opacity
        correction_species = correction.species if accuracy_mode == "lblrtm_corrected" else ()
        self.species = tuple(dict.fromkeys((*opacity.species, *correction_species)))
        # A species' lowest layers may carry a second free scale, ``<SPECIES>_LOW``,
        # multiplying on top of its whole-column one. One scale on an ERA5 profile
        # cannot move water between the boundary layer and the free troposphere, and
        # two Kitt Peak spectra of one day wanted the same water above 680 hPa and
        # 2.5x different amounts below it: one profile shape served neither, and the
        # misfit looked like line widths that differed with air mass.
        lower_layers = {}
        for name, depth_km in (lower_columns or {}).items():
            name = name.upper()
            if name not in profile.vmr:
                raise ValueError(f"the atmosphere has no VMR profile for lower-column species {name}")
            if not float(depth_km) > 0.0:
                raise ValueError("a lower column's depth must be positive")
            lower_layers[name] = lower_layer_mask(profile, float(depth_km))
        self.lower_layers = lower_layers
        self.column_parameters = (*self.species, *(f"{name}_LOW" for name in lower_layers))
        bind_continuum = getattr(continuum, "bind", None)
        self.continuum = bind_continuum(profile) if bind_continuum is not None else continuum
        self.accuracy_mode = accuracy_mode
        self.correction = correction
        self.pixel_integration = pixel_integration
        self.instrument = instrument
        self.velocity_step_kms = float(dlog[0] * _C_KMS)
        self.kernel_half_width = int(np.ceil(5.0 * max_lsf_sigma_kms / self.velocity_step_kms))

    @classmethod
    def prepare(cls, profile, wavenumber_cm1, opacity, **kwargs) -> "TelluricModel":
        return cls(profile, wavenumber_cm1, opacity, **kwargs)

    def precompute_opacity(
        self,
        parameters: TelluricParameters | None = None,
        self_broadening: str = "linear",
        relative_step: float = 0.25,
        negative_tolerance: float = 0.0,
    ) -> "TelluricModel":
        """Return a copy whose cross sections are precomputed for this profile.

        The line-by-line kernel is over 90% of a forward call, yet a fitted
        parameter reaches it only through the self-broadening partial pressure.
        Evaluating it once here and carrying the result as fixed arrays makes an
        optimizer iteration roughly thirty times cheaper, with the column scales
        still free through the linear ``tau = sigma * column`` factor and the
        continuum. Everything else in the model is unchanged, so the returned
        copy is used exactly like the original.

        ``self_broadening="linear"`` expands to first order about the reference
        partial pressure, which holds over a wide range of columns and needs no
        iteration. ``"frozen"`` drops that term entirely; it is cheaper to build
        but only accurate near the reference, so a fit using it must be repeated
        from its own result until the column stops moving.

        ``parameters`` sets the reference column scales; the profile's own
        values are used when it is omitted. The derivative is a central
        difference of ``relative_step`` times the reference partial pressure,
        because a JVP through the calculator's out-of-range ``lax.cond`` is
        batched into a select that evaluates the dense fallback branch.

        ``negative_tolerance`` is how negative a single layer's optical depth,
        at the reference columns, may be before the cross sections are refused
        with :class:`NegativeOpacityError`; anything within it is clipped to
        zero. Only line coupling makes them negative. The default refuses every
        negative value, which is what the fixed-array backends require.
        """

        if self_broadening not in ("linear", "frozen"):
            raise ValueError("self_broadening must be 'linear' or 'frozen'")
        if not 0.0 < relative_step < 1.0:
            raise ValueError("relative_step must lie between zero and one")
        if not negative_tolerance >= 0.0:
            raise ValueError("negative_tolerance must be nonnegative")
        temperature, pressure, own = _line_state(self.profile, self.opacity.species)
        vmr_scaled = self._scaled_vmr({} if parameters is None else parameters.log_column_scales)
        reference = {
            species: own[species] * vmr_scaled[species] for species in self.opacity.species
        }
        # One compilation, reused for all three evaluations here and for every
        # later call on this model. Called eagerly the kernel dispatches
        # operation by operation and costs more than the whole fit it is meant
        # to accelerate; compiled afresh each time, it costs seconds.
        cached = getattr(self, "_cross_section_evaluator", None)
        if cached is None or cached[0] is not self.opacity:
            backend = self.opacity
            evaluate = jax.jit(
                lambda partial: backend.cross_sections(temperature, pressure, partial)
            )
            self._cross_section_evaluator = (backend, evaluate)
        else:
            evaluate = cached[1]
        values = evaluate(reference)
        air_column = np.asarray(self.profile.air_column_cm2)
        clipped = {}
        for species, value in values.items():
            value = np.asarray(value)
            tau = value * (np.asarray(vmr_scaled[species]) * air_column)[:, None]
            if tau.size and tau.min() < -negative_tolerance:
                raise NegativeOpacityError(species, float(tau.min()), negative_tolerance)
            clipped[species] = np.maximum(value, 0.0)
        values = clipped
        if self_broadening == "frozen":
            backend = ArrayOpacityBackend(
                {species: np.asarray(value) for species, value in values.items()}
            )
        else:
            step = {
                species: relative_step * np.asarray(value)
                for species, value in reference.items()
            }
            upper = evaluate({s: reference[s] + step[s] for s in reference})
            lower = evaluate({s: reference[s] - step[s] for s in reference})
            derivative = {}
            for species, width in step.items():
                # A species with no self pressure has no self-broadening term
                # to expand, and dividing by its zero step would be undefined.
                safe = np.where(width > 0.0, width, 1.0)
                slope = (np.asarray(upper[species]) - np.asarray(lower[species])) / (2.0 * safe)[:, None]
                derivative[species] = np.where((width > 0.0)[:, None], slope, 0.0)
            backend = LinearizedOpacityBackend(
                {species: np.asarray(value) for species, value in values.items()},
                derivative,
                {species: np.asarray(value) for species, value in reference.items()},
            )
        precomputed = copy.copy(self)
        precomputed.opacity = backend
        # The copy's own evaluator would otherwise be the original's, compiled
        # against a backend it no longer holds.
        precomputed._cross_section_evaluator = None
        return precomputed

    def _scaled_vmr(self, scales) -> dict:
        """Every profile VMR times its column scale, and its lower column's below the boundary."""

        vmr_scaled = {}
        for species, vmr in self.profile.vmr.items():
            log_scale = jnp.asarray(scales.get(species, 0.0))
            mask = getattr(self, "lower_layers", {}).get(species)
            if mask is not None:
                log_scale = log_scale + jnp.where(
                    jnp.asarray(mask), jnp.asarray(scales.get(f"{species}_LOW", 0.0)), 0.0)
            vmr_scaled[species] = jnp.asarray(vmr) * jnp.exp(log_scale)
        return vmr_scaled

    def transmission(self, parameters: TelluricParameters, zenith_angle_deg: float = 0.0) -> jnp.ndarray:
        mu = jnp.cos(jnp.deg2rad(zenith_angle_deg))
        return jnp.exp(-self.vertical_optical_depth(parameters) / mu)

    def vertical_optical_depth(self, parameters: TelluricParameters) -> jnp.ndarray:
        """The whole column's optical depth at zenith, summed over layers."""

        temperature, pressure, own = _line_state(self.profile, self.opacity.species)
        vmr_scaled = self._scaled_vmr(parameters.log_column_scales)
        partial_pressure = {
            species: own[species] * vmr_scaled[species] for species in self.opacity.species
        }
        xs = _nonnegative(self.opacity.cross_sections(temperature, pressure, partial_pressure))
        air_column = jnp.asarray(self.profile.air_column_cm2)
        tau = jnp.zeros((air_column.size, self.wavenumber_cm1.size))
        if self.continuum is not None:
            tau = tau + self.continuum.optical_depth(self.profile, vmr_scaled)
        if self.correction is not None:
            if self.accuracy_mode == "mt_ckd":
                tau = tau + self.correction.mt_ckd_optical_depth(self.profile, vmr_scaled)
            else:
                tau = tau + self.correction.optical_depth(self.profile, vmr_scaled)
        for species in self.opacity.species:
            tau = tau + xs[species] * (air_column * vmr_scaled[species])[:, None]
        return jnp.sum(tau, axis=0)

    def species_transmission(
        self, parameters: TelluricParameters, zenith_angle_deg: float = 0.0
    ) -> dict[str, jnp.ndarray]:
        """Each absorber's own transmission, and the continuum's, separately.

        Optical depth is additive, so ``transmission`` is the product of these
        by construction and the two cannot drift apart -- which is the only
        reason a decomposition like this is safe to show anyone. A species'
        cross section depends on its *own* partial pressure through
        self-broadening and on no other species', so the split is exact rather
        than a linearization.

        The continuum is returned under ``"continuum"`` and is kept apart from
        H2O deliberately: it is not a line species, and it is a standing suspect
        in this package's residuals.
        """

        mu = jnp.cos(jnp.deg2rad(zenith_angle_deg))
        return {name: jnp.exp(-tau / mu)
                for name, tau in self.species_vertical_optical_depth(parameters).items()}

    def species_vertical_optical_depth(self, parameters: TelluricParameters) -> dict[str, jnp.ndarray]:
        """Each absorber's, and the continuum's, zenith optical depth, summed over layers."""

        temperature, pressure, own = _line_state(self.profile, self.opacity.species)
        vmr_scaled = self._scaled_vmr(parameters.log_column_scales)
        partial_pressure = {
            species: own[species] * vmr_scaled[species] for species in self.opacity.species
        }
        xs = _nonnegative(self.opacity.cross_sections(temperature, pressure, partial_pressure))
        air_column = jnp.asarray(self.profile.air_column_cm2)

        def collapse(tau: jnp.ndarray) -> jnp.ndarray:
            return jnp.sum(tau, axis=0)

        pieces = {
            species: collapse(xs[species] * (air_column * vmr_scaled[species])[:, None])
            for species in self.opacity.species
        }
        background = jnp.zeros((air_column.size, self.wavenumber_cm1.size))
        if self.continuum is not None:
            background = background + self.continuum.optical_depth(self.profile, vmr_scaled)
        if self.correction is not None:
            if self.accuracy_mode == "mt_ckd":
                background = background + self.correction.mt_ckd_optical_depth(
                    self.profile, vmr_scaled)
            else:
                background = background + self.correction.optical_depth(
                    self.profile, vmr_scaled)
        if self.continuum is not None or self.correction is not None:
            pieces["continuum"] = collapse(background)
        return pieces

    def _convolve_lsf(self, spectrum: jnp.ndarray, sigma_kms: jnp.ndarray) -> jnp.ndarray:
        return _gaussian_convolve(spectrum, sigma_kms, self.velocity_step_kms, self.kernel_half_width)

    def _shift_log_uniform(self, values: jnp.ndarray, velocity_kms: jnp.ndarray) -> jnp.ndarray:
        """Doppler-shift a spectrum sampled uniformly in log wavenumber.

        On this grid a shift is a constant translation in samples, so no
        wavelength-space interpolation is needed. The 25 cm-1 padding is far
        wider than any plausible stellar velocity, so clamping at the ends
        never reaches the fitted window.
        """

        shift = jnp.log1p(jnp.asarray(velocity_kms) / _C_KMS) * (_C_KMS / self.velocity_step_kms)
        count = values.shape[0]
        position = jnp.clip(jnp.arange(count) + shift, 0.0, count - 1.0)
        return _catmull_rom(values, position)

    def predict(
        self,
        order: SpectralOrder,
        parameters: TelluricParameters,
        zenith_angle_deg=None,
    ) -> jnp.ndarray:
        """Model flux on the order's pixels.

        ``zenith_angle_deg`` overrides the order's own value and may be a
        tracer. That is what lets one compiled objective serve several
        observations that share a grid but point in different directions --
        :class:`SpectralOrder` validates its own angle eagerly, so a traced one
        cannot be carried there.
        """

        if zenith_angle_deg is None:
            zenith_angle_deg = order.zenith_angle_deg
        wavelength = jnp.asarray(order.wavelength_vacuum_nm)
        x = jnp.linspace(-1.0, 1.0, wavelength.size)
        shifted_wavelength = wavelength * (1.0 + jnp.asarray(parameters.velocity_kms) / _C_KMS)
        shifted_wavelength = shifted_wavelength * (1.0 + jnp.asarray(parameters.wavelength_stretch) * x)

        wavelength_hi = 1.0e7 / self.wavenumber_cm1
        if order.source_flux_model_grid is None:
            source_hi = interp(wavelength_hi, wavelength, jnp.asarray(order.source_flux))
        else:
            model_source = jnp.asarray(order.source_flux_model_grid)
            if model_source.shape != (self.wavenumber_cm1.size,):
                raise ValueError("model-grid source flux must match the model wavenumber grid")
            source_hi = self._shift_log_uniform(model_source, parameters.stellar_velocity_kms)
            # A literal zero is the default and skips the convolution, so a fit
            # that does not free this parameter computes exactly what it did
            # before the parameter existed.
            broadening = parameters.stellar_broadening_kms
            if not (isinstance(broadening, (int, float)) and broadening == 0.0):
                source_hi = self._convolve_lsf(source_hi, jnp.asarray(broadening))
        raw_hi = self.transmission(parameters, zenith_angle_deg) * source_hi
        if self.instrument is None:
            convolved_hi = self._convolve_lsf(raw_hi, jnp.asarray(parameters.lsf_sigma_kms))
        else:
            convolved_hi = self.instrument.convolve(raw_hi, parameters, self.velocity_step_kms)

        pixel_edges = jnp.concatenate(
            [
                shifted_wavelength[:1] - 0.5 * (shifted_wavelength[1:2] - shifted_wavelength[:1]),
                0.5 * (shifted_wavelength[:-1] + shifted_wavelength[1:]),
                shifted_wavelength[-1:] + 0.5 * (shifted_wavelength[-1:] - shifted_wavelength[-2:-1]),
            ]
        )
        center = interp(shifted_wavelength, wavelength_hi[::-1], convolved_hi[::-1])
        if self.pixel_integration == "point":
            # A Fourier transform spectrometer delivers point samples of a
            # band-limited function; averaging over a notional pixel would add
            # a low-pass filter the instrument never applied.
            pixel_average = center
        else:
            left = interp(pixel_edges[:-1], wavelength_hi[::-1], convolved_hi[::-1])
            right = interp(pixel_edges[1:], wavelength_hi[::-1], convolved_hi[::-1])
            pixel_average = (left + 4.0 * center + right) / 6.0
        return chebyshev_continuum(parameters.continuum_coeffs, x) * pixel_average
