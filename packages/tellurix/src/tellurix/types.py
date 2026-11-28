"""Validated public data types used by the forward model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike


class TelluricParameters(NamedTuple):
    """Differentiable atmospheric and per-order nuisance parameters.

    ``log_column_scales`` maps molecule names to natural-log abundance scale
    factors. Continuum coefficients describe log throughput in increasing
    Chebyshev order, which guarantees a positive multiplicative continuum.

    ``velocity_kms`` shifts the whole prediction and is the wavelength-solution
    zero point. ``stellar_velocity_kms`` additionally shifts only the source
    spectrum, and therefore has an effect only for an order that carries
    ``source_flux_model_grid``.

    ``stellar_broadening_kms`` is a Gaussian sigma applied to that model-grid
    source alone, before the atmosphere multiplies it. ``lsf_sigma_kms``
    broadens everything, telluric lines included; a source whose lines are too
    narrow would otherwise be widened through it, and the telluric lines with
    them. Zero (the default) leaves the source untouched.
    """

    log_column_scales: Mapping[str, ArrayLike]
    velocity_kms: ArrayLike
    wavelength_stretch: ArrayLike
    lsf_sigma_kms: ArrayLike
    continuum_coeffs: ArrayLike
    log_jitter: ArrayLike
    stellar_velocity_kms: ArrayLike = 0.0
    stellar_broadening_kms: ArrayLike = 0.0


@dataclass(frozen=True)
class AtmosphereProfile:
    """Layered atmosphere ordered from top to bottom.

    Pressure edges have ``n_layer + 1`` entries and must increase toward the
    ground. Temperatures, altitudes, mean molecular weights, and every VMR
    profile have ``n_layer`` entries. VMR means volume mixing ratio.

    ``mean_pressure_bar`` is the air-density-weighted pressure of each layer,
    as LBLRTM's layer averaging (ALAYER and FPACK) defines it and as
    ``site_profile.weighted_layers`` computes it. When it is given, lines and
    continua both use it. When it is not, each keeps the pressure it always
    used -- the geometric mean of the edges for lines, the arithmetic mean for
    the continua -- so a profile written before the field existed reproduces
    every earlier result exactly.

    ``species_pressure_bar`` and ``species_temperature_k`` optionally give a
    species its own layer state for its line opacity, weighted by that
    species' amount rather than by air (``weighted_layers(absorber_weighted=
    ...)``). Water falls off with height faster than air, so its air-weighted
    state sits above most of its molecules; against a 150-layer reference its
    own state cuts the 12-layer error in a water window 2-6x
    (``scripts/compare_absorber_weighting.py``). Both mappings name the same
    species. Continua stay on the shared
    state. LBLRTM gives every gas one state, so a profile carrying
    these cannot be handed to it. A species named here but absent from ``vmr``
    is ignored, which keeps ``dataclasses.replace(profile, vmr=...)`` subsets
    valid.
    """

    pressure_edges_bar: ArrayLike
    temperature_k: ArrayLike
    altitude_km: ArrayLike
    vmr: Mapping[str, ArrayLike]
    mean_molecular_weight_g_mol: ArrayLike = 28.9647
    gravity_m_s2: ArrayLike = 9.80665
    mean_pressure_bar: ArrayLike | None = None
    species_pressure_bar: Mapping[str, ArrayLike] | None = None
    species_temperature_k: Mapping[str, ArrayLike] | None = None

    def __post_init__(self) -> None:
        edges = np.asarray(self.pressure_edges_bar, dtype=float)
        temperature = np.asarray(self.temperature_k, dtype=float)
        altitude = np.asarray(self.altitude_km, dtype=float)
        if edges.ndim != 1 or temperature.ndim != 1 or altitude.ndim != 1:
            raise ValueError("atmospheric profile arrays must be one-dimensional")
        if len(edges) != len(temperature) + 1 or len(altitude) != len(temperature):
            raise ValueError("pressure edges must have one more value than layer arrays")
        if np.any(~np.isfinite(edges)) or np.any(edges <= 0.0):
            raise ValueError("pressure edges must be finite and positive")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("pressure edges must increase from top to bottom")
        if np.any(~np.isfinite(temperature)) or np.any(temperature <= 0.0):
            raise ValueError("temperatures must be finite and positive")
        if np.any(np.diff(altitude) >= 0.0):
            raise ValueError("altitude must decrease from top to bottom")

        nlayer = len(temperature)
        normalized_vmr: dict[str, np.ndarray] = {}
        for species, values in self.vmr.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != (nlayer,) or np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError(f"invalid VMR profile for {species}")
            normalized_vmr[species.upper()] = arr

        mmw = np.broadcast_to(np.asarray(self.mean_molecular_weight_g_mol, dtype=float), (nlayer,))
        gravity = np.broadcast_to(np.asarray(self.gravity_m_s2, dtype=float), (nlayer,))
        if np.any(mmw <= 0.0) or np.any(gravity <= 0.0):
            raise ValueError("mean molecular weight and gravity must be positive")

        if self.mean_pressure_bar is not None:
            mean_pressure = np.asarray(self.mean_pressure_bar, dtype=float)
            if mean_pressure.shape != (nlayer,) or np.any(~np.isfinite(mean_pressure)):
                raise ValueError("mean pressure must be finite with one value per layer")
            if np.any(mean_pressure <= edges[:-1]) or np.any(mean_pressure >= edges[1:]):
                raise ValueError("mean pressure must lie strictly between its layer's edges")
            object.__setattr__(self, "mean_pressure_bar", mean_pressure)

        own_pressure = {k.upper(): v for k, v in (self.species_pressure_bar or {}).items()}
        own_temperature = {k.upper(): v for k, v in (self.species_temperature_k or {}).items()}
        if set(own_pressure) != set(own_temperature):
            raise ValueError("species pressure and temperature must name the same species")
        if own_pressure and self.mean_pressure_bar is None:
            raise ValueError("a species' own layer state needs the shared mean_pressure_bar")
        for species in own_pressure:
            p = np.asarray(own_pressure[species], dtype=float)
            t = np.asarray(own_temperature[species], dtype=float)
            if p.shape != (nlayer,) or t.shape != (nlayer,):
                raise ValueError(f"{species}'s own layer state needs one value per layer")
            if np.any(~np.isfinite(p)) or np.any(p <= edges[:-1]) or np.any(p >= edges[1:]):
                raise ValueError(f"{species}'s own pressure must lie strictly between its layer's edges")
            if np.any(~np.isfinite(t)) or np.any(t <= 0.0):
                raise ValueError(f"{species}'s own temperature must be finite and positive")
            own_pressure[species], own_temperature[species] = p, t
        object.__setattr__(self, "species_pressure_bar", own_pressure or None)
        object.__setattr__(self, "species_temperature_k", own_temperature or None)

        object.__setattr__(self, "pressure_edges_bar", edges)
        object.__setattr__(self, "temperature_k", temperature)
        object.__setattr__(self, "altitude_km", altitude)
        object.__setattr__(self, "vmr", normalized_vmr)
        object.__setattr__(self, "mean_molecular_weight_g_mol", mmw)
        object.__setattr__(self, "gravity_m_s2", gravity)

    @property
    def pressure_layer_bar(self) -> np.ndarray:
        """The pressure the line opacity is evaluated at.

        ``mean_pressure_bar`` when given, otherwise the geometric mean of the
        edges -- which sits below the air-weighted mean, by 20% in a layer
        spanning a factor of four in pressure.
        """

        if self.mean_pressure_bar is not None:
            return self.mean_pressure_bar
        edges = np.asarray(self.pressure_edges_bar)
        return np.sqrt(edges[:-1] * edges[1:])

    @property
    def has_species_state(self) -> bool:
        """Whether any species in ``vmr`` has its own line-opacity layer state."""

        return any(s in self.vmr for s in (self.species_pressure_bar or {}))

    def line_pressure_bar(self, species: str) -> np.ndarray:
        """The pressure ``species``' line opacity is evaluated at."""

        own = (self.species_pressure_bar or {}).get(species.upper())
        return self.pressure_layer_bar if own is None else own

    def line_temperature_k(self, species: str) -> np.ndarray:
        """The temperature ``species``' line opacity is evaluated at."""

        own = (self.species_temperature_k or {}).get(species.upper())
        return self.temperature_k if own is None else own

    @property
    def continuum_pressure_bar(self) -> np.ndarray:
        """The pressure the continua are evaluated at.

        ``mean_pressure_bar`` when given, otherwise the arithmetic mean of the
        edges: hydrostatic column is proportional to pressure, so that is the
        air-weighted mean of a layer of uniform state.
        """

        if self.mean_pressure_bar is not None:
            return self.mean_pressure_bar
        edges = np.asarray(self.pressure_edges_bar)
        return 0.5 * (edges[:-1] + edges[1:])

    @property
    def air_column_cm2(self) -> np.ndarray:
        """Hydrostatic total molecular column in each layer."""

        avogadro = 6.02214076e23
        delta_pressure_pa = np.diff(np.asarray(self.pressure_edges_bar)) * 1.0e5
        molar_mass_kg_mol = np.asarray(self.mean_molecular_weight_g_mol) * 1.0e-3
        return delta_pressure_pa / np.asarray(self.gravity_m_s2) / molar_mass_kg_mol * avogadro / 1.0e4


@dataclass(frozen=True)
class SpectralOrder:
    """One extracted order on a strictly increasing vacuum-wavelength grid.

    A source spectrum may be supplied either on the pixel grid, as
    ``source_flux``, or on the forward model's high-resolution wavenumber grid,
    as ``source_flux_model_grid``. The pixel-grid form cannot represent
    structure narrower than a pixel and is convolved again by the fitted line
    spread function, so a synthetic stellar spectrum belongs on the model grid.
    The two are mutually exclusive. The model-grid array is checked against the
    grid itself by :class:`~tellurix.model.TelluricModel`, which is the only
    place both are known.
    """

    wavelength_vacuum_nm: ArrayLike
    flux: ArrayLike
    uncertainty: ArrayLike
    mask: ArrayLike | None = None
    source_flux: ArrayLike | None = None
    zenith_angle_deg: float = 0.0
    source_flux_model_grid: ArrayLike | None = None

    def __post_init__(self) -> None:
        wavelength = np.asarray(self.wavelength_vacuum_nm, dtype=float)
        flux = np.asarray(self.flux, dtype=float)
        uncertainty = np.asarray(self.uncertainty, dtype=float)
        if wavelength.ndim != 1 or len(wavelength) < 3:
            raise ValueError("an order needs at least three wavelength pixels")
        if flux.shape != wavelength.shape or uncertainty.shape != wavelength.shape:
            raise ValueError("wavelength, flux, and uncertainty shapes must match")
        if np.any(~np.isfinite(wavelength)) or np.any(np.diff(wavelength) <= 0.0):
            raise ValueError("vacuum wavelength must be finite and strictly increasing")
        if np.any(~np.isfinite(uncertainty)) or np.any(uncertainty <= 0.0):
            raise ValueError("uncertainties must be finite and positive")
        if self.source_flux is not None and self.source_flux_model_grid is not None:
            raise ValueError("supply the source on the pixel grid or the model grid, not both")
        mask = np.ones_like(wavelength, dtype=bool) if self.mask is None else np.asarray(self.mask, dtype=bool)
        source = np.ones_like(wavelength) if self.source_flux is None else np.asarray(self.source_flux, dtype=float)
        if mask.shape != wavelength.shape or source.shape != wavelength.shape:
            raise ValueError("mask and source flux shapes must match wavelength")
        if self.source_flux_model_grid is not None:
            model_source = np.asarray(self.source_flux_model_grid, dtype=float)
            if model_source.ndim != 1 or model_source.size < 8:
                raise ValueError("model-grid source flux must be one-dimensional with at least eight samples")
            if np.any(~np.isfinite(model_source)) or np.any(model_source <= 0.0):
                raise ValueError("model-grid source flux must be finite and positive")
            object.__setattr__(self, "source_flux_model_grid", model_source)
        if not 0.0 <= self.zenith_angle_deg < 90.0:
            raise ValueError("zenith angle must be in [0, 90) degrees")
        object.__setattr__(self, "wavelength_vacuum_nm", wavelength)
        object.__setattr__(self, "flux", flux)
        object.__setattr__(self, "uncertainty", uncertainty)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "source_flux", source)
