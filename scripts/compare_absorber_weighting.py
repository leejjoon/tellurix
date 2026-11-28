#!/usr/bin/env python
"""Would weighting each layer's pressure and temperature by the absorber help?

LBLRTM, and tellurix with it, gives every gas in a layer the same pressure and
temperature, weighted by air density. Water falls off faster than air, so its
air-weighted layer state sits above where its molecules are. This builds the
default 12 layers from the same ERA5 columns as ``compare_layering.py`` and
compares, against the same 150-layer air-weighted reference and with the same
fit (H2O, CO2 and CH4 column scales and a linear continuum, R=45,000):

- ``weighted``: air-weighted pressure and temperature for every gas (default);
- ``h2o_absorber``: H2O's pressure and temperature weighted by water amount,
  the other gases air-weighted;
- ``absorber``: every gas's pressure and temperature weighted by its own amount.

Amounts are identical in all three; only the state at which each gas's
cross-sections are evaluated changes. The states come from the package's own
option (``build_era5_profile(absorber_weighted=...)`` and
``AtmosphereProfile.species_pressure_bar``). Writes
``docs/absorber_weighting_comparison.json``.

    UV_CACHE_DIR=.uv-cache uv run python scripts/compare_absorber_weighting.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_layering as base  # noqa: E402  (imports tellurix first)

import jax.numpy as jnp  # noqa: E402

from tellurix import (  # noqa: E402
    AERLineDatabase, AtmosphereProfile, DataPaths, ExoJAXOpacityBackend, constant_velocity_grid,
    trim_wavenumber_grid,
)
from tellurix.era5 import build_era5_profile, fetch_column  # noqa: E402
from tellurix.model import _line_state  # noqa: E402
from tellurix.site_profile import DEFAULT_EDGES_KM, EPOCH_DRY_VMR  # noqa: E402

SPECIES = base.SPECIES


def profile_for(layers: dict, own_state: tuple = ()) -> AtmosphereProfile:
    """The layers as a profile, giving the species in ``own_state`` their own layer state."""

    edges = np.concatenate([layers["pressure_top_bar"][:1], layers["pressure_bottom_bar"]])
    return AtmosphereProfile(edges, layers["temperature_k"], layers["altitude_km"],
                             {name: layers[name] for name in SPECIES},
                             layers["mean_molecular_weight_g_mol"], layers["gravity_m_s2"],
                             mean_pressure_bar=layers["pressure_bar"],
                             species_pressure_bar={s: layers[f"pressure_bar_{s}"] for s in own_state},
                             species_temperature_k={s: layers[f"temperature_k_{s}"] for s in own_state})


def optical_depths(backend, profile: AtmosphereProfile) -> dict:
    """Each species' zenith line optical depth, through the model's own line-state helper."""

    temperature, pressure, own = _line_state(profile, backend.species)
    partial = {s: own[s] * jnp.asarray(profile.vmr[s]) for s in backend.species}
    xs = backend.cross_sections(temperature, pressure, partial)
    return {s: np.asarray(jnp.sum(
        xs[s] * jnp.asarray(profile.air_column_cm2 * profile.vmr[s])[:, None], axis=0))
        for s in backend.species}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path,
                        default=Path("docs/absorber_weighting_comparison.json"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    paths = DataPaths.bootstrapped(root)
    dry_vmr = EPOCH_DRY_VMR["2020"]
    reference_edges = tuple(np.linspace(0.0, DEFAULT_EDGES_KM[-1], base.REFERENCE_LAYERS + 1))
    results = {}
    for name, case in base.CASES.items():
        when = datetime.fromisoformat(case["era5_time"]).replace(tzinfo=timezone.utc)
        column = fetch_column(case["latitude"], case["longitude"], when)

        def build(edges, absorber_weighted=()):
            return build_era5_profile(column, case["station_pressure_hpa"], case["site_altitude_km"],
                                      dry_vmr, edges, layering="weighted",
                                      absorber_weighted=absorber_weighted)

        layers = build(DEFAULT_EDGES_KM, SPECIES)
        reference_profile = profile_for(build(reference_edges))
        result = {"layers": {
            "altitude_km": layers["altitude_km"].tolist(),
            "air_pressure_bar": layers["pressure_bar"].tolist(),
            "air_temperature_k": layers["temperature_k"].tolist(),
            **{f"{s}_pressure_bar": layers[f"pressure_bar_{s}"].tolist() for s in SPECIES},
            **{f"{s}_temperature_k": layers[f"temperature_k_{s}"].tolist() for s in SPECIES},
        }}
        dp = layers["pressure_bar_H2O"] / layers["pressure_bar"] - 1.0
        dt = layers["temperature_k_H2O"] - layers["temperature_k"]
        print(name, "H2O vs air: pressure", np.round(100 * dp, 2), "% temperature",
              np.round(dt, 2), "K", flush=True)
        for v1, v2 in base.WINDOWS_CM1:
            wide = constant_velocity_grid(1.0e7 / v2, 1.0e7 / v1,
                                          resolving_power=base.RESOLVING_POWER,
                                          samples_per_resolution=base.SAMPLES_PER_RESOLUTION,
                                          margin_cm1=25.0)
            grid = trim_wavenumber_grid(wide, v1, v2, 5.0)
            databases = {}
            for species in SPECIES:
                try:
                    databases[species] = AERLineDatabase(
                        paths.line_file(species, base.MOLECULE_IDS[species]), species, (v1, v2),
                        margin_cm1=25.0)
                except ValueError as exc:
                    if "lines found" not in str(exc):
                        raise
            backend = ExoJAXOpacityBackend.prepare(
                databases, grid, methods="direct_sparse", temperature_range_k=(150.0, 320.0),
                maximum_pressure_bar=1.0, vectorize_layers=True, pressure_shift=True,
                layer_chunk_size=25)
            # The package's own option (AtmosphereProfile.species_*), so this
            # also checks it through the real line kernel.
            variants = {
                "weighted": optical_depths(backend, profile_for(layers)),
                "h2o_absorber": optical_depths(backend, profile_for(layers, ("H2O",))),
                "absorber": optical_depths(backend, profile_for(layers, SPECIES)),
            }
            reference = base.convolve(np.exp(-base.AIRMASS * sum(
                optical_depths(backend, reference_profile).values())))
            inner = (grid >= v1) & (grid <= v2)
            keep = inner & (reference > 0.05)
            x = (grid - 0.5 * (v1 + v2)) / (0.5 * (v2 - v1))
            window = {"min_reference_transmission": float(reference[inner].min())}
            for k, tau in variants.items():
                window[k] = base.fit_to_reference(tau, reference, keep, x)
            print(f"  {v1:.0f}-{v2:.0f}",
                  {k: (round(v["unfitted_p99"], 5), round(v["fitted_p99"], 5))
                   for k, v in window.items() if isinstance(v, dict)}, flush=True)
            result[f"{v1:.0f}-{v2:.0f}"] = window
        results[name] = result

    report = {
        "description": __doc__.split("\n\n")[1].replace("\n", " "),
        "generated_by": "scripts/compare_absorber_weighting.py",
        "measured": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "reference": f"{base.REFERENCE_LAYERS} air-weighted layers from the same ERA5 levels",
        "edges_km_above_site": list(DEFAULT_EDGES_KM),
        "resolving_power": base.RESOLVING_POWER, "airmass": base.AIRMASS,
        "metric": "absolute transmission error where the reference exceeds 0.05; "
                  "unfitted and after fitting column scales and a linear continuum",
        "variants": {
            "weighted": "air-weighted pressure and temperature for every gas (the default)",
            "h2o_absorber": "H2O at its own water-weighted pressure and temperature",
            "absorber": "every gas at its own absorber-weighted pressure and temperature"},
        "cases": base.CASES,
        "results": results,
    }
    output = root / args.output
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
