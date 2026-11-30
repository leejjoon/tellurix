#!/usr/bin/env python
"""ExoJAX MODIT against Direct and tellurix's sparse-core Direct on telluric H2O.

Workload as ``paper/figures/fig_method_sparse_core.py``: AER 3.9 H2O, the
12-layer Kitt Peak 1994 profile, the constant-velocity grid of
``benchmarks/benchmark.py`` (which is log-uniform, as MODIT needs), and windows
of 100 cm-1 (the paper's) and wider ones. For each window and calculator:
compile plus first call, steady-state median of all 12 layers' cross sections,
and accuracy against Direct (relative difference of tau = sigma * N for the
whole column, at pixels where tau > 1e-3, so far-wing round-off does not count).

MODIT in ExoJAX 2.5 has two calls:
* ``xsvector(T, P, Pself)`` keeps self broadening but builds its width grid
  with NumPy from the line widths, so it needs concrete inputs: it cannot sit
  inside a jitted, differentiated forward model. Timed per layer, eagerly.
* ``xsmatrix(T, P)`` is jittable but sets Pself = 0 (air broadening only).
Both are timed; "modit_matrix" is the speed a jitted model could reach,
at the cost of H2O self broadening.

    CUDA_VISIBLE_DEVICES=0 UV_CACHE_DIR=.uv-cache uv run python benchmarks/modit_vs_direct.py \\
        --output docs/modit_vs_direct.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINE_ROOT = ROOT / "data/lblrtm/AER_Line_File/aer_v_3.9/line_files_By_Molecule"
PROFILE = ROOT / "data/profiles/kitt_peak_1994.csv"
MAX_DIRECT_PAIRS = 3.0e7


def timed(function, iterations):
    import jax

    started = time.perf_counter()
    jax.block_until_ready(function())
    first = time.perf_counter() - started
    for _ in range(2):
        jax.block_until_ready(function())
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        jax.block_until_ready(function())
        samples.append(time.perf_counter() - started)
    return {"compile_and_first_s": first, "median_ms": 1e3 * statistics.median(samples)}


def run(window, iterations, dit_resolutions, resolving_power):
    import jax
    import jax.numpy as jnp

    import tellurix  # noqa: F401  (float64 before ExoJAX)
    from exojax.opacity import OpaModit
    from tellurix import (AERLineDatabase, ExoJAXOpacityBackend, constant_velocity_grid,
                          load_atmosphere_csv)

    profile = load_atmosphere_csv(PROFILE)
    temperature = jnp.asarray(profile.temperature_k)
    pressure = jnp.asarray(profile.pressure_layer_bar)
    pself = pressure * jnp.asarray(profile.vmr["H2O"])
    # Relative H2O column per layer (vmr * dp); only ratios of tau are compared.
    column = np.asarray(profile.vmr["H2O"]) * np.diff(np.asarray(profile.pressure_edges_bar))
    t_range = (float(np.min(profile.temperature_k)), float(np.max(profile.temperature_k)))
    grid = constant_velocity_grid(1.0e7 / window[1], 1.0e7 / window[0],
                                  resolving_power=resolving_power)
    db = AERLineDatabase(LINE_ROOT / "01_H2O/01_H2O", "H2O", window)
    db.gpu_transfer = True  # MODIT asks for these two; Direct does not.
    db.dev_nu_lines = jnp.asarray(db.nu_lines)
    out = {"window_cm1": list(window), "resolving_power": resolving_power,
           "samples_per_resolution": 4.0, "lines": int(np.asarray(db.nu_lines).size),
           "samples": int(grid.size), "layers": int(temperature.size), "calculators": {}}

    sigma = {}
    pairs = out["lines"] * out["samples"]
    for label, method, mixed in (("direct", "direct", False), ("sparse", "direct_sparse", False),
                                 ("sparse_mixed", "direct_sparse", True)):
        if label == "direct" and pairs > MAX_DIRECT_PAIRS:
            out["calculators"][label] = {"skipped": f"{pairs} pairs; the dense 12-layer vmap "
                                                    "does not fit in device memory"}
            continue
        backend = ExoJAXOpacityBackend.prepare(
            {"H2O": db}, grid, methods=method, temperature_range_k=t_range,
            maximum_pressure_bar=float(np.max(profile.pressure_layer_bar)),
            vectorize_layers=True, mixed_precision=mixed)
        evaluate = jax.jit(lambda b=backend: b.cross_sections(temperature, pressure,
                                                              {"H2O": pself})["H2O"])
        out["calculators"][label] = timed(evaluate, iterations)
        sigma[label] = np.asarray(evaluate())

    t_np, p_np, s_np = (np.asarray(a) for a in (temperature, pressure, pself))
    for resolution in dit_resolutions:
        modit = OpaModit(db, nu_grid=grid, Tarr_list=t_np, Parr=p_np,
                         dit_grid_resolution=resolution, alias="close")
        label = f"modit_vector_r{resolution}"
        layers = lambda m=modit: jnp.stack([m.xsvector(float(t), float(p), float(s))
                                            for t, p, s in zip(t_np, p_np, s_np)])
        out["calculators"][label] = timed(layers, max(3, iterations // 4))
        sigma[label] = np.asarray(layers())
        label = f"modit_matrix_r{resolution}"
        matrix = jax.jit(lambda m=modit: m.xsmatrix(temperature, pressure))
        out["calculators"][label] = timed(matrix, iterations)
        sigma[label] = np.asarray(matrix())
    # References: the float64 sparse core, which equals Direct to 4e-16 and fits
    # in memory where Direct does not; and the same without self broadening for
    # the Pself = 0 matrix call.
    exact = ExoJAXOpacityBackend.prepare(
        {"H2O": db}, grid, methods="direct_sparse", temperature_range_k=t_range,
        maximum_pressure_bar=float(np.max(profile.pressure_layer_bar)), vectorize_layers=True)
    sigma["reference"] = sigma["sparse"]
    sigma["reference_pself0"] = np.asarray(jax.jit(lambda: exact.cross_sections(
        temperature, pressure, {"H2O": jnp.zeros_like(pself)})["H2O"])())

    weights = column
    for label, value in sigma.items():
        if label in ("sparse", "reference", "reference_pself0"):
            continue
        reference = (sigma["reference_pself0"] if label.startswith("modit_matrix")
                     else sigma["reference"])
        tau, tau_ref = weights @ value, weights @ reference
        scale = tau_ref / np.max(tau_ref)
        mask = scale > 1e-3
        rel = np.abs(tau[mask] - tau_ref[mask]) / tau_ref[mask]
        out["calculators"][label]["reference"] = ("sparse float64, Pself = 0"
                                                 if label.startswith("modit_matrix")
                                                 else "sparse float64 (= Direct to 4e-16)")
        out["calculators"][label]["tau_rel_median"] = float(np.median(rel))
        out["calculators"][label]["tau_rel_p99"] = float(np.percentile(rel, 99))
        out["calculators"][label]["tau_rel_max"] = float(np.max(rel))
    out["tau_weights"] = "H2O vmr * layer pressure thickness (relative column)"
    out["device"] = str(jax.devices()[0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", action="append", default=None, metavar="LO,HI")
    parser.add_argument("--dit-resolution", type=float, action="append", default=None)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--resolving-power", type=float, action="append", default=None,
                        help="grid R before 4 samples per resolution; 45000 is benchmark.py's, "
                             "100000 fit_arcturus_batch.py's")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    windows = [tuple(map(float, w.split(","))) for w in (args.window or
               ["5000,5100", "4800,5200"])]
    report = {"generated_by": "benchmarks/modit_vs_direct.py",
              "about": __doc__.split("\n\n")[1].replace("\n", " "), "runs": []}
    for power in args.resolving_power or [45_000.0, 100_000.0]:
        for window in windows:
            result = run(window, args.iterations, args.dit_resolution or [0.2, 0.1], power)
            report["runs"].append(result)
            print(json.dumps(result, indent=1), flush=True)
            args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
