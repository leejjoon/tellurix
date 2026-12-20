"""Differentiable terrestrial telluric transmission."""

import os as _os

# XLA's CPU backend in JAX 0.11 routes fusions through YNNPACK, which does not
# fuse the line kernel's wing sum into its reduction: the gradient's temporary
# memory doubles (3.3 to 7.0 GB on a 5 cm-1 window) and an evaluation is
# 1.3-2x slower. Without it 0.11 matches 0.6.2 to 1.6e-12 in flux, at 0.6.2's
# speed and memory (docs/performance.md, "JAX 0.11"). XLA reads the flag when
# the backend starts, so this must run before the first computation. An
# unknown flag aborts the process: recheck it whenever JAX is upgraded.
if "xla_cpu_experimental_ynn_fusion_type" not in _os.environ.get("XLA_FLAGS", ""):
    _os.environ["XLA_FLAGS"] = (
        _os.environ.get("XLA_FLAGS", "") + " --xla_cpu_experimental_ynn_fusion_type="
    ).strip()

from jax import config as _jax_config

_jax_config.update("jax_enable_x64", True)

from .fit import FitResult, OrderObjective, fit_order, fit_orders, log_continuum_start
from .record import (
    Record,
    file_sha256,
    ils_fingerprint,
    merge_records,
    parameters_from_row,
    read_record,
    write_record,
)
from .corrections import LBLRTMOpticalDepthCorrection, build_lblrtm_correction
from .aer import (
    AER_MOLECULE_IDS,
    AERLineDatabase,
    line_optical_depth_bound,
    select_significant_lines,
)
from .o2_cia import ContinuumSum, O2CollisionInducedContinuum
from .exojax_backend import ExoJAXOpacityBackend
from .download import (
    DataPaths, default_data_directory, download_aer_lines, download_hitran_h2o, download_mt_ckd,
)
from .hitran import PressureShiftTable
from .line_strength import (
    LineStrengthTable, line_strength_provenance, packaged_line_strength_tables,
    recorded_line_strength_table, resolve_line_strength_table,
)
from .io import load_atmosphere_csv, load_mipas_profile
from .lblrtm import (
    LBLRTMRunConfig, lblrtm_line_shape_optical_depth, run_lblrtm, run_lnfl, write_tape5,
)
from .mt_ckd import MTCKDWaterContinuum
from .quality import species_at_upper_bound, write_upper_bound_flags
from .scan import (
    ScanIdentity,
    cached_scan,
    load_scan,
    read_scan,
    save_scan,
    scan_window,
    species_above,
)
from .reference import (
    LBLRTMSpectrum,
    ValidationMetrics,
    compare_transmission,
    degrade_to_resolving_power,
    read_tape12_single_precision,
)
from .model import (
    ArrayOpacityBackend,
    chebyshev_continuum,
    LinearizedOpacityBackend,
    NegativeOpacityError,
    BoxcarFTSInstrumentProfile,
    ReferenceWaterContinuum,
    TelluricModel,
    constant_velocity_grid,
    lower_layer_mask,
    trim_wavenumber_grid,
)
from .coadd import CoaddNode, CoaddedTelluricModel, fourier_shift
from .site_profile import (
    LAYERINGS, afgl_dry_vmr, build_site_profile, epoch_dry_vmr, load_afgl, weighted_layers,
    write_profile_csv,
)
from .stellar import (
    StellarSpectrum,
    broaden_stellar_source,
    prepare_stellar_source,
    resample_stellar_continuum,
    resample_stellar_source,
)
from .types import AtmosphereProfile, SpectralOrder, TelluricParameters

__all__ = [
    "AERLineDatabase",
    "AER_MOLECULE_IDS",
    "ArrayOpacityBackend",
    "AtmosphereProfile",
    "BoxcarFTSInstrumentProfile",
    "CoaddNode",
    "CoaddedTelluricModel",
    "ExoJAXOpacityBackend",
    "FitResult",
    "LBLRTMOpticalDepthCorrection",
    "LBLRTMRunConfig",
    "LBLRTMSpectrum",
    "LineStrengthTable",
    "LinearizedOpacityBackend",
    "NegativeOpacityError",
    "MTCKDWaterContinuum",
    "OrderObjective",
    "PressureShiftTable",
    "Record",
    "ReferenceWaterContinuum",
    "SpectralOrder",
    "StellarSpectrum",
    "TelluricModel",
    "lower_layer_mask",
    "TelluricParameters",
    "ValidationMetrics",
    "broaden_stellar_source",
    "fourier_shift",
    "build_lblrtm_correction",
    "chebyshev_continuum",
    "compare_transmission",
    "constant_velocity_grid",
    "default_data_directory",
    "degrade_to_resolving_power",
    "download_aer_lines",
    "download_hitran_h2o",
    "download_mt_ckd",
    "file_sha256",
    "fit_order",
    "fit_orders",
    "log_continuum_start",
    "ils_fingerprint",
    "ScanIdentity",
    "cached_scan",
    "scan_window",
    "species_above",
    "load_scan",
    "read_scan",
    "save_scan",
    "line_strength_provenance",
    "packaged_line_strength_tables",
    "recorded_line_strength_table",
    "resolve_line_strength_table",
    "load_atmosphere_csv",
    "load_mipas_profile",
    "merge_records",
    "parameters_from_row",
    "prepare_stellar_source",
    "ContinuumSum",
    "DataPaths",
    "afgl_dry_vmr",
    "epoch_dry_vmr",
    "build_site_profile",
    "weighted_layers",
    "LAYERINGS",
    "load_afgl",
    "species_at_upper_bound",
    "write_profile_csv",
    "write_upper_bound_flags",
    "O2CollisionInducedContinuum",
    "read_record",
    "read_tape12_single_precision",
    "resample_stellar_continuum",
    "resample_stellar_source",
    "run_lblrtm",
    "run_lnfl",
    "lblrtm_line_shape_optical_depth",
    "trim_wavenumber_grid",
    "write_record",
    "write_tape5",
]
