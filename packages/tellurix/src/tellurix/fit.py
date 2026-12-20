"""Bounded MAP fitting with JAX derivatives."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares, minimize

from .compiled import hoist_constants
from .levenberg_marquardt import STATUS_MESSAGES, bounded_levenberg_marquardt
from .model import ArrayOpacityBackend, LinearizedOpacityBackend, TelluricModel
from .types import SpectralOrder, TelluricParameters


@jax.jit
def _pack_value_and_gradient(value, gradient):
    return jnp.concatenate([jnp.reshape(value, (1,)), gradient])


_MAX_PROJECTED_SCALED_GRADIENT = 1.0
SOLVERS = ("lbfgsb", "trf", "lm")


class _GivenCrossSections:
    """An opacity backend whose cross sections are handed in, possibly traced.

    Lets one compiled function serve cross sections that change between calls
    (a model refrozen at each frame's fitted columns) by taking them as
    operands; a backend validated in ``__post_init__`` would need concrete
    arrays.
    """

    def __init__(self, values):
        self.values = values

    @property
    def species(self):
        return tuple(self.values)

    def cross_sections(self, temperature_k, pressure_bar, partial_pressure_bar):
        del temperature_k, pressure_bar, partial_pressure_bar
        return self.values


@dataclass(frozen=True)
class FitResult:
    """A fit and what can honestly be said about its uncertainty.

    ``covariance`` is the inverse Hessian of the objective at the solution,
    restricted to the parameters that were free and not resting on a bound, and
    padded with zeros elsewhere so its indices match ``codec.names``; under
    ``solver="trf"`` it inverts the expected Hessian instead
    (:meth:`OrderObjective.fisher_information`), which on IGRINS K orders gives
    column errors within 2% of the Hessian's (the jitter's is the exception). Either way it is a
    *formal* covariance: it assumes the residuals are independent and Gaussian
    with the stated uncertainties. On this atlas they are neither -- the
    residual is dominated by stellar line-list error, which is correlated
    between pixels -- so the formal errors come out far too small. Measured on
    ``ab5000_``: formal sigma on the water column 0.76%, 2.7% after scaling by
    the square root of reduced chi-squared, against 6.5-9% actually measured
    from sub-window to sub-window. Scaling by chi-squared undercorrects because
    it assumes the excess is white.

    ``correlation`` carries the part that survives all of that. It describes the
    shape of the likelihood rather than its scale, so a wrong noise model leaves
    it intact, and it is where the degeneracies show: a column scale strongly
    correlated with the continuum means the data cannot separate them.

    ``condition_number`` is that of the inverted submatrix, and ``at_bound``
    names the free parameters excluded for resting on a bound -- where the
    quadratic approximation does not hold and the matrix would be singular.
    """

    parameters: TelluricParameters
    covariance: np.ndarray | None
    transmission: np.ndarray
    model_flux: np.ndarray
    residuals: np.ndarray
    success: bool
    message: str
    objective: float
    iterations: int
    correlation: np.ndarray | None = None
    condition_number: float | None = None
    at_bound: tuple[str, ...] = ()


class _ParameterCodec:
    """Ordered mapping between named parameters and the optimizer's vector.

    ``stellar_velocity_kms`` is present only when the order carries a
    model-grid source. Without one it cannot affect the prediction, so freeing
    it would contribute an identically zero gradient column and a singular
    Hessian rather than an unconstrained parameter. ``stellar_broadening_kms``
    needs the same source and is present only when asked for, so every vector
    built before it existed keeps its layout.
    """

    def __init__(
        self,
        species: Sequence[str],
        continuum_size: int,
        include_stellar_velocity: bool = False,
        include_stellar_broadening: bool = False,
    ) -> None:
        if include_stellar_broadening and not include_stellar_velocity:
            raise ValueError("stellar broadening needs a model-grid source")
        self.species = tuple(species)
        self.continuum_size = continuum_size
        self.include_stellar_velocity = include_stellar_velocity
        self.include_stellar_broadening = include_stellar_broadening
        names = [*self.species, "velocity_kms"]
        if include_stellar_velocity:
            names.append("stellar_velocity_kms")
        if include_stellar_broadening:
            names.append("stellar_broadening_kms")
        names.extend(("wavelength_stretch", "lsf_sigma_kms"))
        names.extend(f"continuum_{index}" for index in range(continuum_size))
        names.append("log_jitter")
        self.names = tuple(names)
        self._offset = {name: index for index, name in enumerate(self.names)}

    @property
    def continuum_start(self) -> int:
        return self._offset["continuum_0"] if self.continuum_size else 0

    def pack(self, params: TelluricParameters) -> np.ndarray:
        values = {
            **{name: params.log_column_scales[name] for name in self.species},
            "velocity_kms": params.velocity_kms,
            "stellar_velocity_kms": params.stellar_velocity_kms,
            "stellar_broadening_kms": params.stellar_broadening_kms,
            "wavelength_stretch": params.wavelength_stretch,
            "lsf_sigma_kms": params.lsf_sigma_kms,
            "log_jitter": params.log_jitter,
            **{
                f"continuum_{index}": value
                for index, value in enumerate(np.asarray(params.continuum_coeffs))
            },
        }
        return np.asarray([values[name] for name in self.names], dtype=float)

    def unpack(self, vector: jnp.ndarray) -> TelluricParameters:
        start = self.continuum_start
        return TelluricParameters(
            log_column_scales={name: vector[self._offset[name]] for name in self.species},
            velocity_kms=vector[self._offset["velocity_kms"]],
            wavelength_stretch=vector[self._offset["wavelength_stretch"]],
            lsf_sigma_kms=vector[self._offset["lsf_sigma_kms"]],
            continuum_coeffs=vector[start : start + self.continuum_size],
            log_jitter=vector[self._offset["log_jitter"]],
            stellar_velocity_kms=(
                vector[self._offset["stellar_velocity_kms"]]
                if self.include_stellar_velocity
                else 0.0
            ),
            stellar_broadening_kms=(
                vector[self._offset["stellar_broadening_kms"]]
                if self.include_stellar_broadening
                else 0.0
            ),
        )


def _parameter_scale(name: str, lower: float, upper: float) -> float:
    """Return a useful physical step represented by one optimizer unit."""
    natural = 1.0e-5 if name == "wavelength_stretch" else 0.01 if name.startswith("continuum_") else 1.0
    if np.isfinite(lower) and np.isfinite(upper):
        natural = min(natural, 0.5 * (upper - lower))
    return natural


def _projected_gradient(vector, gradient, lower, upper):
    """Gradient after removing directions forbidden by active bounds."""
    projected = np.asarray(gradient, dtype=float).copy()
    tolerance = 1.0e-10
    projected[(vector <= lower + tolerance) & (projected > 0.0)] = 0.0
    projected[(vector >= upper - tolerance) & (projected < 0.0)] = 0.0
    return projected

_AT_BOUND_TOLERANCE = 1.0e-6
# Past this the submatrix is singular to working precision and inverting it
# produces numbers rather than an error, which is worse than refusing.
_MAXIMUM_CONDITION_NUMBER = 1.0e12


def _uncertainty(objective, vector, free_indices, bound_array, names, curvature=None):
    """Formal covariance, correlation and conditioning at the solution.

    L-BFGS-B's ``hess_inv`` used to be reported here. It is a byproduct of the
    line search rather than a curvature estimate, and on this atlas it
    overstated the column errors by two orders of magnitude. This inverts the
    actual Hessian instead, over the parameters that were free and are not
    resting on a bound -- at a bound the quadratic approximation does not hold
    and the direction is not free, so including it makes the matrix singular.
    ``curvature`` is a full-vector matrix to invert in its place, such as
    :meth:`OrderObjective.fisher_information`.
    """

    at_bound = tuple(
        names[index] for index in free_indices
        if min(abs(vector[index] - bound_array[index, 0]),
               abs(vector[index] - bound_array[index, 1])) < _AT_BOUND_TOLERANCE
    )
    usable = np.asarray(
        [index for index in free_indices if names[index] not in at_bound], dtype=int
    )
    if usable.size == 0:
        return None, None, None, at_bound

    if curvature is None:
        curvature = objective.hessian(vector)
    hessian = np.asarray(curvature)[np.ix_(usable, usable)]
    if not np.all(np.isfinite(hessian)):
        return None, None, None, at_bound
    condition = float(np.linalg.cond(hessian))
    eigenvalues = np.linalg.eigvalsh(hessian)
    # A minimum has positive curvature in every direction; anything else means
    # the solver stopped somewhere an error bar has no meaning.
    if condition > _MAXIMUM_CONDITION_NUMBER or eigenvalues.min() <= 0.0:
        return None, None, condition, at_bound

    inverse = np.linalg.inv(hessian)
    covariance = np.zeros((len(names), len(names)))
    covariance[np.ix_(usable, usable)] = inverse
    sigma = np.sqrt(np.diag(inverse))
    correlation = np.zeros((len(names), len(names)))
    correlation[np.ix_(usable, usable)] = inverse / np.outer(sigma, sigma)
    return covariance, correlation, condition, at_bound


class OrderObjective:
    """Compiled value and gradient for one model and one order, reusable.

    XLA compilation of a telluric forward model costs seconds while one
    evaluation costs milliseconds, so what a staged fit spends is dominated by
    how many times it compiles. ``fit_order`` builds a fresh ``jax.jit``
    closure per call, and a new Python function object is a new cache entry, so
    four stages over one page compile the same graph four times.

    This compiles over the *full* parameter vector, leaving the bounds, the
    free set, and the optimizer's rescaling outside. Those are exactly what
    changes between stages, so one instance passed to every stage of a page
    replaces N compilations with one.

    ``jitter`` is the form of the extra noise the likelihood fits: ``"constant"``
    adds exp(2 log_jitter) to every pixel's variance, ``"proportional"`` adds
    (exp(log_jitter) * model)**2 -- a fractional error, the form a stellar or
    instrumental mismatch that multiplies the spectrum takes, and one that
    reads the same whether a blaze was divided out of the data or not.
    """

    JITTER_FORMS = ("constant", "proportional")

    def __init__(
        self,
        model: TelluricModel,
        order: SpectralOrder,
        continuum_size: int,
        stellar_broadening: bool = False,
        jitter: str = "constant",
    ) -> None:
        if jitter not in self.JITTER_FORMS:
            raise ValueError(f"jitter must be one of {self.JITTER_FORMS}, not {jitter!r}")
        self.jitter = jitter
        proportional = jitter == "proportional"

        def extra_variance(prediction, log_jitter):
            scale = jnp.exp(2.0 * jnp.asarray(log_jitter))
            return scale * prediction**2 if proportional else scale

        self.model = model
        self.order = order
        self.codec = _ParameterCodec(
            getattr(model, "column_parameters", model.species),
            int(continuum_size),
            include_stellar_velocity=order.source_flux_model_grid is not None,
            include_stellar_broadening=stellar_broadening,
        )
        self._bind(order)

        # The per-observation data are *operands*, not captured constants.
        # Closing over them would bake their values into the jaxpr, so a second
        # observation on the same grid -- the ordinary case for an echelle
        # order across a night -- would recompile an identical graph. Measured
        # on an IGRINS order: 4.9 s to compile the gradient and 8.2 s the
        # Hessian, against 2.6 ms and 3.1 ms to run them.
        def objective(
            vector: jnp.ndarray,
            flux: jnp.ndarray,
            mask: jnp.ndarray,
            uncertainty: jnp.ndarray,
            zenith_angle_deg: jnp.ndarray,
        ) -> jnp.ndarray:
            parameters = self.codec.unpack(vector)
            prediction = model.predict(order, parameters, zenith_angle_deg=zenith_angle_deg)
            variance = uncertainty**2 + extra_variance(prediction, parameters.log_jitter)
            # Dividing inside the logarithm removes a parameter-independent
            # constant. L-BFGS-B uses relative objective reduction to stop, and
            # the large negative normalization term otherwise causes premature
            # convergence for high-S/N orders.
            terms = (jnp.where(mask, flux, 0.0) - prediction) ** 2 / variance + jnp.log(
                variance / uncertainty**2
            )
            return 0.5 * jnp.sum(jnp.where(mask, terms, 0.0))

        # A precomputed model's own arrays -- the atmosphere and the opacity --
        # are hoisted to operands too (tellurix.compiled), so another profile on
        # the same window compiles the same program and the persistent cache,
        # where enabled, serves it. A live line-by-line kernel is left alone: with
        # the profile an operand its out-of-range branch is compiled too, and the
        # dense fallback costs 8x the memory.
        if isinstance(model.opacity, (LinearizedOpacityBackend, ArrayOpacityBackend)):
            run, self._constants = hoist_constants(
                objective, jnp.zeros(len(self.codec.names)), *self._data)
        else:
            run, self._constants = (lambda constants, *args: objective(*args)), []
        self._value_and_grad = jax.jit(jax.value_and_grad(run, argnums=1))
        # Over the full parameter vector, so one compilation serves every stage
        # and every choice of free set; the caller slices out what it needs.
        self._hessian = jax.jit(jax.hessian(run, argnums=1))
        self._products = None
        self._given_products = None

        # The same objective as a residual vector, for the least-squares solver:
        # half its sum of squares is ``objective`` exactly. The jitter's
        # normalization log(variance / sigma**2) is non-negative, so it enters as
        # one more residual per pixel, its square root.
        def residuals(
            vector: jnp.ndarray,
            flux: jnp.ndarray,
            mask: jnp.ndarray,
            uncertainty: jnp.ndarray,
            zenith_angle_deg: jnp.ndarray,
        ) -> jnp.ndarray:
            parameters = self.codec.unpack(vector)
            prediction = model.predict(order, parameters, zenith_angle_deg=zenith_angle_deg)
            jitter = extra_variance(prediction, parameters.log_jitter)
            whitened = (jnp.where(mask, flux, 0.0) - prediction) / jnp.sqrt(uncertainty**2 + jitter)
            normalization = jnp.sqrt(jnp.log1p(jitter / uncertainty**2))
            return jnp.concatenate([jnp.where(mask, whitened, 0.0),
                                    jnp.where(mask, normalization, 0.0)])

        self._residual_source = residuals
        self._residual_functions = None
        self._device_solver_function = None

    def _bind(self, order: SpectralOrder) -> None:
        self.order = order
        self._data = (
            jnp.asarray(order.flux),
            jnp.asarray(order.mask),
            jnp.asarray(order.uncertainty),
            jnp.asarray(float(order.zenith_angle_deg)),
        )

    def rebind(self, order: SpectralOrder) -> "OrderObjective":
        """Point this compiled objective at another observation of one order.

        The saving is the whole compilation, which is most of what fitting an
        IGRINS order costs. It is only sound when the new order samples exactly
        the same wavelengths and carries the same source, so that is checked
        rather than assumed -- everything else about the graph is shape-only.
        The zenith angle is free to differ, which is the point.
        """

        current = self.order
        if not np.array_equal(
            np.asarray(order.wavelength_vacuum_nm), np.asarray(current.wavelength_vacuum_nm)
        ):
            raise ValueError("rebinding needs the identical wavelength grid")
        if (order.source_flux_model_grid is None) != (current.source_flux_model_grid is None):
            raise ValueError("rebinding cannot change how the source is supplied")
        for name in ("source_flux_model_grid", "source_flux"):
            new, old = getattr(order, name), getattr(current, name)
            if new is not None and not np.array_equal(np.asarray(new), np.asarray(old)):
                raise ValueError(f"rebinding needs the identical {name}")
        self._bind(order)
        return self

    def __call__(self, vector: np.ndarray) -> tuple[float, np.ndarray]:
        # A NumPy argument goes to the device inside the compiled call; jnp.asarray
        # first is a separate transfer and dispatch, 0.04-0.09 ms of a ~0.6 ms
        # call on an IGRINS order (JAX 0.11), with bit-identical results.
        value, gradient = self._value_and_grad(
            self._constants, np.asarray(vector, dtype=float), *self._data)
        # One device-to-host copy instead of two. Each copy costs ~1.3 ms on
        # JAX 0.11 (0.3 ms on 0.6), and L-BFGS-B calls this every iteration.
        packed = np.asarray(_pack_value_and_gradient(value, gradient), dtype=float)
        return float(packed[0]), packed[1:]

    def products(
        self, vector: np.ndarray, cross_sections: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Model flux on the pixels and transmission on the model grid, compiled once.

        Run eagerly, ``predict`` dispatches ~100 operations that JAX compiles one
        by one; on JAX 0.11 that is ~8 s for a stage that otherwise takes under
        one. ``predict`` reads only the wavelengths and the source, which
        :meth:`rebind` requires to be unchanged, so the order may be captured.

        ``cross_sections`` -- {species: (layer, wavenumber)} -- replaces the
        model's opacity for this call, everything else unchanged. Pass the
        cross sections evaluated exactly at ``vector``'s columns
        (``precompute_opacity(parameters, self_broadening="frozen")``) for the
        exact model there: the linearized one refrozen at those columns is the
        same, its first-order term being zero. They are operands, so one
        compilation serves every frame; ``predict`` on the refrozen model, run
        eagerly per frame, cost 0.2 s of an IGRINS order-frame.
        """
        if cross_sections is not None:
            if self._given_products is None:
                model, order, codec = self.model, self.order, self.codec

                def given(vector, zenith_angle_deg, values):
                    refrozen = copy.copy(model)
                    refrozen.opacity = _GivenCrossSections(values)
                    parameters = codec.unpack(vector)
                    return (refrozen.predict(order, parameters, zenith_angle_deg=zenith_angle_deg),
                            refrozen.transmission(parameters, zenith_angle_deg))

                self._given_products = jax.jit(given)
            flux, transmission = self._given_products(
                jnp.asarray(vector), self._data[3],
                {species: jnp.asarray(value) for species, value in cross_sections.items()})
            return np.asarray(flux), np.asarray(transmission)
        if self._products is None:
            model, order, codec = self.model, self.order, self.codec

            def products(vector, zenith_angle_deg):
                parameters = codec.unpack(vector)
                return (model.predict(order, parameters, zenith_angle_deg=zenith_angle_deg),
                        model.transmission(parameters, zenith_angle_deg))

            # Hoisted like the objective, and for a second reason: precomputed
            # cross sections differ in their last bits between GPU runs, so a
            # program that baked them in had a new persistent-cache key every
            # run -- never a hit, and 3 MB more cache per order each time.
            if isinstance(model.opacity, (LinearizedOpacityBackend, ArrayOpacityBackend)):
                run, constants = hoist_constants(
                    products, jnp.zeros(len(codec.names)), self._data[3])
            else:
                run, constants = (lambda constants, *args: products(*args)), []
            self._products = (constants, jax.jit(run))
        constants, run = self._products
        flux, transmission = run(constants, jnp.asarray(vector), self._data[3])
        return np.asarray(flux), np.asarray(transmission)

    def hessian(self, vector: np.ndarray) -> np.ndarray:
        """Second derivatives of the objective at one full parameter vector."""
        return np.asarray(self._hessian(self._constants, jnp.asarray(vector), *self._data), dtype=float)

    def _residual_compiled(self):
        # Built on first use: only the least-squares solver needs it, and the
        # Jacobian is one more compilation (1.2 s on an IGRINS order). It is
        # over the full vector, like the gradient, so one serves every stage.
        if self._residual_functions is None:
            if isinstance(self.model.opacity, (LinearizedOpacityBackend, ArrayOpacityBackend)):
                run, constants = hoist_constants(
                    self._residual_source, jnp.zeros(len(self.codec.names)), *self._data)
            else:
                source = self._residual_source
                run, constants = (lambda constants, *args: source(*args)), []
            self._residual_functions = (
                constants, jax.jit(run), jax.jit(jax.jacfwd(run, argnums=1)))
        return self._residual_functions

    def _device_solver(self):
        # The whole Levenberg-Marquardt loop compiled as one call, vmapped over
        # a batch of frames: their data, start, bounds and scaling are operands
        # with a leading batch axis, the model's hoisted arrays are shared. One
        # compilation per batch size serves every stage and every frame.
        constants, run, _ = self._residual_compiled()
        if self._device_solver_function is None:
            def solve(constants, x0, lower, upper, center, scales, *data):
                def with_value(scaled):
                    residual = run(constants, center + scales * scaled, *data)
                    return residual, residual

                def residual_and_jacobian(scaled):
                    jacobian, residual = jax.jacfwd(with_value, has_aux=True)(scaled)
                    return residual, jacobian

                return bounded_levenberg_marquardt(
                    residual_and_jacobian, x0, lower, upper,
                    ftol=1.0e-12, xtol=1.0e-12, gtol=1.0e-10, max_evaluations=1000)

            self._device_solver_function = jax.jit(
                jax.vmap(solve, in_axes=(None,) + (0,) * (5 + len(self._data))))
        return constants, self._device_solver_function

    def residuals(self, vector: np.ndarray) -> np.ndarray:
        """Residual vector whose half sum of squares is the objective."""
        constants, run, _ = self._residual_compiled()
        return np.asarray(run(constants, np.asarray(vector, dtype=float), *self._data), dtype=float)

    def jacobian(self, vector: np.ndarray) -> np.ndarray:
        """Jacobian of :meth:`residuals` over the full parameter vector (forward mode)."""
        constants, _, jacobian = self._residual_compiled()
        return np.asarray(jacobian(constants, np.asarray(vector, dtype=float), *self._data),
                          dtype=float)

    def fisher_information(self, vector: np.ndarray, residual: np.ndarray | None = None,
                           jacobian: np.ndarray | None = None) -> np.ndarray:
        """Expected Hessian of the objective (Gauss-Newton), from :meth:`jacobian`.

        Every parameter but the jitter moves only the model, and the jitter only
        the variance, so the expected information has no cross terms: the model
        block is J^T J over the whitened residuals and the jitter's own entry is
        1/2 sum (d variance / d log jitter / variance)^2 (plain J^T J of the full
        residual vector gets that entry wrong: the variance is not a residual).
        Against the Hessian over a night of IGRINS K standards (DCT 2018-12-20,
        237 order-frames): column errors within 2%, the other parameters' within
        11%, correlations typically within 0.02 (at most 0.1). The jitter's own
        error is the exception, typically 3-23% larger and on one row 150x,
        where the jitter is far below the noise and the Hessian follows the
        realized residuals rather than their expectation. It needs no second
        derivatives, so no Hessian compilation (1.25 s an IGRINS order).

        ``residual`` and ``jacobian``, when given, are taken as those at
        ``vector`` -- the device solver already holds both at its answer, so
        its covariance needs no separate Jacobian compilation.
        """
        vector = np.asarray(vector, dtype=float)
        pixels = int(np.asarray(self._data[0]).size)
        if jacobian is None:
            jacobian = self.jacobian(vector)
        if self.jitter == "proportional":
            if residual is None:
                residual = self.residuals(vector)
            return self._fisher_from_both_blocks(np.asarray(residual), np.asarray(jacobian), pixels)
        whitened = np.array(np.asarray(jacobian)[:pixels])
        jitter = self.codec.names.index("log_jitter")
        whitened[:, jitter] = 0.0
        information = whitened.T @ whitened
        _, mask, uncertainty, _ = (np.asarray(value) for value in self._data)
        jitter_variance = float(np.exp(2.0 * vector[jitter]))
        fraction = 2.0 * jitter_variance / (uncertainty**2 + jitter_variance)
        information[jitter, jitter] = 0.5 * float(np.sum(np.where(mask, fraction**2, 0.0)))
        return information

    @staticmethod
    def _fisher_from_both_blocks(residual: np.ndarray, jacobian: np.ndarray,
                                 pixels: int) -> np.ndarray:
        # A proportional jitter puts the model into the variance, so every
        # parameter moves both the mean and the variance and the information
        # has cross terms: sum dmu dmu^T / v + 1/2 sum g g^T, g = dv / v. Both
        # come out of the residual Jacobian's two blocks. With n = sqrt(log(v /
        # sigma**2)), dn = g / (2 n), so g = 2 n dn; with r = (f - mu) / sqrt(v),
        # dr = -dmu / sqrt(v) - r g / 2, so dmu / sqrt(v) = -(dr + r g / 2).
        r, n = residual[:pixels, None], residual[pixels:, None]
        g = 2.0 * n * jacobian[pixels:]
        mean = -(jacobian[:pixels] + 0.5 * r * g)
        return mean.T @ mean + 0.5 * g.T @ g


def log_continuum_start(
    objective: OrderObjective,
    parameters: TelluricParameters,
    bounds: Sequence[tuple[float, float]] | None = None,
    minimum_model_fraction: float = 0.2,
) -> TelluricParameters:
    """Continuum coefficients from a weighted linear fit, as a fit's starting point.

    The model is linear in the log continuum, so with every other parameter
    held at ``parameters`` the coefficients that best match the flux follow
    from one least-squares fit of log(flux / model at zero continuum). On a
    night of IGRINS K standards (DCT 2018-12-20, 237 order-frames) starting
    here instead of at a constant cut the continuum stage from 56k to 37k
    iterations; the stage's slow tail, not its start, is most of what remains.

    ``bounds`` -- one (lower, upper) per coefficient, the fit's own -- makes it
    a bounded least-squares fit. Give them whenever the fit has them: on IGRINS
    orders with gaps the unbounded solution needs coefficients of 10-13 against
    a bound of 5, and ``fit_order`` clipping that to the box lands 50-200x
    further from the optimum than the constant start. Pixels where the model is
    below ``minimum_model_fraction`` of its maximum are left out, because in a
    saturated core the ratio is noise; at 0.5 the gaps grow and the
    unbounded fit runs away (K94). Each pixel is weighted by flux over
    uncertainty, the inverse uncertainty of its logarithm. Returns
    ``parameters`` unchanged when too few pixels remain. The fit still frees
    the continuum: this only moves where it begins.
    """

    from scipy.optimize import lsq_linear

    size = len(np.asarray(parameters.continuum_coeffs))
    flat = parameters._replace(continuum_coeffs=np.zeros(size))
    base, _ = objective.products(objective.codec.pack(flat))
    order = objective.order
    flux = np.asarray(order.flux, dtype=float)
    sigma = np.asarray(order.uncertainty, dtype=float)
    mask = np.asarray(order.mask, dtype=bool)
    usable = mask & np.isfinite(base) & np.isfinite(flux) & np.isfinite(sigma)
    usable &= (flux > 0.0) & (sigma > 0.0) & (base > 0.0)
    if not usable.any():
        return parameters
    usable &= base >= minimum_model_fraction * float(np.max(base[usable]))
    if int(usable.sum()) < 4 * size:
        return parameters
    # predict()'s continuum axis: linspace(-1, 1) over the pixels as stored.
    x = np.linspace(-1.0, 1.0, flux.size)[usable]
    weight = flux[usable] / sigma[usable]
    design = np.polynomial.chebyshev.chebvander(x, size - 1) * weight[:, None]
    target = np.log(flux[usable] / base[usable]) * weight
    if bounds is None:
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    else:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (size, 2):
            raise ValueError("bounds needs one (lower, upper) pair per continuum coefficient")
        coefficients = lsq_linear(design, target, bounds=(box[:, 0], box[:, 1])).x
    return parameters._replace(continuum_coeffs=np.asarray(coefficients, dtype=float))


def fit_order(
    model: TelluricModel,
    order: SpectralOrder,
    initial: TelluricParameters,
    bounds: Mapping[str, tuple[float, float]],
    objective: OrderObjective | None = None,
    covariance: bool = True,
    solver: str = "lbfgsb",
) -> FitResult:
    """Fit one spectral order using a heteroscedastic Gaussian likelihood.

    Bound keys are molecule names plus ``velocity_kms``,
    ``wavelength_stretch``, ``lsf_sigma_kms``, ``continuum_0`` ... and
    ``log_jitter``, and additionally ``stellar_velocity_kms`` when the order
    carries ``source_flux_model_grid``. A ``stellar_broadening_kms`` bound
    frees the source-only broadening too, when no ``objective`` is given; a
    given objective decides that itself. Setting a bound's lower and upper
    values equal pins that parameter.

    Pass ``objective`` -- an :class:`OrderObjective` built once for this model
    and order -- to reuse one compilation across the stages of a staged fit.

    ``covariance=False`` skips :func:`_uncertainty`, and with it the only call
    that ever compiles the Hessian. That compilation costs 8.2 s on an IGRINS
    order against 3.1 ms to run, so a staged fit should ask for it on its final
    stage only -- the intermediate covariances are thrown away.

    ``solver="trf"`` minimizes the same objective as a bounded nonlinear least-
    squares problem (scipy's trust-region reflective method, Gauss-Newton
    curvature from a forward-mode Jacobian) instead of L-BFGS-B. With strongly
    correlated parameters it converges where L-BFGS-B stalls: on the IGRINS K92
    columns stage (ten frames of DCT 2018-12-20) in 32-46 evaluations and 0.06 s
    against L-BFGS-B's 1000-iteration cap, to objectives 5-22 lower, from which
    L-BFGS-B stops after one iteration. On a well-conditioned order (H109) both
    reach the same minimum, parameters agreeing to 1e-5. Its covariance comes
    from the Jacobian it already has (:meth:`OrderObjective.fisher_information`),
    so ``covariance=True`` compiles no Hessian.
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; use one of {', '.join(SOLVERS)}")

    if objective is None:
        objective = OrderObjective(model, order, len(np.asarray(initial.continuum_coeffs)),
                                   stellar_broadening="stellar_broadening_kms" in bounds)
    elif objective.model is not model or objective.order is not order:
        raise ValueError("the compiled objective was built for a different model or order")
    if solver == "lm":
        return fit_orders(model, [order], [initial], [bounds], objective,
                          covariance=covariance)[0]
    codec = objective.codec
    names = list(codec.names)
    center, bound_array, free_indices, all_scales = _prepare_bounds(codec, initial, bounds)
    scales = all_scales[free_indices]
    initial_scaled = np.zeros(len(free_indices))
    scaled_bounds = [
        ((bound_array[index, 0] - center[index]) / scale,
         (bound_array[index, 1] - center[index]) / scale)
        for index, scale in zip(free_indices, scales)
    ]

    def expand(scaled_vector: np.ndarray) -> np.ndarray:
        full = center.copy()
        full[free_indices] = center[free_indices] + scales * np.asarray(scaled_vector)
        return full

    def scipy_objective(vector: np.ndarray) -> tuple[float, np.ndarray]:
        # The rescaling is affine, so the chain rule is one multiplication and
        # the compiled function never has to know which parameters are free.
        value, gradient = objective(expand(vector))
        return value, gradient[free_indices] * scales

    if free_indices.size and solver == "trf":
        scaled_lower = np.asarray([value[0] for value in scaled_bounds])
        scaled_upper = np.asarray([value[1] for value in scaled_bounds])
        result = least_squares(
            lambda vector: objective.residuals(expand(vector)),
            initial_scaled,
            jac=lambda vector: objective.jacobian(expand(vector))[:, free_indices] * scales,
            bounds=(scaled_lower, scaled_upper),
            method="trf",
            # The rescaling above already makes one unit a useful physical step.
            x_scale=1.0,
            # Tight enough that L-BFGS-B, restarted from the end point, stops
            # after one iteration; the evaluation count barely moves past 1e-8.
            ftol=1.0e-12, xtol=1.0e-12, gtol=1.0e-10, max_nfev=1000,
        )
        final_scaled = np.asarray(result.x)
        # Value and gradient from the solver's own residuals and Jacobian at the
        # solution (gradient = J^T r), so this path never compiles the
        # objective's value-and-gradient: 1.2 s an IGRINS order.
        value = 0.5 * float(np.dot(result.fun, result.fun))
        final_gradient = np.asarray(result.jac).T @ np.asarray(result.fun)
        gradient_norm = float(np.max(np.abs(_projected_gradient(
            final_scaled, final_gradient, scaled_lower, scaled_upper
        ))))
        converged = bool(result.status > 0) and gradient_norm <= _MAX_PROJECTED_SCALED_GRADIENT
        message = f"trf: {result.message} ({result.nfev} evaluations)"
        if result.status > 0 and not converged:
            message = (f"{message}; projected scaled gradient {gradient_norm:.3g} "
                       f"exceeds {_MAX_PROJECTED_SCALED_GRADIENT:g}")
        final_vector = center.copy()
        final_vector[free_indices] += scales * final_scaled

        class LeastSquaresResult:
            fun = value
            # One Jacobian per accepted step: the counterpart of L-BFGS-B's nit.
            nit = int(result.njev)

        result = LeastSquaresResult()
    elif free_indices.size:
        result = minimize(
            scipy_objective,
            initial_scaled,
            method="L-BFGS-B",
            jac=True,
            bounds=scaled_bounds,
            options={"ftol": 1.0e-12, "gtol": 1.0e-6, "maxiter": 1000, "maxls": 50},
        )
        final_scaled = np.asarray(result.x)
        _, final_gradient = scipy_objective(final_scaled)
        scaled_lower = np.asarray([value[0] for value in scaled_bounds])
        scaled_upper = np.asarray([value[1] for value in scaled_bounds])
        gradient_norm = float(np.max(np.abs(_projected_gradient(
            final_scaled, final_gradient, scaled_lower, scaled_upper
        ))))
        # Float32 wing values have a small quantization floor even though
        # their custom derivative remains smooth. One optimizer unit is a
        # physically useful parameter step, so this still rejects the former
        # false convergence by more than three orders of magnitude.
        converged = bool(result.success) and gradient_norm <= _MAX_PROJECTED_SCALED_GRADIENT
        message = str(result.message)
        if result.success and not converged:
            message = (
                f"{message}; projected scaled gradient {gradient_norm:.3g} "
                f"exceeds {_MAX_PROJECTED_SCALED_GRADIENT:g}"
            )
        final_vector = center.copy()
        final_vector[free_indices] += scales * final_scaled
    else:
        final_scaled = initial_scaled
        final_vector = center
        converged = True
        message = "all parameters fixed"
        gradient_norm = 0.0

        class FixedResult:
            fun = float(objective(expand(initial_scaled))[0])
            nit = 0
            hess_inv = None

        result = FixedResult()

    return _finish_fit(objective, order, final_vector, free_indices, bound_array, covariance,
                       converged=converged, message=message, value=float(result.fun),
                       iterations=int(result.nit),
                       curvature=(lambda: objective.fisher_information(final_vector))
                       if solver == "trf" and free_indices.size else None)


def _prepare_bounds(codec, initial, bounds):
    """Start, bound array, free indices and per-parameter scale of one fit."""
    if codec.continuum_size != len(np.asarray(initial.continuum_coeffs)):
        raise ValueError("the compiled objective was built for a different continuum degree")
    names = list(codec.names)
    missing = [name for name in names if name not in bounds]
    if missing:
        raise ValueError(f"missing parameter bounds: {', '.join(missing)}")
    full_initial = codec.pack(initial)
    bound_array = np.asarray([bounds[name] for name in names], dtype=float)
    if np.any(np.isnan(bound_array)) or np.any(bound_array[:, 0] > bound_array[:, 1]):
        raise ValueError("parameter bounds must be ordered and not NaN")
    if np.any(~np.isfinite(full_initial)):
        raise ValueError("initial parameters must be finite")
    full_initial = np.clip(full_initial, bound_array[:, 0], bound_array[:, 1])
    free = bound_array[:, 0] < bound_array[:, 1]
    full_initial[~free] = bound_array[~free, 0]
    # A pinned parameter's scale is 1 and its scaled bounds are (0, 0).
    scales = np.asarray([_parameter_scale(name, *bound) if is_free else 1.0
                         for name, bound, is_free in zip(names, bound_array, free)])
    return full_initial, bound_array, np.flatnonzero(free), scales


def _finish_fit(objective, order, final_vector, free_indices, bound_array, covariance, *,
                converged, message, value, iterations, curvature=None):
    names = list(objective.codec.names)
    parameters = objective.codec.unpack(jnp.asarray(final_vector))
    model_flux, transmission = objective.products(final_vector)
    residuals = np.asarray(order.flux) - model_flux
    if covariance:
        covariance_matrix, correlation, condition, at_bound = _uncertainty(
            objective, final_vector, free_indices, bound_array, names,
            curvature=None if curvature is None else curvature())
    else:
        covariance_matrix, correlation, condition, at_bound = None, None, None, ()
    normalization = 0.5 * np.sum(np.where(np.asarray(order.mask), np.log(np.asarray(order.uncertainty) ** 2), 0.0))
    return FitResult(
        parameters=parameters,
        covariance=covariance_matrix,
        correlation=correlation,
        condition_number=condition,
        at_bound=at_bound,
        transmission=transmission,
        model_flux=model_flux,
        residuals=residuals,
        success=converged,
        message=message,
        objective=float(value + normalization),
        iterations=int(iterations),
    )


def fit_orders(
    model: TelluricModel,
    orders: Sequence[SpectralOrder],
    initials: Sequence[TelluricParameters],
    bounds: Sequence[Mapping[str, tuple[float, float]]],
    objective: OrderObjective,
    covariance: bool = True,
    pad_to: int | None = None,
) -> list[FitResult]:
    """Fit several observations of one order at once, on the device.

    The frames must sample the same wavelengths with the same source -- what
    :meth:`OrderObjective.rebind` checks -- and each gets its own start and
    bounds, so each its own free set. All of them are solved by one compiled
    bounded Levenberg-Marquardt call (:mod:`tellurix.levenberg_marquardt`),
    vmapped over the frames: the loop never returns to the host, and the
    frames' model evaluations share each kernel launch.

    A vmapped loop runs until its slowest member stops, so one frame at the
    evaluation cap holds up the batch. The batch size is a shape, so a batch of
    another size compiles afresh; ``pad_to`` fills the batch with pinned copies
    of the first frame, which stop before their first iteration. ``objective``
    is left bound to the last order.

    Success means what it means under TRF: the solver stopped on a tolerance
    and the projected scaled gradient is within the same limit. The covariance
    is the expected Hessian from the solver's own final Jacobian.
    """
    if not (len(orders) == len(initials) == len(bounds)):
        raise ValueError("orders, initials and bounds must be the same length")
    if not orders:
        return []
    if objective.model is not model:
        raise ValueError("the compiled objective was built for a different model")
    codec = objective.codec
    prepared = [_prepare_bounds(codec, initial, bound) for initial, bound in zip(initials, bounds)]
    data = []
    for order in orders:
        objective.rebind(order)
        data.append(objective._data)
    size = max(len(orders), int(pad_to or 0))
    count = len(codec.names)
    centers = np.stack([p[0] for p in prepared])
    scales = np.stack([p[3] for p in prepared])
    lower = (np.stack([p[1][:, 0] for p in prepared]) - centers) / scales
    upper = (np.stack([p[1][:, 1] for p in prepared]) - centers) / scales
    extra = size - len(orders)
    if extra:
        centers = np.concatenate([centers, np.repeat(centers[:1], extra, axis=0)])
        scales = np.concatenate([scales, np.ones((extra, count))])
        lower = np.concatenate([lower, np.zeros((extra, count))])
        upper = np.concatenate([upper, np.zeros((extra, count))])
        data = data + [data[0]] * extra
    stacked = [jnp.stack([frame[index] for frame in data]) for index in range(len(data[0]))]
    constants, solve = objective._device_solver()
    solved = jax.device_get(solve(constants, np.zeros((size, count)), lower, upper,
                                  centers, scales, *stacked))

    results = []
    for index, order in enumerate(orders):
        objective.rebind(order)
        center, bound_array, free_indices, scale = prepared[index]
        scaled = np.asarray(solved["x"][index], dtype=float)
        residual = np.asarray(solved["residual"][index], dtype=float)
        scaled_jacobian = np.asarray(solved["jacobian"][index], dtype=float)
        status = int(solved["status"][index])
        gradient = scaled_jacobian.T @ residual
        gradient_norm = float(np.max(np.abs(_projected_gradient(
            scaled[free_indices], gradient[free_indices],
            lower[index, free_indices], upper[index, free_indices])), initial=0.0))
        converged = status > 0 and gradient_norm <= _MAX_PROJECTED_SCALED_GRADIENT
        message = (f"lm: {STATUS_MESSAGES[status]} "
                   f"({int(solved['evaluations'][index])} evaluations)")
        if status > 0 and not converged:
            message = (f"{message}; projected scaled gradient {gradient_norm:.3g} "
                       f"exceeds {_MAX_PROJECTED_SCALED_GRADIENT:g}")
        final_vector = center + scale * scaled
        jacobian = scaled_jacobian / scale
        results.append(_finish_fit(
            objective, order, final_vector, free_indices, bound_array, covariance,
            converged=converged, message=message, value=0.5 * float(residual @ residual),
            # Accepted steps, the counterpart of TRF's Jacobian count.
            iterations=int(solved["accepted"][index]),
            curvature=(lambda v=final_vector, r=residual, j=jacobian:
                       objective.fisher_information(v, residual=r, jacobian=j))
            if free_indices.size else None))
    return results
