"""A bounded Levenberg-Marquardt least-squares solver that runs on the device.

scipy's trust-region reflective solver (``fit_order(..., solver="trf")``) spends
most of an IGRINS iteration on the host: on a K order, ~1 ms of a ~3.4 ms
iteration is the model's residual and Jacobian, the rest scipy's own linear
algebra and the round trips. This solver is the whole loop under
``lax.while_loop``, so it is one compiled call per fit -- and, written over one
problem with no Python control flow, it can be ``vmap``-ped over the frames of
an order, which share the model and differ only in their data and bounds.

It is not TRF. It is a projected Levenberg-Marquardt: a Gauss-Newton step
damped by ``lambda * D`` (D the running maximum of the curvature's diagonal,
MINPACK's scaling) over the parameters that are free and not held at a bound
by the gradient, clipped back into the box, and accepted when the actual
reduction is a fair fraction of the predicted one. A parameter is pinned by
giving it equal bounds, and the bounds are operands, so one compilation
serves every stage of a staged fit and every frame's own free set.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Why the loop ended, in the order the tests are made. Positive is a stop the
# solver chose; zero ran out of evaluations.
STATUS_MESSAGES = {
    0: "the maximum number of evaluations is exceeded",
    1: "the projected gradient is below gtol",
    2: "the cost reduction is below ftol",
    3: "the step is below xtol",
    4: "no step reduces the cost any further (damping at its limit)",
}

_BOUND_TOLERANCE = 1.0e-10
_MAXIMUM_DAMPING = 1.0e16
_ACCEPT_RATIO = 1.0e-4


def _projected_gradient(x, gradient, lower, upper):
    pinned = upper <= lower
    held = (((x <= lower + _BOUND_TOLERANCE) & (gradient > 0.0))
            | ((x >= upper - _BOUND_TOLERANCE) & (gradient < 0.0)))
    return jnp.where(pinned | held, 0.0, gradient)


def bounded_levenberg_marquardt(residual_and_jacobian, x0, lower, upper, *,
                                ftol=1.0e-12, xtol=1.0e-12, gtol=1.0e-10,
                                max_evaluations=1000, initial_damping=1.0e-3):
    """Minimize 1/2 |r(x)|^2 over lower <= x <= upper.

    ``residual_and_jacobian(x)`` returns ``(r, J)``. ``lower == upper`` pins a
    parameter. The tolerances follow scipy's ``least_squares`` meanings: stop
    when an accepted step lowers the cost by less than ``ftol`` of it, when the
    step is shorter than ``xtol * (xtol + |x|)``, or when the projected
    gradient's largest entry is below ``gtol`` times the cost's scale (here an
    absolute value: the caller's variables are already scaled). A trial point
    with a non-finite residual is a rejected step, never an answer.

    Returns a dict: ``x``, ``residual``, ``jacobian`` (both at ``x``),
    ``evaluations`` (residual-and-Jacobian calls), ``accepted`` steps and
    ``status`` (a key of :data:`STATUS_MESSAGES`).
    """

    x0 = jnp.clip(jnp.asarray(x0, dtype=float), lower, upper)
    free = upper > lower
    residual, jacobian = residual_and_jacobian(x0)
    cost = 0.5 * jnp.dot(residual, residual)
    gradient = jacobian.T @ residual
    status = jnp.where(jnp.max(jnp.abs(_projected_gradient(x0, gradient, lower, upper)),
                               initial=0.0) <= gtol, 1, -1)
    diagonal = jnp.where(free, jnp.sum(jacobian**2, axis=0), 1.0)

    state = dict(x=x0, residual=residual, jacobian=jacobian, cost=cost,
                 damping=jnp.asarray(initial_damping, dtype=float),
                 growth=jnp.asarray(2.0), diagonal=diagonal,
                 evaluations=jnp.asarray(1), accepted=jnp.asarray(0),
                 status=jnp.asarray(status))

    def running(state):
        return state["status"] < 0

    def iterate(state):
        x, r, J, cost = state["x"], state["residual"], state["jacobian"], state["cost"]
        gradient = J.T @ r
        projected = _projected_gradient(x, gradient, lower, upper)
        # Held: at a bound with the gradient pushing outward (or pinned).
        moving = free & ~((projected == 0.0) & (gradient != 0.0))
        curvature = J.T @ J
        diagonal = jnp.maximum(state["diagonal"], jnp.where(free, jnp.diag(curvature), 0.0))
        damping_diagonal = state["damping"] * jnp.maximum(diagonal, 1.0e-30)

        def solve(moving):
            # Over the moving parameters only; the rest get a unit diagonal
            # and a zero right-hand side, so their step is exactly zero and the
            # system stays positive definite.
            system = (jnp.where(moving[:, None] & moving[None, :], curvature, 0.0)
                      + jnp.diag(jnp.where(moving, damping_diagonal, 1.0)))
            return -jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(system),
                                               jnp.where(moving, gradient, 0.0))

        # The gradient's sign is not enough to tell which parameters a bound
        # holds: a coupled one at its bound can have an inward gradient and an
        # outward Gauss-Newton step, and clipping that step leaves a direction
        # the model says goes uphill. On IGRINS K95 (a degree-9 continuum
        # under deep CO2) that rejected every other step and ran out of
        # evaluations 700 short of TRF's minimum. Holding such a parameter and
        # solving again is the projected-Newton remedy: 126 evaluations there.
        step = solve(moving)
        for _ in range(3):
            outward = (((x <= lower + _BOUND_TOLERANCE) & (step < 0.0))
                       | ((x >= upper - _BOUND_TOLERANCE) & (step > 0.0)))
            moving = moving & ~outward
            step = solve(moving)

        def predicted_reduction(step):
            return -(gradient @ step) - 0.5 * step @ (curvature @ step)

        # A step that crosses a bound is either clipped there coordinate by
        # coordinate or shortened as a whole to the first bound it meets; the
        # latter keeps the direction, so its predicted reduction stays
        # positive. Take whichever the model prefers -- no evaluation needed.
        clipped = jnp.clip(x + step, lower, upper) - x
        room = jnp.where(step > 0.0, (upper - x) / jnp.where(step > 0.0, step, 1.0),
                         jnp.where(step < 0.0, (lower - x) / jnp.where(step < 0.0, step, 1.0),
                                   jnp.inf))
        shortened = jnp.clip(jnp.min(jnp.where(moving, room, jnp.inf), initial=1.0),
                             0.0, 1.0) * step
        take_shortened = predicted_reduction(shortened) > predicted_reduction(clipped)
        step = jnp.where(take_shortened, shortened, clipped)
        trial = jnp.clip(x + step, lower, upper)
        step = trial - x
        predicted = predicted_reduction(step)

        new_r, new_J = residual_and_jacobian(trial)
        new_cost = 0.5 * jnp.dot(new_r, new_r)
        finite = jnp.isfinite(new_cost) & jnp.all(jnp.isfinite(new_J))
        actual = cost - new_cost
        ratio = jnp.where(predicted > 0.0, actual / jnp.where(predicted > 0.0, predicted, 1.0), -1.0)
        accept = finite & (predicted > 0.0) & (ratio > _ACCEPT_RATIO)

        # Nielsen's update: a good model shrinks the damping smoothly rather
        # than by a fixed factor, a rejected step doubles how fast it grows.
        damping = jnp.where(
            accept, state["damping"] * jnp.maximum(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3),
            state["damping"] * state["growth"])
        growth = jnp.where(accept, 2.0, 2.0 * state["growth"])

        x = jnp.where(accept, trial, x)
        r = jnp.where(accept, new_r, r)
        J = jnp.where(accept, new_J, J)
        evaluations = state["evaluations"] + 1
        new_projected = _projected_gradient(x, J.T @ r, lower, upper)
        status = jnp.where(
            accept & (jnp.max(jnp.abs(new_projected), initial=0.0) <= gtol), 1,
            jnp.where(accept & (actual < ftol * cost) & (ratio > 0.25), 2,
                      jnp.where(accept & (jnp.linalg.norm(step)
                                          < xtol * (xtol + jnp.linalg.norm(x))), 3,
                                jnp.where(damping > _MAXIMUM_DAMPING, 4,
                                          jnp.where(evaluations >= max_evaluations, 0, -1)))))
        return dict(x=x, residual=r, jacobian=J, cost=jnp.where(accept, new_cost, cost),
                    damping=damping, growth=growth, diagonal=diagonal,
                    evaluations=evaluations, accepted=state["accepted"] + accept,
                    status=status)

    state = jax.lax.while_loop(running, iterate, state)
    return {key: state[key] for key in
            ("x", "residual", "jacobian", "evaluations", "accepted", "status")}
