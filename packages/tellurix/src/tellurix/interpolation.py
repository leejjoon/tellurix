"""Linear interpolation without a device loop.

``jnp.interp`` finds intervals with ``searchsorted``'s default ``scan`` method, a
``while`` loop that XLA runs step by step. On GPU with JAX 0.10 and later every
step pays a host round trip, so the four interpolations of one forward model on
an IGRINS order cost ~2 ms of latency against ~0.7 ms of work. The unrolled
binary search compiles to straight-line code and gives identical results.
"""

import jax.numpy as jnp
import numpy as np


def searchsorted(sorted_array, values, side: str = "left"):
    """``jnp.searchsorted`` with the loop-free ``scan_unrolled`` method."""
    return jnp.searchsorted(sorted_array, values, side=side, method="scan_unrolled")


def interp(x, xp, fp):
    """``jnp.interp(x, xp, fp)`` (constant ends), with :func:`searchsorted`."""
    x, xp, fp = jnp.asarray(x), jnp.asarray(xp), jnp.asarray(fp)
    i = jnp.clip(searchsorted(xp, x, side="right"), 1, xp.size - 1)
    df = fp[i] - fp[i - 1]
    dx = xp[i] - xp[i - 1]
    delta = x - xp[i - 1]
    # As in jnp.interp: a zero-width interval gives the left value, not NaN.
    tiny = jnp.abs(dx) <= np.spacing(np.finfo(dx.dtype).eps)
    f = jnp.where(tiny, fp[i - 1], fp[i - 1] + (delta / jnp.where(tiny, 1, dx)) * df)
    f = jnp.where(x < xp[0], fp[0], f)
    return jnp.where(x > xp[-1], fp[-1], f)
