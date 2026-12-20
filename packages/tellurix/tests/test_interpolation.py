import jax
import jax.numpy as jnp
import numpy as np

from tellurix.interpolation import interp


def test_matches_jnp_interp_including_ends_and_repeats():
    rng = np.random.default_rng(3)
    xp = np.sort(rng.uniform(0.0, 10.0, 300))
    xp[50] = xp[49]  # a zero-width interval
    fp = rng.normal(size=xp.size)
    x = np.concatenate([rng.uniform(-1.0, 11.0, 2000), xp, [xp[0], xp[-1]]])
    # jnp.interp is jitted inside, so compare it with a compiled interp: run
    # op by op, ours rounds the last bit differently on some CPUs (XLA fuses
    # the compiled one into multiply-adds), and the model only ever runs it
    # compiled.
    np.testing.assert_array_equal(np.asarray(jax.jit(interp)(x, xp, fp)),
                                  np.asarray(jnp.interp(x, xp, fp)))


def test_gradients_match_and_no_device_loop():
    xp = jnp.linspace(0.0, 1.0, 64)
    x = jnp.linspace(-0.1, 1.1, 101)
    def loss(fn, fp):
        return jnp.sum(fn(x, xp, fp) ** 2)
    fp = jnp.sin(7.0 * xp)
    np.testing.assert_allclose(jax.grad(lambda f: loss(interp, f))(fp),
                               jax.grad(lambda f: loss(jnp.interp, f))(fp), rtol=1e-12, atol=1e-14)
    text = jax.jit(interp).lower(x, xp, fp).compile().as_text()
    assert " while(" not in text
