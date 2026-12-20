"""What batching an IGRINS order's frames could save.

One order (K80 by default; pass another number), its ten DCT 2018 frames, flat
source, blaze off. Times the compiled residual and Jacobian one frame at a time --
what the TRF solver does, one host round trip each -- against one vmapped call
over all ten. Run: `uv run python benchmarks/igrins_batch_probe.py [order]`.
"""
import os, sys, time, glob
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from pathlib import Path
import numpy as np
import tellurix  # noqa: F401  (x64 before ExoJAX)
import jax, jax.numpy as jnp
from tellurix import DataPaths, load_atmosphere_csv
from tellurix_igrins import (StandardFitSettings, build_order_context, fit_one,
                             read_igrins_observation)

root = Path("/home/jjlee/tellurix")
number = int(sys.argv[1]) if len(sys.argv) > 1 else 80
frames = ["0033", "0035", "0039", "0045", "0063", "0084", "0090", "0094", "0100", "0108"]
band = "K" if number < 97 else "H"
obs = [read_igrins_observation(glob.glob(str(root / f"data/igrins/20181220_{f}/SDC{band}_*.spec.fits"))[0])
       for f in frames]
settings = StandardFitSettings(solver="trf", h2o_pressure_shift="aer", stellar="flat")
paths = DataPaths.bootstrapped(root)
profile = load_atmosphere_csv(root / "data/profiles/dct_2018.csv")
context = build_order_context(obs[0], number, settings, paths, profile, None)
row, objective = fit_one(context, obs[0], settings, None, write_arrays=False)
constants, run, jac = objective._residual_compiled()

data, vectors = [], []
for o in obs:
    _, objective = fit_one(context, o, settings, objective, write_arrays=False)
    data.append(objective._data)
    vectors.append(np.asarray(objective.codec.pack(objective.codec.unpack(
        jnp.zeros(len(objective.codec.names))))))
x = np.zeros(len(objective.codec.names))


def one_at_a_time():
    for d in data:
        np.asarray(run(constants, x, *d)); np.asarray(jac(constants, x, *d))


stacked = [jnp.stack([d[i] for d in data]) for i in range(4)]
X = jnp.zeros((len(data), x.size))
vrun = jax.jit(jax.vmap(run, in_axes=(None, 0, 0, 0, 0, 0)))
vjac = jax.jit(jax.vmap(jac, in_axes=(None, 0, 0, 0, 0, 0)))


def batched():
    np.asarray(vrun(constants, np.asarray(X), *stacked)); np.asarray(vjac(constants, np.asarray(X), *stacked))


for name, f in (("one at a time", one_at_a_time), ("vmapped", batched)):
    f()
    t = time.perf_counter()
    for _ in range(20):
        f()
    each = (time.perf_counter() - t) / 20
    print(f"{band}{number} {name}: {1e3 * each:.1f} ms for {len(data)} frames' residual + Jacobian "
          f"({1e3 * each / len(data):.2f} ms per frame)")
print("parameters", x.size, "pixels", data[0][0].shape)
