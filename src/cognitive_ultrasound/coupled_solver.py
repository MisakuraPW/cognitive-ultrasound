"""Common posterior sampler. No per-case Python closures inside a JAX trace."""

import inspect
from time import perf_counter
import numpy as np
from .preparation.sampling import warm_solver
from .delayed_casl import Casl
from .provenance import sha256
from .preparation.common import read_json

VIVIT = "a12a9ca054b3855de438e0b4f67fe3c84231970014c4ab3c9bca289e41889b89"


def blend(image, low, weight, xp):
    # Last slot only. A low component changes both depth samples equally.
    pair = image[..., -1].reshape((*image.shape[:-3], 56, 2, 112))
    changed = pair + (weight * (low - pair.mean(-2)))[..., None, :]
    return xp.concatenate(
        [image[..., :2], changed.reshape(image.shape[:-1] + (1,))], axis=-1
    )


class Solver:
    def __init__(self, checkpoint, vivit):
        self.core = Casl(str(checkpoint))
        self.jax = jax = self.core.jax
        from .seqdiff_plus import load_predictor
        import jax.numpy as jnp
        import keras
        from zea.func import split_seed

        if (
            sha256(vivit) != VIVIT
            or read_json(vivit.parent / "complete.json")["checkpoint_sha256"] != VIVIT
        ):
            raise ValueError("Unverified ViViT")
        model = load_predictor(vivit)
        self.predict = jax.jit(lambda a: model(a, training=False))
        posterior = inspect.unwrap(self.core.adapter.agent.recover).keywords[
            "posterior_sample"
        ]
        diffusion = inspect.getclosurevars(posterior).nonlocals["model"]

        def make(steps):
            def one(measured, mask, init, key, anchor, amount):
                if steps == 50:
                    return posterior(measured, mask, init, key)

                def particle(sample, k):
                    k1, k2 = split_seed(k, 2)
                    noise = keras.random.normal(shape=(1, 112, 112, 3), seed=k1)

                    def guide(clean):
                        return blend(clean, anchor, amount, jnp)

                    return warm_solver(
                        diffusion,
                        measured[None],
                        noise,
                        500,
                        sample[None],
                        450,
                        k2,
                        dict(inference_steps=steps, guidance_steps=steps),
                        dict(mask=mask[None], omega=10),
                        guide,
                    )[0]

                return jax.vmap(particle)(init, split_seed(key, 2))

            return one

        self.kernels = {(s, 1): jax.jit(make(s)) for s in (4, 6, 8, 16, 50)}
        self.kernels[(4, 3)] = jax.jit(jax.vmap(make(4)))
        self.compilation = {}
        self.keys = jax.jit(
            lambda key: jax.lax.scan(
                lambda carry, _: (
                    jax.random.split(carry, 3)[2],
                    jax.random.split(carry, 3)[0],
                ),
                key,
                None,
                length=63,
            )[1]
        )

    def run(self, steps, args, batch=1):
        import jax.numpy as jnp

        key = (steps, batch)
        fun = self.kernels[key]
        if str(key) not in self.compilation:
            started = perf_counter()
            self.jax.block_until_ready(fun(*[jnp.asarray(v) for v in args]))
            self.compilation[str(key)] = perf_counter() - started
            print("COMPILED", key, self.compilation[str(key)], flush=True)
        result = np.asarray(fun(*[jnp.asarray(v) for v in args]))
        if result.dtype != np.float32 or not np.isfinite(result).all():
            raise FloatingPointError("invalid posterior")
        return result

    def transition(self, history):
        x = np.stack(history[-4:], axis=1)
        if "vivit" not in self.compilation:
            start = perf_counter()
            self.jax.block_until_ready(self.predict(x))
            self.compilation["vivit"] = perf_counter() - start
        return np.asarray(self.predict(x))[..., 0]
