"""Affine CROWN bounds for a vector function on a single input box."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax_verify.src import bound_propagation, concretization, synthetic_primitives
from jax_verify.src.linear import backward_crown

from .interval import Interval
from .settings import CONFIG


class CROWNResult(NamedTuple):
    """Lower and upper affine forms with trailing (output, input) matrix axes."""

    lC: jax.Array
    uC: jax.Array
    ld: jax.Array
    ud: jax.Array

    def __call__(self, x: jax.Array | Interval) -> Interval:
        if isinstance(x, Interval):
            # Selecting endpoints directly avoids losing a small endpoint
            # when the center and radius nearly cancel.
            lo, hi = x.lo[..., None, :], x.hi[..., None, :]
            lower = jnp.sum(self.lC * jnp.where(self.lC >= 0, lo, hi), axis=-1)
            upper = jnp.sum(self.uC * jnp.where(self.uC >= 0, hi, lo), axis=-1)
        else:
            lower, upper = jnp.matvec(self.lC, x), jnp.matvec(self.uC, x)
        return Interval(lower + self.ld, upper + self.ud)


class _CrownTransform(backward_crown.LinearBoundBackwardTransform):
    def primitive_backtransform(self, context, primitive, *args, **params):
        # JAX 0.8.1 adds an accuracy parameter absent from these relaxations.
        if primitive in (jax.lax.exp_p, jax.lax.tanh_p):
            if params.get("accuracy") is None:
                params.pop("accuracy", None)
        return super().primitive_backtransform(context, primitive, *args, **params)


_TRANSFORM = _CrownTransform(
    backward_crown.backward_crown_transform.relaxer,
    (*backward_crown.CONCRETIZE_ARGS_PRIMITIVE, jax.lax.tanh_p),
)


class _AffineOutput(concretization.ChunkedBackwardConcretizer):
    """Keep the final CROWN expressions symbolic in the original input."""

    def concrete_bound(self, graph, inputs, env, node_ref):
        # Nested calls can expose the same node under several JAX variables.
        (output,) = graph.outputs
        if env[node_ref] is not env[output]:
            return super().concrete_bound(graph, inputs, env, node_ref)

        # Lower bounds on -f give upper bounds on f after negation.
        eye = jnp.eye(env[output].shape[0])
        objectives = backward_crown.identity(jnp.concatenate((eye, -eye)))
        (forms,), _ = graph.backward_propagation(
            _TRANSFORM, env, {output: objectives}, [(0,)]
        )
        lower, neg_upper = jnp.split(forms.lin_coeffs, 2)
        bias, neg_bias = jnp.split(forms.offset, 2)
        return CROWNResult(lower, -neg_upper, bias, -neg_bias)


# Linear fusion is incompatible with JAX 0.8.1 in the pinned verifier.
_SIMPLIFY = synthetic_primitives.simplifier_composition(
    synthetic_primitives.activation_simplifier,
    synthetic_primitives.hoist_constant_computations,
)


def crown(f, in_len: int, out_len: int, enable_r: bool = False):
    """Bound f(W @ z + b) or f(W @ z + b + r) in coordinates z or [z, r]."""

    def compute(
        init_bound: Interval, affine_weight=None, affine_coeff=None
    ) -> CROWNResult:
        use_x64 = jax.config.x64_enabled and CONFIG["FP64_IN_CROWN"]
        with jax.enable_x64(use_x64):
            dtype = jnp.float64 if use_x64 else jnp.float32
            if affine_weight is None:
                affine_weight = jnp.eye(in_len)
            weight = jnp.asarray(affine_weight, dtype)
            if affine_coeff is None:
                affine_coeff = jnp.zeros(weight.shape[0])
            bias = jnp.asarray(affine_coeff, dtype)
            size = in_len + (weight.shape[0] if enable_r else 0)
            if init_bound.lo.shape != (size,) or init_bound.hi.shape != (size,):
                raise ValueError(f"Expected input bound vectors of length {size}")
            box = bound_propagation.IntervalBound(
                jnp.asarray(init_bound.lo, dtype), jnp.asarray(init_bound.hi, dtype)
            )

            def model(x):
                y = weight @ x[:in_len] + bias
                if enable_r:
                    y = y + x[in_len:]
                return jnp.reshape(f(y), (out_len,))

            algorithm = concretization.BackwardConcretizingAlgorithm(
                _AffineOutput(_TRANSFORM)
            )
            result, _ = bound_propagation.bound_propagation(
                algorithm, model, box, graph_simplifier=_SIMPLIFY
            )
            return result

    return compute


def affine_crown(crown_nn, box_lo, box_hi, weight, coeff, output_dtype,
                 remainder: Interval | None = None):
    """Return batched slope, center and radius over the retained variables z.

    With disturbances, CROWN sees [z, state remainder, zero reference noise].
    Only the first V columns are retained in the Taylor polynomial.
    """
    V = box_lo.shape[1]
    lo, hi = box_lo, box_hi
    if remainder is not None:
        fixed = weight.shape[1] - remainder.lo.shape[1]
        zeros = jnp.zeros((lo.shape[0], fixed), dtype=lo.dtype)
        lo = jnp.concatenate((lo, remainder.lo, zeros), axis=1)
        hi = jnp.concatenate((hi, remainder.hi, zeros), axis=1)

    lower, upper, bl, bu = jax.vmap(crown_nn)(Interval(lo, hi), weight, coeff)

    if remainder is not None:
        # Eliminate each disturbance using its own bound's slope.
        state = slice(V, V + remainder.lo.shape[1])
        lR, uR = lower[..., state], upper[..., state]
        rl, rh = remainder.lo[:, None, :], remainder.hi[:, None, :]
        bl = bl + jnp.sum(lR * jnp.where(lR >= 0, rl, rh), axis=-1)
        bu = bu + jnp.sum(uR * jnp.where(uR >= 0, rh, rl), axis=-1)

    # For slopes T-d and T+d, subtract/add max_z d @ z from/to the
    # respective biases. This also works on asymmetric and point boxes.
    lower, upper = lower[..., :V], upper[..., :V]
    slope = (lower + upper) * 0.5
    d = (upper - lower) * 0.5
    slack = jnp.maximum(d * lo[:, None, :V], d * hi[:, None, :V]).sum(axis=-1)
    center = (bl + bu) * 0.5
    radius = (bu - bl) * 0.5 + slack
    return slope.astype(output_dtype), center.astype(output_dtype), radius.astype(output_dtype)
