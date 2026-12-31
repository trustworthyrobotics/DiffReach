from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.extend import core

import src.interval as iv
import src.settings as settings
from src.polynomial import QuadPoly, poly_unary
from src.taylor_model import QuadTM, tm_unary_lagrange

Array = jnp.ndarray
Symbolic = QuadPoly | QuadTM


@dataclass
class ClosedProg:
    jaxpr: core.Jaxpr
    consts: list
    D: int


def _trace_prog(f: Callable, D: int) -> ClosedProg:
    x0 = jnp.zeros((D,), jnp.float32)
    closed, output = jax.make_jaxpr(f, return_shape=True)(x0)
    if not isinstance(output, jax.ShapeDtypeStruct):
        raise ValueError("Analytic RHS must return exactly one array. Stack components with jnp.stack.")
    return ClosedProg(closed.jaxpr, closed.consts, D)


def _walk(jaxpr, consts, args, symbolic):
    """Evaluate one frame. Only the outer RHS is restricted to one result."""
    env = dict(zip(jaxpr.constvars, consts, strict=True))
    env.update(zip(jaxpr.invars, args, strict=True))

    def read(v):
        return v.val if isinstance(v, core.Literal) else env[v]

    for eqn in jaxpr.eqns:
        p = eqn.primitive
        ins = [read(v) for v in eqn.invars]
        if eqn.effects:
            raise TypeError(f"Analytic RHS requires pure operations, got {p} with effects {eqn.effects}")
        if not any(isinstance(x, Symbolic) for x in ins):
            subfuns, params = p.get_bind_params(eqn.params)
            result = p.bind(*subfuns, *ins, **params)
            outs = result if p.multiple_results else (result,)
        elif p is core.primitives.jit_p:
            inner = eqn.params.get("jaxpr")
            if not isinstance(inner, core.ClosedJaxpr):
                raise TypeError("Analytic RHS jit requires a closed JAXPR")
            outs = _walk(inner.jaxpr, inner.consts, ins, symbolic)
        else:
            outs = (symbolic(eqn, ins),)
        env.update(zip(eqn.outvars, outs, strict=True))
    return tuple(read(v) for v in jaxpr.outvars)


# Point derivatives for both domains, followed by the interval rules for TM.
_UNARY = {
    lax.sin_p: (jnp.sin, jnp.cos, lambda x: -jnp.sin(x),
                iv.iv_sin, iv.iv_sin_fpp, iv.iv_sin_fppp),
    lax.cos_p: (jnp.cos, lambda x: -jnp.sin(x), lambda x: -jnp.cos(x),
                iv.iv_cos, iv.iv_cos_fpp, iv.iv_cos_fppp),
    lax.tanh_p: (jnp.tanh, lambda x: 1 - jnp.tanh(x)**2,
                 lambda x: -2 * jnp.tanh(x) * (1 - jnp.tanh(x)**2),
                 iv.iv_tanh, iv.iv_tanh_fpp, iv.iv_tanh_fppp),
    lax.tan_p: (jnp.tan, lambda x: 1 / jnp.cos(x)**2, lambda x: 2 * jnp.sin(x) / jnp.cos(x)**3,
                iv.iv_tan, iv.iv_tan_fpp, iv.iv_tan_fppp),
    lax.exp_p: (jnp.exp, jnp.exp, jnp.exp, iv.iv_exp, iv.iv_exp_fpp, iv.iv_exp_fppp),
    lax.log_p: (jnp.log, lambda x: 1 / x, lambda x: -1 / x**2,
                iv.iv_log, iv.iv_log_fpp, iv.iv_log_fppp),
    lax.sqrt_p: (jnp.sqrt, lambda x: 0.5 / jnp.sqrt(x), lambda x: -0.25 / x**1.5,
                 iv.iv_sqrt, iv.iv_sqrt_fpp, iv.iv_sqrt_fppp),
}


def _broadcast(x: Symbolic, shape: tuple[int, ...]) -> Symbolic:
    # Both domains store scalars as one-element vectors.
    shape = shape or (1,)
    if x.logical_shape == shape:
        return x
    dims = tuple(range(len(shape) - len(x.logical_shape), len(shape)))
    return x.broadcast_in_dim(shape, dims)


def _eval_rhs(prog: ClosedProg, ref: Symbolic, box: tuple) -> Symbolic:
    if len(prog.jaxpr.invars) != 1 or len(prog.jaxpr.outvars) != 1:
        raise ValueError("Analytic RHS requires one input and exactly one array output")
    lift = QuadPoly.to_poly_like if isinstance(ref, QuadPoly) else QuadTM.to_tm_like

    def symbolic(eqn, ins):
        p, params = eqn.primitive, eqn.params
        x = ins[0]
        if p is lax.reshape_p:
            dims = params["dimensions"]
            if dims is not None and tuple(dims) != tuple(range(len(dims))):
                raise NotImplementedError(f"Unsupported reshape permutation dimensions={dims}")
            return x.reshape(params["new_sizes"])
        if p is lax.squeeze_p:
            return x.squeeze(params["dimensions"])
        if p is lax.broadcast_in_dim_p:
            return x.broadcast_in_dim(params["shape"], params["broadcast_dimensions"])
        if p is lax.slice_p:
            return type(ref).slice(
                x, tuple(params["start_indices"]), tuple(params["limit_indices"]), params["strides"]
            )
        if p is lax.concatenate_p:
            return type(ref).concat([lift(a, ref) for a in ins], axis=params["dimension"])
        if p is lax.reduce_sum_p:
            return x.reduce_sum(params["axes"])
        if p is lax.cumsum_p:
            if params["reverse"] or params["axis"] != 0 or len(x.logical_shape) != 1:
                raise NotImplementedError(
                    f"Only forward vector cumsum is supported, got shape={x.logical_shape}, {params}"
                )
            return x.cumsum()
        if p is lax.convert_element_type_p:
            dtype = eqn.invars[0].aval.dtype
            if dtype != params["new_dtype"]:
                raise TypeError(f"Unsupported symbolic convert_element_type from {dtype} to {params['new_dtype']}")
            return x
        if p is lax.stop_gradient_p:
            return jax.tree.map(lax.stop_gradient, x)
        if p is lax.neg_p:
            return x.scale(-1.0)
        if p is lax.integer_pow_p:
            if params["y"] != 2:
                raise NotImplementedError(f"Only integer_pow y=2 is supported, got y={params['y']}")
            return x.mul(x, *box)
        if p in (lax.add_p, lax.sub_p, lax.mul_p, lax.div_p):
            shape = eqn.outvars[0].aval.shape
            a = _broadcast(lift(x, ref), shape)
            if p is lax.div_p and not isinstance(ins[1], Symbolic):
                # scale expects [B, D], never a vector aligned with the V axis.
                scale = jnp.broadcast_to(ins[1], shape).reshape(1, a.D)
                return a.scale(1.0 / scale)
            b = _broadcast(lift(ins[1], ref), shape)
            if p is lax.add_p:
                return a.add(b)
            if p is lax.sub_p:
                return a.sub(b)
            if p is lax.mul_p:
                return a.mul(b, *box)
            # TM reciprocal and unary lax.cond branches expect flat state views.
            return a.reshape((a.D,)).div(b.reshape((b.D,)), *box).reshape(shape)
        if p in _UNARY:
            if params.get("accuracy") is not None:
                raise NotImplementedError(f"Unsupported symbolic {p} accuracy={params['accuracy']}")
            f, df, ddf, *interval_rules = _UNARY[p]
            if isinstance(x, QuadPoly):
                return poly_unary(x, f, df, ddf)
            if p is lax.tan_p:
                ddf = lambda t: 2 * jnp.tan(t) / jnp.cos(t)**2
            flat = x.reshape((x.D,))
            return tm_unary_lagrange(flat, f, df, ddf, *box, *interval_rules).reshape(x.logical_shape)
        raise TypeError(f"Unsupported symbolic primitive {p} in analytic RHS for {type(ref).__name__}")

    result, = _walk(prog.jaxpr, prog.consts, (ref,), symbolic)
    if jnp.issubdtype(prog.jaxpr.outvars[0].aval.dtype, jnp.complexfloating):
        raise TypeError("Analytic RHS requires a real array output")
    return lift(result, ref)


def build_rhs_poly_from_prog(prog: ClosedProg, V: int) -> Callable[[QuadPoly, Array, Array], QuadPoly]:
    def eval_poly(x_poly: QuadPoly, step_lo: Array, step_hi: Array) -> QuadPoly:
        if settings.CONFIG["TRUNCATE_TO_AFFINE"]:
            x_poly = QuadPoly(x_poly.c, x_poly.L, jnp.zeros_like(x_poly.Lt), x_poly.out_shape)
        return _eval_rhs(prog, x_poly, ())

    return eval_poly


def build_rhs_tm_from_prog(prog: ClosedProg, V: int) -> Callable[[QuadTM, Array, Array], QuadTM]:
    def eval_tm(x_tm: QuadTM, box_lo: Array, box_hi: Array) -> QuadTM:
        if settings.CONFIG["TRUNCATE_TO_AFFINE"]:
            x_tm = x_tm.truncate_to_affine(box_lo, box_hi)
        return _eval_rhs(prog, x_tm, (box_lo, box_hi))

    return eval_tm


def build_auto_rhs_analytic(f: Callable, D: int, V: int) -> tuple[
    Callable[[QuadPoly, Array, Array], QuadPoly],
    Callable[[QuadTM, Array, Array], QuadTM],
]:
    prog = _trace_prog(f, D)
    return build_rhs_poly_from_prog(prog, V), build_rhs_tm_from_prog(prog, V)
