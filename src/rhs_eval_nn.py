from __future__ import annotations
from typing import Callable

import jax
import jax.numpy as jnp

from src.taylor_model import Interval, QuadPoly, QuadTM
from src.crown_wrapper import affine_crown, crown

Array = jax.Array


def build_nn_rhs_poly_aff(f: Callable, D: int, V: int):
    crown_nn = crown(f, in_len=V, out_len=D)

    def eval_poly(x_poly: QuadPoly, box_lo: Array, box_hi: Array) -> QuadPoly:
        p = x_poly.truncate_to_affine(box_lo, box_hi)
        slope, center, _ = affine_crown(crown_nn, box_lo, box_hi, p.L, p.c, p.c.dtype)
        return QuadPoly(center, slope, jnp.zeros_like(slope))

    return eval_poly


def build_nn_rhs_tm_aff(f: Callable, D: int, V: int):
    crown_nn = crown(f, in_len=V, out_len=D, enable_r=True)

    def eval_tm(x_tm: QuadTM, box_lo: Array, box_hi: Array) -> QuadTM:
        tm = x_tm.truncate_to_affine(box_lo, box_hi)
        slope, center, radius = affine_crown(
            crown_nn, box_lo, box_hi, tm.P.L, tm.P.c, tm.P.c.dtype, tm.R
        )
        return QuadTM(QuadPoly(center, slope, jnp.zeros_like(slope)), Interval(-radius, radius))

    return eval_tm


# Older entry points used only the lower CROWN slope for both bounds.
# Keep their signatures while handling nonparallel bounds consistently.
build_nn_rhs_poly = build_nn_rhs_poly_aff
build_nn_rhs_tm = build_nn_rhs_tm_aff


def build_auto_rhs_nn(f: Callable, D: int, V: int) -> tuple[
    Callable[[QuadPoly, Array, Array], QuadPoly],
    Callable[[QuadTM, Array, Array], QuadTM],
]:
    return build_nn_rhs_poly_aff(f, D, V), build_nn_rhs_tm_aff(f, D, V)
