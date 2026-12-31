from __future__ import annotations
from typing import Callable

import jax
import jax.numpy as jnp

import src.settings as settings
from src.taylor_model import Interval, QuadTM


def _valid(interval: Interval) -> jax.Array:
    return (
        jnp.isfinite(interval.lo)
        & jnp.isfinite(interval.hi)
        & (interval.lo <= interval.hi)
    )


def remainder_picard(
    rhs_tm_fn: Callable,
    new_x0: QuadTM,
    x_tm_seed: QuadTM,
    h: float,
    step_lo,
    step_hi,
    *,
    rounds: int,
    stop_ratio: float = 0.95,
) -> tuple[QuadTM, jax.Array]:
    """Refine only R in P_seed + R, keeping the polynomial fixed.

    For each Picard image Q + S, bound S + (Q - P_seed)(step_box).
    Accept a component only if this entire interval fits its current R.
    Otherwise retain the previous bound. With a valid seed and enclosing
    Taylor arithmetic this preserves containment of the solution.

    The [B, D] boolean mask describes the initial test only. All components
    of a batch row must pass for that coupled step to be certified. A failed
    row is diagnostic only, even if subsequent iterations shrink it.

    Static rounds counts updates. Zero still checks the seed and returns
    it unchanged. stop_ratio is retained for compatibility and is unused.
    """
    if rounds < 0:
        raise ValueError("rounds must be nonnegative")

    seed_poly = x_tm_seed.P
    valid_box = jnp.all(_valid(Interval(step_lo, step_hi)), axis=-1, keepdims=True)
    valid_step = valid_box & jnp.isfinite(h)

    def refine(current: Interval):
        rhs = rhs_tm_fn(QuadTM(seed_poly, current), step_lo, step_hi)
        image = new_x0.add(rhs.integrate_time(h, step_lo, step_hi))
        # Even in affine mode integration can introduce t² and t*x terms.
        difference = image.P.sub(seed_poly)._eval_interval_horner(step_lo, step_hi)
        candidate = image.R.add(difference)
        included = (
            valid_step
            & _valid(current)
            & _valid(candidate)
            & candidate.subseteq_elem(current)
        )
        updated = Interval(
            jnp.where(included, candidate.lo, current.lo),
            jnp.where(included, candidate.hi, current.hi),
            current.out_shape,
        )
        return updated, included

    # Reuse the inclusion test as the first update.
    remainder, initial = refine(x_tm_seed.R)
    if settings.CONFIG["DEBUG_LOG"]:
        jax.debug.print("Initial Picard inclusion: {}", initial.all())
    if rounds == 0:
        return x_tm_seed, initial

    def body(current, _):
        updated, _ = refine(current)
        return updated, None

    if rounds > 1:
        remainder, _ = jax.lax.scan(body, remainder, xs=None, length=rounds - 1)
    return QuadTM(seed_poly, remainder), initial
