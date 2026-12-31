import jax
import jax.numpy as jnp
import numpy as np
import pytest

import src.settings as settings
from src.picard import remainder_picard
from src.taylor_model import Interval, QuadTM


def seed_with_radius(model, radius):
    r = jnp.broadcast_to(jnp.asarray(radius, model.P.c.dtype), model.P.c.shape)
    return QuadTM(model.P, Interval(-r, r))


def unit_step(rhs, seed, rounds, **kwargs):
    x0 = QuadTM.zeros(seed.B, seed.D, 2)
    lo = jnp.tile(jnp.array([[0., -1.]]), (seed.B, 1))
    hi = jnp.ones_like(lo)
    return remainder_picard(rhs, x0, seed, 1., lo, hi, rounds=rounds, **kwargs)


def assert_same_poly(result, seed):
    np.testing.assert_array_equal(result.P.c, seed.P.c)
    np.testing.assert_array_equal(result.P.L, seed.P.L)
    np.testing.assert_array_equal(result.P.Lt, seed.P.Lt)


@pytest.mark.parametrize("rounds", [0, 3])
def test_zero_raw_remainder_does_not_imply_inclusion(rounds):
    # x(0) = 0, x' = 1 gives P_image = t and R_image = [0, 0].
    # Relative to P_seed = 0 the image needs [0, 1], outside [-0.5, 0.5].
    seed = seed_with_radius(QuadTM.zeros(1, 1, 2), 0.5)
    result, included = unit_step(
        lambda x, lo, hi: QuadTM.const(1, 1, 2, 1.), seed, rounds
    )
    assert not included.item()
    assert_same_poly(result, seed)
    assert (result.R.lo.item(), result.R.hi.item()) == (-0.5, 0.5)


@pytest.mark.parametrize("rounds", [0, 1, 4])
def test_matching_polynomial_and_rhs_call_count(rounds):
    seed = seed_with_radius(QuadTM.var(1, 1, 2, idx=0), 2.)
    calls = 0

    def rhs(x, lo, hi):
        nonlocal calls
        calls += 1
        return QuadTM.const(1, 1, 2, 1.)

    # Count executions, not JAX traces. Equality is inclusion after round one.
    with jax.disable_jit():
        result, included = unit_step(rhs, seed, rounds, stop_ratio=0.)
    assert calls == max(1, rounds)
    assert included.item()
    assert_same_poly(result, seed)
    radius = 2. if rounds == 0 else 0.
    assert (result.R.lo.item(), result.R.hi.item()) == (-radius, radius)


def test_batched_inclusion_uses_polynomial_and_raw_remainder():
    # x' in 2 + [-0.25, 0.25], seed polynomial t. The relative image
    # is [0, 1] + [-0.25, 0.25], so even radius 1 is insufficient.
    seed = seed_with_radius(QuadTM.var(2, 2, 2, idx=0), [[1., 2.], [1.25, 3.]])
    rhs_model = seed_with_radius(QuadTM.const(2, 2, 2, 2.), 0.25)

    @jax.jit
    def solve(seed):
        return unit_step(lambda x, lo, hi: rhs_model, seed, 3)

    result, included = solve(seed)
    assert included.dtype == jnp.bool_
    np.testing.assert_array_equal(included, [[False, True], [True, True]])
    np.testing.assert_array_equal(included.all(axis=-1), [False, True])
    assert_same_poly(result, seed)
    np.testing.assert_array_equal(result.R.lo[1], [-0.25, -0.25])
    np.testing.assert_array_equal(result.R.hi[1], [1.25, 1.25])


@pytest.mark.parametrize("affine", [False, True])
def test_quadratic_difference_on_step_box(monkeypatch, affine):
    monkeypatch.setitem(settings.CONFIG, "TRUNCATE_TO_AFFINE", affine)
    # x' = y, t in [0, 0.5], y in [-2, 3]. The image t*y needs [-1, 1.5].
    x0 = QuadTM.zeros(1, 1, 2)
    seed = seed_with_radius(x0, 2.)
    result, included = remainder_picard(
        lambda x, lo, hi: QuadTM.var(1, 1, 2, idx=1),
        x0, seed, 0.5, jnp.array([[0., -2.]]), jnp.array([[0.5, 3.]]),
        rounds=2,
    )
    assert included.item()
    assert_same_poly(result, seed)
    assert (result.R.lo.item(), result.R.hi.item()) == (-1., 1.5)


def test_recompute_difference_when_rhs_polynomial_changes():
    seed = seed_with_radius(QuadTM.zeros(1, 1, 2), 4.)

    def rhs(x, lo, hi):
        # Enclose zero as a + [-a, 0]. Integration gives a*t + [-a, 0],
        # so the relative interval is [-a, a] and halves each round.
        a = x.R.hi / 2
        return QuadTM(QuadTM.const(1, 1, 2, a).P, Interval(-a, jnp.zeros_like(a)))

    result, included = unit_step(rhs, seed, 3)
    assert included.item()
    assert_same_poly(result, seed)
    assert (result.R.lo.item(), result.R.hi.item()) == (-0.5, 0.5)


@pytest.mark.parametrize("bad", [2., jnp.inf, jnp.nan])
def test_late_rejection_keeps_last_bound_and_initial_mask(bad):
    seed = seed_with_radius(QuadTM.zeros(1, 1, 2), 1.)

    def rhs(x, lo, hi):
        r = jnp.where(x.R.hi > 0.5, 0.5, bad)
        return QuadTM(x.P, Interval(-r, r))

    result, included = unit_step(rhs, seed, 3)
    assert included.item()
    assert (result.R.lo.item(), result.R.hi.item()) == (-0.5, 0.5)


@pytest.mark.parametrize("radius", [jnp.inf, jnp.nan, -1.])
def test_invalid_seed_cannot_pass(radius):
    seed = seed_with_radius(QuadTM.zeros(1, 1, 2), radius)
    _, included = unit_step(lambda x, lo, hi: QuadTM.zeros(1, 1, 2), seed, 1)
    assert not included.item()


@pytest.mark.parametrize("bad", [jnp.inf, jnp.nan])
def test_nonfinite_initial_image_cannot_pass(bad):
    seed = seed_with_radius(QuadTM.zeros(1, 1, 2), 1.)
    result, included = unit_step(
        lambda x, lo, hi: QuadTM.const(1, 1, 2, bad), seed, 2
    )
    assert not included.item()
    assert (result.R.lo.item(), result.R.hi.item()) == (-1., 1.)


@pytest.mark.parametrize("rounds", [0, 3])
def test_jitted_gradient_through_fixed_rounds(rounds):
    # x' = x/2, x(0) = 0. Each update halves the seed radius.
    def upper(radius):
        seed = seed_with_radius(QuadTM.zeros(1, 1, 2), radius)
        result, _ = unit_step(lambda x, lo, hi: x.scale(0.5), seed, rounds)
        return result.R.hi[0, 0]

    value, derivative = jax.jit(jax.value_and_grad(upper))(2.)
    assert value == 2. * 0.5**rounds
    assert derivative == 0.5**rounds
