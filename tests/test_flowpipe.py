import jax.numpy as jnp
import numpy as np
import pytest

from src import settings
from src.symbolic_remainder import init_symbolic_state, symbolic_step_linear
from src.taylor_model import Interval, QuadTM


def test_normalization_preserves_small_and_zero_radii():
    identity = QuadTM.var(3, 1, 2, 1)
    radii = jnp.array([[0.0], [1e-12], [1e-8]], dtype=jnp.float32)
    box = jnp.tile(jnp.array([[0.0, 1.0]], dtype=radii.dtype), (3, 1))
    scale, normalized, _ = symbolic_step_linear(
        identity, identity.scale(radii), init_symbolic_state(3, 1, 1), -box, box
    )
    np.testing.assert_allclose(scale * normalized.P.L[..., 1], radii, atol=0, rtol=1e-6)


@pytest.mark.parametrize("affine", [False, True])
def test_integral_encloses_one_sided_remainders_for_the_whole_step(monkeypatch, affine):
    monkeypatch.setitem(settings.CONFIG, "TRUNCATE_TO_AFFINE", affine)
    rhs = QuadTM.zeros(1, 2, 3)
    rhs.R = Interval(jnp.array([[1., -2.]]), jnp.array([[2., -1.]]))
    integral = rhs.integrate_time(0.25, jnp.array([[0., -1., -1.]]), jnp.array([[0.25, 1., 1.]]))
    np.testing.assert_allclose(integral.R.lo, [[0., -0.5]])
    np.testing.assert_allclose(integral.R.hi, [[0.5, 0.]])


def test_time_dependent_composition_distinguishes_endpoint_and_tube(monkeypatch):
    # t*x with x in [1, 2] and t in [0, 0.25].
    outer = QuadTM.zeros(1, 1, 2)
    outer.P.Lt = outer.P.Lt.at[0, 0, 1].set(1)
    inner = QuadTM.zeros(1, 1, 2)
    inner.R = Interval(jnp.array([[1.]]), jnp.array([[2.]]))
    for endpoint, lower in [(True, 0.25), (False, 0.)]:
        monkeypatch.setitem(settings.CONFIG, "BOUND_TIME_STEP", endpoint)
        result = outer.compose_affine(inner, 0.25)
        np.testing.assert_allclose(result.R.lo, [[lower]])
        np.testing.assert_allclose(result.R.hi, [[0.5]])


def test_affine_truncation_preserves_dependence_on_spatial_variables():
    # At x=1 the product t*x ranges over [0, 1]. Folding this uncertainty
    # into the coefficient of x would fix it to a single value there.
    tm = QuadTM.var(1, 1, 2, 1)
    tm.P.Lt = tm.P.L
    out = tm.truncate_to_affine(jnp.array([[0., -1.]]), jnp.array([[1., 1.]]))
    point = jnp.array([[0., 1.]])
    bounds = out.eval_interval(point, point)
    assert bounds.lo.item() <= 1.0 and bounds.hi.item() >= 2.0
