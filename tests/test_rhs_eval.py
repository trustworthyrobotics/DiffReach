import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from models.dynamics.ct_ctl.cartpole import dynamics as cartpole
from models.dynamics.ct_dyn.quadrotor import dynamics as quadrotor
from models.dynamics.ct_dyn.van_der_pol import dynamics as van_der_pol
from src import settings
from src.interval import Interval
from src.polynomial import QuadPoly
from src.rhs_eval import build_auto_rhs_analytic
from src.taylor_model import QuadTM


def evaluate(f, tm):
    poly_fn, tm_fn = build_auto_rhs_analytic(f, tm.D, tm.V)
    box = jnp.full((tm.B, tm.V), 0.1)
    return poly_fn(tm.P, -box, box), tm_fn(tm, -box, box)


def matrix_rhs(x):
    m = x.reshape(2, 3)
    col = m[:, :1]
    row = jnp.array([1., -2., 3.])
    return jnp.stack([jnp.sin(col / row).sum(0), (row / (m + col)).sum(0)])


@pytest.mark.parametrize("f,d", [
    (van_der_pol, 2), (cartpole, 5), (quadrotor, 12), (matrix_rhs, 6),
    (lambda x: 3., 2), (lambda x: jnp.ones((2, 3)), 2),
])
def test_points(f, d):
    c = jnp.linspace(0.1, 0.6, 2*d).reshape(2, d)
    tm = QuadTM.zeros(2, d, d+1)
    tm.P.c = c
    poly, result = evaluate(f, tm)
    expected = jnp.stack([jnp.asarray(f(row)) for row in c])
    for p in (poly, result.P):
        assert p.logical_shape == (expected.shape[1:] or (1,))
        np.testing.assert_allclose(p.c, expected.reshape(2, -1), rtol=2e-5, atol=1e-6)
        np.testing.assert_array_equal(p.L, 0)
        np.testing.assert_array_equal(p.Lt, 0)
    np.testing.assert_array_equal(result.R.lo, 0)
    np.testing.assert_array_equal(result.R.hi, 0)


def test_nested_jit_closed_constants_and_multiple_results():
    weights = jnp.array([1., 3., 2.])

    @jax.jit
    def inner(x, offset):
        values, indices = lax.top_k(weights, 3)
        return jnp.cumsum(x + values), x * offset, indices

    def rhs(x):
        a, b, indices = inner(x, x[0])
        return a - b + indices

    traces = []

    def counted(x):
        traces.append(None)
        return rhs(x)

    poly_fn, tm_fn = build_auto_rhs_analytic(counted, 3, 4)
    c = jnp.array([0.1, 0.2, 0.3])
    expected = jax.value_and_grad(lambda x: rhs(x).sum())(c)
    box = jnp.zeros((1, 4))
    for fn in (poly_fn, tm_fn):
        def loss(c):
            p = QuadPoly.to_poly_like(c, QuadPoly.zeros(1, 3, 4))
            if fn is poly_fn:
                return fn(p, box, box).c.sum()
            return fn(QuadTM.from_poly(p), box, box).P.c.sum()

        actual = jax.jit(jax.value_and_grad(loss))(c)
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got, want, rtol=1e-6)
    assert len(traces) == 1


def test_cartpole_linear_coefficients_match_jacobian():
    c = jnp.linspace(0.1, 0.5, 5)
    linear = jnp.eye(5, 6, k=1)[None]
    p = QuadPoly(c[None], linear, jnp.zeros_like(linear))
    poly, tm = evaluate(cartpole, QuadTM.from_poly(p))
    expected = jax.jacfwd(cartpole)(c)
    for out in (poly, tm.P):
        np.testing.assert_allclose(out.L[0, :, 1:], expected, rtol=2e-6)


def test_strided_slice_and_division_keep_state_and_coefficient_axes_separate():
    coeff = jnp.arange(60.).reshape(2, 5, 6)
    p = QuadPoly(coeff[..., 0], coeff, coeff + 1)
    tm = QuadTM(p, Interval(-p.c, p.c + 1))
    divisor = jnp.array([-1., 2., -4.])
    poly, result = evaluate(lambda x: lax.slice(x, (0,), (5,), (2,)) / divisor, tm)
    for out in (poly, result.P):
        np.testing.assert_allclose(out.c, p.c[:, ::2] / divisor)
        np.testing.assert_allclose(out.L, p.L[:, ::2] / divisor[:, None])
        np.testing.assert_allclose(out.Lt, p.Lt[:, ::2] / divisor[:, None])
    a, b = tm.R.lo[:, ::2] / divisor, tm.R.hi[:, ::2] / divisor
    np.testing.assert_allclose(result.R.lo, jnp.minimum(a, b))
    np.testing.assert_allclose(result.R.hi, jnp.maximum(a, b))


@pytest.mark.parametrize("affine", [False, True])
def test_square_matches_domain_product(monkeypatch, affine):
    monkeypatch.setitem(settings.CONFIG, "TRUNCATE_TO_AFFINE", affine)
    p = QuadPoly(jnp.ones((1, 2)), jnp.ones((1, 2, 3)), jnp.full((1, 2, 3), 0.5))
    tm = QuadTM(p, Interval(-p.c, 2*p.c))
    box = jnp.full((1, 3), 0.1)
    actual = evaluate(jax.jit(lambda x: x**2), tm)
    if affine:
        p = QuadPoly(p.c, p.L, jnp.zeros_like(p.Lt))
        tm = tm.truncate_to_affine(-box, box)
    expected = p.mul(p), tm.mul(tm, -box, box)
    jax.tree.map(np.testing.assert_allclose, actual, expected)


@pytest.mark.parametrize("rhs", [lambda x: (), lambda x: (x, x), lambda x: [x]])
def test_requires_one_array(rhs):
    with pytest.raises(ValueError, match="exactly one array"):
        build_auto_rhs_analytic(rhs, 4, 5)


@pytest.mark.parametrize("rhs, message", [
    (jax.jit(lambda x: jnp.abs(x)), "abs"),
    (lambda x: x**3, "integer_pow"),
    (lambda x: x.astype(jnp.int32), "convert_element_type"),
    (lambda x: lax.reshape(x.reshape(2, 2), (4,), (1, 0)), "dimensions"),
    (lambda x: lax.cumsum(x, reverse=True), "cumsum"),
    (lambda x: jnp.cumsum(x.reshape(2, 2), axis=0), "cumsum"),
])
def test_unsupported_symbolic_forms(rhs, message):
    tm = QuadTM.zeros(1, 4, 5)
    for fn, x in zip(build_auto_rhs_analytic(rhs, 4, 5), (tm.P, tm)):
        with pytest.raises((TypeError, NotImplementedError), match=message):
            fn(x, None, None)
