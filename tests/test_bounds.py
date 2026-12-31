import math

import jax
import jax.numpy as jnp
import numpy as np

from src import interval as iv, settings
from src.interval import Interval
from src.polynomial import QuadPoly
from src.taylor_model import QuadTM, _tm_unary_lagrange1, _tm_unary_lagrange2


def test_derivative_intervals():
    x = jnp.array([[0., math.pi / 4, -0.3]])
    t, u = jnp.tan(x), jnp.tanh(x)
    for bound, expected in (
        (iv.iv_tan_fpp, 2*t*(1+t**2)),
        (iv.iv_tan_fppp, 2 + 8*t**2 + 6*t**4),
        (iv.iv_tanh_fpp, -2*u*(1-u**2)),
        (iv.iv_tanh_fppp, -2 + 8*u**2 - 6*u**4),
    ):
        point = bound(Interval(x, x))
        np.testing.assert_allclose([point.lo, point.hi], [expected, expected], atol=2e-6)

    positive = Interval(jnp.array([[1.]]), jnp.array([[4.]]))
    for bound, lo, hi in (
        (iv.iv_sqrt_fpp, -1/4, -1/32),
        (iv.iv_sqrt_fppp, 3/256, 3/8),
        (iv.iv_log_fpp, -1, -1/16),
        (iv.iv_log_fppp, 1/32, 2),
    ):
        result = bound(positive)
        np.testing.assert_allclose([result.lo.item(), result.hi.item()], [lo, hi])


def test_jit_domains():
    @jax.jit
    def bounds(x):
        return (x.recip(), Interval.zeros_like(x.lo).div(x), iv.iv_log(x),
                iv.iv_sqrt(x), iv.iv_pow_scalar(x, -0.5), iv.iv_log_fppp(x),
                iv.iv_tan(x), iv.iv_tan_fpp(x), iv.iv_tan_fppp(x))

    x = Interval(jnp.array([[-2., -1., 0., 0.25, 1.5]]),
                 jnp.array([[-1.8, 0.1, 1., 1., 1.6]]))
    nonpositive = [0, 1, 2]
    invalid_lanes = [[1, 2], [1, 2], nonpositive, [0, 1], nonpositive, nonpositive] + [[4]]*3
    for result, invalid in zip(bounds(x), invalid_lanes, strict=True):
        mask = np.isin(np.arange(5), invalid)[None, :]
        np.testing.assert_array_equal(jnp.isneginf(result.lo), mask)
        np.testing.assert_array_equal(jnp.isposinf(result.hi), mask)
        assert jnp.all(result.lo <= result.hi)

    poles = jnp.array([[-math.pi/2, math.pi/2, 3*math.pi/2]])
    assert jnp.isinf(jax.jit(iv.iv_tan)(Interval(poles, poles)).width()).all()


def check_residual(a, out, fn, lo, hi):
    # Evaluate the restricted polynomial directly, independently of interval code.
    def evaluate(p, z):
        return np.asarray(p.c) + np.sum((np.asarray(p.L) + z[..., :1]*np.asarray(p.Lt))*z, axis=-1)

    mesh = np.array(np.meshgrid(*([np.linspace(0, 1, 5)]*a.V))).reshape(a.V, -1).T
    z = np.asarray(lo)[None, :, None, :] + mesh[:, None, None, :]*np.asarray(hi - lo)[None, :, None, :]
    for r in (a.R.lo, a.R.midpoint(), a.R.hi):
        residual = fn(evaluate(a.P, z) + np.asarray(r)) - evaluate(out.P, z)
        assert np.all(residual >= np.asarray(out.R.lo) - 2e-6)
        assert np.all(residual <= np.asarray(out.R.hi) + 2e-6)
    assert jnp.all(jnp.isfinite(out.R.width()))


def test_signed_residual_and_affine():
    lo, hi = jnp.array([[0., -1.], [0.6, -0.4]]), jnp.ones((2, 2))
    p = QuadPoly(jnp.array([[0.], [0.4]]), jnp.array([[[0.2, 0.]], [[0.3, -0.2]]]),
                 jnp.array([[[-0.1, 0.]], [[-0.12, 0.15]]]))
    a = QuadTM(p, Interval.unit(2, 1).scale(0.01))
    for order in (_tm_unary_lagrange1, _tm_unary_lagrange2):
        def apply(x):
            return order(x, jnp.exp, jnp.exp, jnp.exp, lo, hi, iv.iv_exp, iv.iv_exp, iv.iv_exp)
        out = jax.jit(apply)(a)
        check_residual(a, out, np.exp, lo, hi)
        if order is _tm_unary_lagrange2:
            # t=1, r=-.01 used to give a residual below the reported lower bound.
            np.testing.assert_allclose(out.P.Lt[0, 0, 0], -0.08, atol=1e-7)
            assert out.R.width()[0, 0] < 0.06
        else:
            assert jnp.all(out.P.Lt == 0)


def test_one_sided_and_constant():
    lo, hi = jnp.array([[0.9]]), jnp.array([[1.]])

    @jax.jit
    def apply(x):
        return _tm_unary_lagrange2(x, jnp.log, lambda c: 1/c, lambda c: -1/c**2,
                                   lo, hi, iv.iv_log, iv.iv_log_fpp, iv.iv_log_fppp)

    a = QuadTM.var(1, 1, 1, 0)
    a.P.c = jnp.ones((1, 1))
    check_residual(a, apply(a), np.log, lo, hi)
    constant = QuadTM.const(1, 1, 1, 2.)
    constant.R = Interval.unit(1, 1).scale(0.1)
    check_residual(constant, apply(constant), np.log, lo, hi)
    constant = QuadTM.const(1, 1, 1, 1e-9)
    constant.R = Interval.unit(1, 1).scale(2e-9)
    out = apply(constant)
    assert jnp.isneginf(out.R.lo).all() and jnp.isposinf(out.R.hi).all()


def test_reciprocal_and_division(monkeypatch):
    lo, hi = jnp.array([[0., -1.]]), jnp.ones((1, 2))
    a = QuadTM.var(1, 1, 2, 0).scale(0.2)
    a.P.c = jnp.array([[2.]])
    for affine in (True, False):
        monkeypatch.setitem(settings.CONFIG, "TRUNCATE_TO_AFFINE", affine)
        def apply(x):
            return x.recip(lo, hi), QuadTM.zeros(1, 1, 2).div(x, lo, hi)
        compiled = jax.jit(apply)
        check_residual(a, compiled(a)[0], np.reciprocal, lo, hi)
        for out in compiled(QuadTM.var(1, 1, 2, 1)):
            assert jnp.isneginf(out.R.lo).all() and jnp.isposinf(out.R.hi).all()


def test_jit_tangent_residual_and_gradient():
    lo, hi = jnp.array([[0., -1.]]), jnp.ones((1, 2))
    a = QuadTM.var(1, 1, 2, 0).scale(0.1)
    a.P.c = jnp.array([[0.7]])

    def apply(x):
        return _tm_unary_lagrange2(
            x, jnp.tan, lambda c: 1/jnp.cos(c)**2, lambda c: 2*jnp.tan(c)/jnp.cos(c)**2,
            lo, hi, iv.iv_tan, iv.iv_tan_fpp, iv.iv_tan_fppp,
        )

    check_residual(a, jax.jit(apply)(a), np.tan, lo, hi)
    grads = jax.jit(jax.grad(lambda x: apply(x).R.width().sum()))(a)
    assert all(jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(grads))
    a.P.c = jnp.array([[1.5]])
    assert jnp.isinf(jax.jit(apply)(a).R.width()).all()
