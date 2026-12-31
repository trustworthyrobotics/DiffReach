import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.crown_wrapper import CROWNResult, crown
from src.reachability import build_linear_tm, impose_control_w_crown
from src.rhs_eval_nn import build_auto_rhs_nn, build_nn_rhs_poly, build_nn_rhs_tm
from src.taylor_model import Interval


@pytest.mark.parametrize("with_reference", [True, False])
@jax.enable_x64(True)
def test_controller_state_remainder(with_reference):
    tm = build_linear_tm(jnp.array([[1., 2., 99.]]), jnp.ones((1, 3)))
    tm.R = Interval(jnp.array([[-1., -.25, 0.]], dtype=jnp.float32),
                    jnp.array([[2., .5, 0.]], dtype=jnp.float32))
    hi = jnp.array([[0., 1., 1., 1.]], dtype=jnp.float32)
    ref = jnp.array([[3.]], dtype=hi.dtype) if with_reference else None
    weights = jnp.array([[8., -2., 1.]]) if with_reference else jnp.array([[8., -2.]])
    bound = crown(lambda x: weights @ x, 4, 1, enable_r=True)

    def apply(seed, reference):
        return impose_control_w_crown(seed, bound, -hi, hi, 2, 1, reference)

    for run in (apply, jax.jit(apply)):
        out = run(tm, ref)
        # At z=0, 8*R0 - 2*R1 ranges from -9 to 16.5.
        offset = 7. if with_reference else 4.
        np.testing.assert_allclose(out.P.c[0, 2] + out.R.lo[0, 2], offset - 9.)
        np.testing.assert_allclose(out.P.c[0, 2] + out.R.hi[0, 2], offset + 16.5)
        np.testing.assert_allclose(out.P.L[0, 2], [0., 8., -2., 0.])
        assert out.P.c.dtype == hi.dtype
        assert tm.P.c[0, 2] == 99. and tm.R.hi[0, 2] == 0.

    if with_reference:
        grad = jax.jit(jax.grad(lambda r: apply(tm, r).P.c[0, 2]))
        np.testing.assert_allclose(grad(ref), [[1.]])


@jax.enable_x64(True)
def test_relu_dynamics_enclose_samples():
    tm = build_linear_tm(jnp.array([[0.], [2.]]), jnp.ones((2, 1)), dtype=jnp.float64)
    tm.R = Interval(jnp.full((2, 1), -.25), jnp.full((2, 1), .5))
    hi = jnp.array([[0., 1.], [0., 1.]])
    poly, model = build_auto_rhs_nn(jax.nn.relu, D=1, V=2)
    out = jax.jit(model)(tm, -hi, hi)
    # Second batch stays in the active region.
    np.testing.assert_allclose(poly(tm.P, -hi, hi).L[1], tm.P.L[1])
    z = jnp.linspace(-1., 1., 17)
    center = out.P.c + out.P.L[:, :, 1] * z
    assert jnp.all(center + out.R.lo <= jax.nn.relu(tm.P.c + z + tm.R.lo) + 1e-10)
    assert jnp.all(center + out.R.hi >= jax.nn.relu(tm.P.c + z + tm.R.hi) - 1e-10)

    # The active ReLU has equal slopes, so its upper endpoint moves with x.
    def upper(c):
        seed = build_linear_tm(c, jnp.ones_like(c), dtype=c.dtype)
        seed.R = tm.R
        result = model(seed, -hi, hi)
        return (result.P.c + result.R.hi)[1, 0]

    np.testing.assert_allclose(jax.jit(jax.grad(upper))(tm.P.c), [[0.], [1.]])


@jax.enable_x64(True)
def test_unequal_slopes(monkeypatch):
    # On z in [1,3], r in [-.5,.25], 0 <= f = 2*z - 3*r.
    # Reusing the lower slope with both zero offsets would return [0,0].
    def bounds(box, weight, coeff):
        upper = jnp.zeros_like(box.lo).at[1].set(2.)
        if box.lo.size > weight.shape[1]:
            upper = upper.at[weight.shape[1]].set(-3.)
        zero = jnp.zeros(1)
        return CROWNResult(jnp.zeros_like(upper[None]), upper[None], zero, zero)

    monkeypatch.setattr("src.rhs_eval_nn.crown", lambda *args, **kwargs: bounds)
    poly, model = build_auto_rhs_nn(lambda x: x, D=1, V=2)
    tm = build_linear_tm(jnp.zeros((1, 1)), jnp.ones((1, 1)), dtype=jnp.float64)
    tm.R = Interval(jnp.array([[-.5]]), jnp.array([[.25]]))
    lo, hi = jnp.array([[0., 1.]]), jnp.array([[0., 3.]])
    np.testing.assert_allclose(poly(tm.P, lo, hi).L[0, 0], [0., 1.])
    out = jax.jit(model)(tm, lo, hi)
    seed = build_linear_tm(jnp.zeros((1, 2)), jnp.ones((1, 2)), dtype=jnp.float64)
    seed.R = Interval(jnp.array([[-.5, 0.]]), jnp.array([[.25, 0.]]))
    ctl = impose_control_w_crown(
        seed, bounds, jnp.array([[0., 1., 0.]]), jnp.array([[0., 3., 0.]]), 1, 1
    )
    direct = build_nn_rhs_tm(lambda x: x, D=1, V=2)(tm, lo, hi)
    direct_poly = build_nn_rhs_poly(lambda x: x, D=1, V=2)(tm.P, lo, hi)
    np.testing.assert_allclose(direct_poly.L[0, 0], [0., 1.])
    for result in (out, ctl, direct):
        z = jnp.array([1., 3.])
        center = result.P.c[0, -1] + result.P.L[0, -1, 1] * z
        assert jnp.all(center + result.R.lo[0, -1] <= 0.)
        np.testing.assert_allclose(center + result.R.hi[0, -1], [5.5, 7.5])
