import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.utils.box_set import calculate_volume, split_initial_box


def test_partitions_cover_the_input_even_after_cancellation():
    lo = jnp.array([[-1e9], [-1e6]], dtype=jnp.float32)
    hi = jnp.array([[1.0], [0.001]], dtype=jnp.float32)
    left, right = split_initial_box(lo, hi, 3)
    np.testing.assert_array_equal(left[::3], lo)
    np.testing.assert_array_equal(right[2::3], hi)
    np.testing.assert_array_equal(left.reshape(2, 3)[:, 1:], right.reshape(2, 3)[:, :-1])
    with pytest.raises(ValueError, match="partition"):
        split_initial_box(lo, hi, 0)


@pytest.mark.parametrize("mode", ["sum", "prod"])
def test_invalid_boxes_cannot_receive_finite_planning_costs(mode):
    hi = jnp.array([[[1.], [2.]], [[1.], [jnp.nan]], [[1.], [-1.]], [[jnp.inf], [2.]]])
    lo = jnp.zeros_like(hi)
    costs = calculate_volume(lo, hi, mode=mode, keep_batch=True)
    np.testing.assert_array_equal(costs, [1.5, np.inf, np.inf, np.inf])
    union = calculate_volume(lo, hi, mode=mode, keep_batch=True, union_init=True)
    assert jnp.all(jnp.isposinf(union))
    derivative = jax.grad(lambda x: calculate_volume(lo[:1], x, mode=mode))(hi[:1])
    np.testing.assert_allclose(derivative, [[[-1.], [.5]]])
