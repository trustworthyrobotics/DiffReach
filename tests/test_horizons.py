from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.reachability import CT_Ctl_Reach, CT_Plan_Reach, DT_Ctl_Reach, DT_Plan_Reach
from src.reachability_baseline import CT_Dyn_Reach_immrax, DT_Plan_Reach_CROWN
from src.systems import CT_Ctl_Sys, CT_Plan_Sys, DT_Ctl_Sys, DT_Plan_Sys
from src.utils.load import load_nn_dynamics


def ct_rhs(z):
    return jnp.stack([z[1], jnp.zeros_like(z[1])])


def dt_rhs(z):
    return jnp.stack([z[0] + z[1], z[1]])


def controller(state_reference):
    return state_reference[1:]


def assert_bounds(expected, lower, upper, step_size):
    if step_size == 1:
        np.testing.assert_allclose(lower, expected, atol=1e-5)
        np.testing.assert_allclose(upper, expected, atol=1e-5)
    else:
        assert np.all(lower <= expected + 1e-5)
        assert np.all(upper >= expected - 1e-5)


@pytest.mark.parametrize(
    "reach_class,rhs,step_size", [(CT_Ctl_Reach, ct_rhs, 0.25), (DT_Ctl_Reach, dt_rhs, 1)]
)
def test_control_horizon(reach_class, rhs, step_size):
    system = reach_class(
        rhs, 1, 1, nn_dyn=False, controller=controller,
        n_steps_per_control=2, step_size=step_size, reference_dim=1,
    )
    z0 = jnp.array([0.0, 0.0])
    reference = jnp.array([[1.0], [3.0]])
    expected = step_size * np.array([0, 1, 2, 5, 8])
    simulate = jax.jit(system.simulate, static_argnames=("n_total_steps", "n_samples", "sampler"))
    times, trajs = simulate(z0, z0, 4, n_samples=2, sampler="grid", reference_seq=reference)
    np.testing.assert_array_equal(times, step_size * np.arange(5))
    assert trajs.shape == (2, 5, 2)
    np.testing.assert_allclose(trajs[..., 0], np.broadcast_to(expected, (2, 5)))

    boxes = jnp.array([[0.0, 0.0], [10.0, 0.0]])
    verify = jax.jit(system.verify, static_argnames=("n_total_steps",))
    for references, second in [(reference, expected), (jnp.stack([reference, -reference]), -expected)]:
        steps, lower, upper, _, _ = verify(boxes, boxes, 4, references)
        np.testing.assert_array_equal(steps, times)
        assert lower.shape == upper.shape == (2, 5, 2)
        assert_bounds(np.stack([expected, 10 + second]), lower[..., 0], upper[..., 0], step_size)

    _, defaults = simulate(z0, z0, 4, n_samples=1)
    np.testing.assert_array_equal(defaults, 0.0)
    with pytest.raises(ValueError, match="reference_seq.*shape"):
        system.simulate(z0, z0, 4, n_samples=1, reference_seq=reference[:1])
    with pytest.raises(ValueError, match="reference_seq.*shape"):
        system.verify(boxes, boxes, 4, reference[None, ...])


@pytest.mark.parametrize(
    "reach_class,rhs,step_size",
    [(CT_Plan_Reach, ct_rhs, 0.25), (DT_Plan_Reach, dt_rhs, 1), (DT_Plan_Reach_CROWN, dt_rhs, 1)],
)
def test_plan_horizon(reach_class, rhs, step_size):
    system = reach_class(
        rhs, 1, 1, nn_dyn=False, n_steps_per_plan=2, step_size=step_size,
    )
    z0 = jnp.array([0.0, 0.0])
    actions = jnp.array([[[1.0], [3.0]], [[2.0], [-1.0]]])
    expected = step_size * np.array([[0, 1, 2, 5, 8], [0, 2, 4, 3, 2]])
    simulate = jax.jit(system.simulate, static_argnames=("n_total_steps", "n_samples"))
    times, trajs = simulate(z0, z0, 4, actions, n_samples=2)
    np.testing.assert_array_equal(times, step_size * np.arange(5))
    assert trajs.shape == (2, 2, 5, 2)
    np.testing.assert_allclose(trajs[..., 0], np.broadcast_to(expected, (2, 2, 5)))

    boxes = jnp.array([[0.0, 0.0], [10.0, 0.0]])
    verify = jax.jit(system.verify, static_argnames=("n_total_steps",))
    for plans, second in [(actions, expected), (jnp.stack([actions, -actions]), -expected)]:
        steps, lower, upper, _, _ = verify(boxes, boxes, 4, plans)
        np.testing.assert_array_equal(steps, times)
        assert lower.shape == upper.shape == (2, 2, 5, 2)
        assert_bounds(np.stack([expected, 10 + second]), lower[..., 0], upper[..., 0], step_size)

    with pytest.raises(ValueError, match="n_total_steps.*divisible.*n_steps_per_plan"):
        system.verify(boxes, boxes, 5, actions)
    for invalid in (actions[:, :1], actions[:0]):
        with pytest.raises(ValueError, match="action_seq.*shape"):
            system.simulate(z0, z0, 4, invalid, n_samples=1)
        with pytest.raises(ValueError, match="action_seq.*shape"):
            system.verify(boxes, boxes, 4, invalid)
    with pytest.raises(ValueError, match="action_seq.*shape"):
        system.verify(boxes, boxes, 4, actions[None, ...])


@pytest.mark.parametrize("box_dtype", [jnp.float32, jnp.float64])
def test_crown_onnx_plan_with_x64(box_dtype):
    model = Path(__file__).resolve().parents[1] / "models/dynamics/dt_plan/test.onnx"
    with jax.enable_x64():
        rhs = load_nn_dynamics(str(model), 2, 2, discrete=True)
        system = DT_Plan_Reach_CROWN(rhs, 2, 2, nn_dyn=True, n_steps_per_plan=1, step_size=1)
        lo = jnp.array([-0.4, -0.4, 0.0, 0.0], dtype=box_dtype)
        hi = jnp.array([-0.3, -0.3, 0.0, 0.0], dtype=box_dtype)
        actions = jnp.zeros((1, 1, 2), dtype=jnp.float64)

        verify = jax.jit(system.verify, static_argnames=("n_total_steps",))
        times, lower, upper, _, _ = verify(lo[None, :], hi[None, :], 1, actions)
        simulate = jax.jit(system.simulate, static_argnames=("n_total_steps", "n_samples"))
        sim_times, samples = simulate(
            lo.astype(jnp.float64), hi.astype(jnp.float64), 1, actions, n_samples=4
        )

        np.testing.assert_array_equal(times, sim_times)
        assert lower.shape == upper.shape == (1, 1, 2, 4)
        assert samples.shape == (4, 1, 2, 4)
        assert (np.ptp(samples[:, 0, 0, :2], axis=0) > 0).all()
        assert lower.dtype == upper.dtype == jnp.float64
        np.testing.assert_array_equal(lower[0, 0, 0], lo)
        np.testing.assert_array_equal(upper[0, 0, 0], hi)
        assert np.isfinite(lower).all() and np.isfinite(upper).all()
        assert (lower <= upper).all()
        assert (upper[0, 0, 1, :2] > lower[0, 0, 1, :2]).all()
        assert (lower[0] <= samples + 1e-12).all()
        assert (samples <= upper[0] + 1e-12).all()


@pytest.mark.parametrize(
    "control_sim,control_reach,plan_sim,plan_reach,rhs,step_size", [
        (CT_Ctl_Sys, CT_Ctl_Reach, CT_Plan_Sys, CT_Plan_Reach, ct_rhs, 0.25),
        (DT_Ctl_Sys, DT_Ctl_Reach, DT_Plan_Sys, DT_Plan_Reach, dt_rhs, 1),
    ]
)
def test_invalid_horizons(control_sim, control_reach, plan_sim, plan_reach, rhs, step_size):
    control = dict(rhs=rhs, state_dim=1, action_dim=1, step_size=step_size, controller=controller)
    plan = dict(rhs=rhs, state_dim=1, action_dim=1, step_size=step_size)
    for bad in (0, -1, 1.5, 2.0, True):
        with pytest.raises(ValueError, match="n_steps_per_control.*positive integer"):
            control_sim(**control, n_steps_per_control=bad)
        with pytest.raises(ValueError, match="n_steps_per_plan.*positive integer"):
            plan_sim(**plan, n_steps_per_plan=bad)

    systems = [
        (control_reach(**control, nn_dyn=False, n_steps_per_control=2), {}),
        (plan_reach(**plan, nn_dyn=False, n_steps_per_plan=2), {"action_seq": jnp.zeros((1, 1, 1))}),
    ]
    z0 = jnp.zeros(2)
    for system, sequence in systems:
        for bad, reason in [(0, "positive integer"), (-2, "positive integer"),
                            (2.5, "positive integer"), (True, "positive integer"),
                            (1, "divisible"), (3, "divisible")]:
            with pytest.raises(ValueError, match=f"n_total_steps.*{reason}"):
                system.simulate(z0, z0, bad, n_samples=1, **sequence)
            with pytest.raises(ValueError, match=f"n_total_steps.*{reason}"):
                system.verify(z0[None, :], z0[None, :], bad, **sequence)


def test_immrax_uses_requested_time_grid():
    system = CT_Dyn_Reach_immrax(lambda x: 0 * x + 1, 1, nn_dyn=False, step_size=0.1)
    boxes = jnp.zeros((1, 1))
    times, lower, upper, _, _ = jax.jit(system.verify, static_argnames=("n_total_steps",))(boxes, boxes, 8)
    np.testing.assert_allclose(times, 0.1 * np.arange(9), atol=1e-7)
    assert lower.shape == upper.shape == (1, 9, 1)
    np.testing.assert_allclose(lower[0, :, 0], times, atol=1e-6)
    np.testing.assert_allclose(upper[0, :, 0], times, atol=1e-6)


def test_cli_horizon_and_ct_plan_settings(monkeypatch, tmp_path):
    import run_dyn
    from run_ctl import Launcher_CtlSys
    from run_plan import Launcher_PlanSys

    monkeypatch.setattr(run_dyn, "load_analytic_dynamics", lambda *args: ct_rhs)
    cfg = dict(
        state_dim=1, action_dim=1, variable_names=["x", "u"], dynamics="unused",
        initial_set=[[0.0, 0.0], [0.0, 0.0]], output_dir=str(tmp_path),
        n_total_steps=3, n_steps_per_plan=2, n_steps_per_control=2,
        controller="unused", step_size=0.25, sim_n_samples=1,
    )
    with pytest.raises(ValueError, match="divisible.*n_steps_per_control"):
        Launcher_CtlSys(cfg, ver=False)
    with pytest.raises(ValueError, match="divisible.*n_steps_per_plan"):
        Launcher_PlanSys(cfg, ver=False)
    with pytest.raises(ValueError, match="n_total_steps.*positive integer"):
        Launcher_PlanSys(dict(cfg, n_total_steps=4.5), ver=False)
    with pytest.raises(ValueError, match="step_size=1"):
        Launcher_PlanSys(dict(cfg, discrete=True, step_size=1.5), ver=False)
    with pytest.raises(ValueError, match="action_seq shape"):
        Launcher_PlanSys(dict(cfg, n_total_steps=4, action_seq=[[1.0]]), ver=False)

    launcher = Launcher_PlanSys(dict(
        cfg, n_total_steps=4, action_seq=[[1.0], [3.0]],
        init_remainder=[0.02, 0.0], frr_rounds=7, frr_stop_ratio=0.8,
    ))
    np.testing.assert_allclose(launcher.system.dyn_reach.init_remainder, [0.02, 0.0])
    assert launcher.system.dyn_reach.frr_rounds == 7
    assert launcher.system.dyn_reach.frr_stop_ratio == 0.8
    launcher._simulate()
    launcher._verify()
    np.testing.assert_array_equal(launcher.ts, 0.25 * np.arange(5))
    assert launcher.trajs.shape == launcher.lowers.shape == launcher.uppers.shape == (1, 5, 2)
