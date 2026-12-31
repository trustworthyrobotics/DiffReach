
from __future__ import annotations
from typing import Callable, Tuple, Optional

import jax
import jax.numpy as jnp

import src.settings as settings
import jax_verify as jv

from src.systems import (
    CT_Dyn_Sys, CT_Ctl_Sys, DT_Plan_Sys,
    _horizon_intervals, _make_tgrid, _normalize_action_seq, _positive_step_count,
)
from src.reachability import DT_Dyn_Reach

Array = jax.Array
from diffrax import Dopri5, Euler, ODETerm, SaveAt, StepTo, diffeqsolve
import immrax as irx

class DT_Plan_Reach_CROWN(DT_Plan_Sys):
    """Bound discrete-time trajectories under open-loop plans using CROWN."""

    def __init__(self,
                 rhs: Callable[[Array], Array],
                 state_dim: int,
                 action_dim: int,
                 nn_dyn: bool,   
                 n_steps_per_plan: int,
                 step_size: int,
                 sr_window_size: int = 100,
                 config: dict = None,
                 *args, **kwargs
                 ):
        assert step_size == 1, "For DT_Plan_Reach, step_size must be 1."
        super().__init__(rhs=rhs,
                         state_dim=state_dim,
                         action_dim=action_dim,
                         n_steps_per_plan=n_steps_per_plan,
                         step_size=step_size)
        self.nn_dyn = nn_dyn

        if config is not None:
            settings.update_config(config)

        self.Ds = int(self.state_dim)
        self.Da = int(self.action_dim)
        self.D  = self.Ds + self.Da
        self.V  = self.D + 1
        self.dyn_reach = DT_Dyn_Reach(
            rhs=self.rhs,
            state_dim=self.D,
            nn_dyn=self.nn_dyn,
            step_size=self.step_size,
            sr_window_size=sr_window_size,
        )

    def make_plan(self, act_seq):
        # act_seq: (n_plan_steps, n_partition*n_plan, action_dim)
        def plan_fixed_action(z):
            # CROWN traces the unrolled dynamics as a single graph.
            states = [z]
            for action in act_seq:
                z = jnp.concatenate([z[:, :self.Ds], action], axis=-1)
                for _ in range(self.n_steps_per_plan):
                    z = jax.vmap(self.rhs)(z)
                    states.append(z)
            return jnp.stack(states)
        return plan_fixed_action

    def verify(self, Z0_lo: Array, Z0_hi: Array, n_total_steps: int, action_seq: Array):
        n_plan_steps = _horizon_intervals(
            n_total_steps, self.n_steps_per_plan, "n_steps_per_plan"
        )
        # JAX Verify uses default-dtype zeros for affine VJPs. Widen the
        # box to that precision when needed so its traced primitives agree.
        dtype = jnp.result_type(Z0_lo.dtype, Z0_hi.dtype, jnp.asarray(0.0).dtype)
        Z0_lo = Z0_lo.astype(dtype)
        Z0_hi = Z0_hi.astype(dtype)
        n_partition = Z0_lo.shape[0]
        action_seq = _normalize_action_seq(
            action_seq,
            batch_size=n_partition,
            n_plan_steps=n_plan_steps,
            action_dim=self.Da,
            dtype=dtype,
        )
        n_plan = action_seq.shape[1]
        Z0_lo = Z0_lo.repeat(n_plan, axis=0)
        Z0_hi = Z0_hi.repeat(n_plan, axis=0)
        B = Z0_lo.shape[0]
        action_seq = action_seq.reshape(B, n_plan_steps, self.Da).transpose((1, 0, 2))

        plan_func = self.make_plan(action_seq)
        # Use the same JAX-compatible CROWN simplifiers as crown_wrapper.
        simplifiers = jv.src.synthetic_primitives
        out, _ = jv.src.bound_propagation.bound_propagation(
            jv.src.concretization.BackwardConcretizingAlgorithm(
                jv.src.linear.backward_crown.backward_crown_concretizer
            ),
            plan_func,
            jv.IntervalBound(Z0_lo, Z0_hi),
            graph_simplifier=simplifiers.simplifier_composition(
                simplifiers.activation_simplifier, simplifiers.hoist_constant_computations
            ),
        )
        shape = (n_partition, n_plan, n_total_steps + 1, self.D)
        lowers = out.lower.transpose((1, 0, 2)).reshape(shape)
        uppers = out.upper.transpose((1, 0, 2)).reshape(shape)
        times = _make_tgrid(n_total_steps, self.step_size)
        return times, lowers, uppers, None, jnp.ones((n_total_steps, B, self.D))

    def verify_w_model(self, rhs: Callable[[Array], Array], X0_lo: Array, X0_hi: Array, n_total_steps: int, action_seq: Array) -> Tuple[Array, Array, Array, Array]:
        """Verify with learned dynamics model (overrides self.rhs)."""
        self.rhs = rhs
        self.dyn_reach._set_rhs(rhs)
        return self.verify(X0_lo, X0_hi, n_total_steps, action_seq)

def _integrate_embedding(field, solver, x0, times):
    # Use the requested grid for both integration steps and saved bounds.
    return diffeqsolve(
        ODETerm(field), solver, times[0], times[-1], None, x0,
        stepsize_controller=StepTo(ts=times), saveat=SaveAt(ts=times),
        max_steps=times.shape[0] - 1,
    ).ys


class CT_Dyn_Reach_immrax(CT_Dyn_Sys):
    """Refactored dynamics reachability with a class API and clear subroutines.

    The class organizes the original pipeline into named steps that mirror
    the math: seeding, parameterization, Picard updates, and interval logging.
    """
    def __init__(self,
                 rhs: Callable[[Array], Array],
                 state_dim: int,
                 nn_dyn: bool,
                 step_size: float,
                 # reach parameters (see flowpipe.py for details)
                 init_remainder: float = 1e-1,
                 frr_rounds: int = 3,
                 frr_stop_ratio: float = 0.95,
                 sr_window_size: int = 5,
                 config: dict = None,
                 ):
        super().__init__(rhs=rhs, state_dim=state_dim, step_size=step_size)

        if config is not None:
            settings.update_config(config)
        self.nn_dyn = nn_dyn

        self.D = self.state_dim
        self.V = self.D + 1

        olsys = OpenLoopSystem_dyn(state_dim=self.D, rhs=self.rhs)
        self.emb = irx.natemb(olsys)

        def compute_traj(x0, times):
            return _integrate_embedding(lambda t, x, _: self.emb.f(t, x), Dopri5(), x0, times)

        self._verify = jax.vmap(compute_traj, (0, None))

    # ---- public entrypoints ----
    def verify(self, X0_lo: Array, X0_hi: Array, n_total_steps: int) -> Tuple[Array, Array, Array, Array]:
        n_total_steps = _positive_step_count(n_total_steps, "n_total_steps")
        x0s = jnp.concatenate([X0_lo[:, :self.D], X0_hi[:, :self.D]], axis=1)  # (B, 2*D)

        times = _make_tgrid(n_total_steps, self.step_size)
        ys = self._verify(x0s, times)

        lowers = ys[:, :, :self.D]
        uppers = ys[:, :, self.D:]

        return times, lowers, uppers, None, jnp.ones((n_total_steps, X0_lo.shape[0], self.D))  # placeholder for init_shrinked_all

class CT_Ctl_Reach_immrax(CT_Ctl_Sys):
    """Neural-network controlled system reachability.

    rhs: Callable[[Array], Array]  # augmented-state RHS x' = f(t,x) with du=0


    Inherits CT_Ctl_Sys to reuse configuration and simulation API,
    and CONTAINS an CT_Dyn_Reach instance sized for the augmented state (D_s + D_a).
    The outer loop performs controller updates (via CROWN) and the inner loop
    advances K ODE steps by delegating to CT_Dyn_Reach.step_once().
    """
    def __init__(self,
                 rhs: Callable[[Array], Array],
                 state_dim: int,
                 action_dim: int,
                 nn_dyn: bool,   
                 controller: Callable[[Array], Array],
                 n_steps_per_control: int,
                 step_size: float,
                 # reach parameters (see flowpipe.py for details)
                 init_remainder: float = 1e-1,
                 frr_rounds: int = 3,
                 frr_stop_ratio: float = 0.95,
                 sr_window_size: int = 100,
                 reference_dim: int = 0,
                 config: dict = None,
                 ):
        if _positive_step_count(n_steps_per_control, "n_steps_per_control") != 1:
            raise ValueError("CT_Ctl_Reach_immrax requires n_steps_per_control=1.")
        if reference_dim != 0:
            raise ValueError("CT_Ctl_Reach_immrax requires reference_dim=0.")
        super().__init__(rhs=rhs,
                         state_dim=state_dim,
                         action_dim=action_dim,
                         controller=controller,
                         n_steps_per_control=n_steps_per_control,
                         step_size=step_size,
                         reference_dim=reference_dim)
        self.nn_dyn = nn_dyn

        if config is not None:
            settings.update_config(config)

        self.Ds = int(self.state_dim)
        self.Da = int(self.action_dim)
        self.Dr = int(self.reference_dim)
        self.D  = self.Ds + self.Da
        self.V  = self.D + 1

        olsys = OpenLoopSystem(state_dim=self.Ds, rhs=self.rhs)
        clsys = irx.NNCSystem(olsys, controller, self.Da)
        self.clembsys = irx.NNCEmbeddingSystem(clsys, "crown", "local", "local")

        permutations = irx.standard_permutation(1 + self.Ds + self.Da + 1)
        corners = irx.two_corners(1 + self.Ds + self.Da + 1)
        w = irx.icentpert([0.0], 0.0)

        def field(t, x, _):
            return self.clembsys.f(t, x, w, corners=corners, permutations=permutations)

        def compute_traj(x0, times):
            return _integrate_embedding(field, Euler(), x0, times)

        self._verify = jax.vmap(compute_traj, (0, None))

    def verify(self, Z0_lo: Array, Z0_hi: Array,
     n_total_steps: int, reference_seq: Optional[Array] = None) -> Tuple[Array, Array, Array, Array]:
        n_control_steps = _horizon_intervals(
            n_total_steps, self.n_steps_per_control, "n_steps_per_control"
        )
        if reference_seq is not None:
            shape = jnp.shape(reference_seq)
            shared = (n_control_steps, 0)
            batched = (Z0_lo.shape[0], *shared)
            if shape not in (shared, batched):
                raise ValueError(f"reference_seq must have shape {shared} or {batched}, got {shape}.")

        x0s = jnp.concatenate([Z0_lo[:, :self.Ds], Z0_hi[:, :self.Ds]], axis=1)  # (B, 2*Ds)

        times = _make_tgrid(n_total_steps, self.step_size)
        ys = self._verify(x0s, times)

        lowers = ys[:, :, :self.Ds]
        uppers = ys[:, :, self.Ds:]

        return times, lowers, uppers, None, jnp.ones((n_total_steps, Z0_lo.shape[0], self.Ds))  # placeholder for init_shrinked_all

    def verify_w_model(self, rhs: Callable[[Array], Array], controller: Callable, X0_lo: Array, X0_hi: Array, n_total_steps: int, reference_seq: Optional[Array] = None) -> Tuple[Array, Array, Array, Array]:
        """Verify with learned dynamics model (overrides self.rhs)."""
        self.rhs = rhs
        self.dyn_reach._set_rhs(rhs)
        self._set_crown_nn(controller)
        return self.verify(X0_lo, X0_hi, n_total_steps, reference_seq)

class OpenLoopSystem_dyn(irx.OpenLoopSystem):
    def __init__(self, state_dim, rhs) -> None:
        self.evolution = "continuous"
        self.xlen = state_dim
        self.rhs = rhs

    def f(
        self, t: jnp.ndarray, x: jnp.ndarray
    ) -> jnp.ndarray:
        return self.rhs(x)[:self.xlen]

class OpenLoopSystem(irx.OpenLoopSystem):
    def __init__(self, state_dim, rhs) -> None:
        self.evolution = "continuous"
        self.xlen = state_dim
        self.rhs = rhs

    def f(
        self, t: jnp.ndarray, x: jnp.ndarray, u: jnp.ndarray, w: jnp.ndarray
    ) -> jnp.ndarray:
        z = jnp.concatenate([x, u], axis=-1)
        return self.rhs(z)[:self.xlen]
        # px, py, psi, v = x.ravel()
        # u1 = u.ravel()
        # beta = jnp.arctan(jnp.tan(u1) / 2)
        # return jnp.array(
        #     [v * jnp.cos(psi + beta), v * jnp.sin(psi + beta), v * jnp.sin(beta), u1]
        # )

        # x1,x2,x3,x4,u1 = z
        # dx1 = x2
        # dx2 = 2 * u1
        # dx3 = x4
        # dx4 = (0.08*0.41*(9.8 * jnp.sin(x3) - 2*u1 * jnp.cos(x3)) - 0.0021 * x4) / 0.0105
        # return jnp.stack([dx1, dx2, dx3, dx4], axis=0)
