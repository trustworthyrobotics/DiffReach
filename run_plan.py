from __future__ import annotations
from typing import Any, Dict, List

import jax.numpy as jnp

from src.systems import DT_Plan_Sys, CT_Plan_Sys, _horizon_intervals, _positive_step_count
from src.reachability import DT_Plan_Reach, CT_Plan_Reach
from src.reachability_baseline import DT_Plan_Reach_CROWN
from run_dyn import Launcher_DynSys, run_cli

class Launcher_PlanSys(Launcher_DynSys):
    """High-level orchestrator for a single YAML-driven run."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        sim: bool = True,
        ver: bool = True,
        debug: bool = False,
    ) -> None:
        self.n_plan = 1
        self.action_seq = cfg.get("action_seq")
        super().__init__(cfg, sim=sim, ver=ver, debug=debug)

    def _load_action_seq(self, n_plan_steps: int) -> None:
        if self.action_seq is None:
            self.action_seq = jnp.zeros((self.n_plan, n_plan_steps, self.D_a))
            return

        action_seq = jnp.asarray(self.action_seq)
        expected_shape = (n_plan_steps, self.D_a)
        if action_seq.shape != expected_shape:
            raise ValueError(
                "action_seq shape mismatch: expected "
                f"{expected_shape}, got {action_seq.shape}."
            )
        self.action_seq = action_seq[None, :, :]

    def _build_system(self):
        if self.discrete:
            self.dynamics_class = DT_Plan_Sys
            if self.cfg.get("engine", "") == "crown":
                print("[info] Using CROWN-based reachability engine.")
                self.reach_class = DT_Plan_Reach_CROWN
                self.output_dir += "_crown"
            else:
                self.reach_class = DT_Plan_Reach
        else:
            self.dynamics_class = CT_Plan_Sys
            self.reach_class = CT_Plan_Reach

        self.n_steps_per_plan = _positive_step_count(
            self.cfg["n_steps_per_plan"], "n_steps_per_plan"
        )
        n_plan_steps = _horizon_intervals(
            self.n_total_steps, self.n_steps_per_plan, "n_steps_per_plan"
        )
        self._load_action_seq(n_plan_steps)

        print(f"[info] Building reach function with step_size={self.step_size}, "
              f"n_total_steps={self.n_total_steps}, and B={self.B}...")
        if self.ver:
            remainder_kwargs = {} if self.discrete else dict(
                init_remainder=self.init_remainder,
                frr_rounds=self.frr_rounds,
                frr_stop_ratio=self.frr_stop_ratio,
            )
            self.system = self.reach_class(
                rhs=self.rhs,
                state_dim=self.D_s,
                action_dim=self.D_a,
                nn_dyn=self.nn_dyn,
                n_steps_per_plan=self.n_steps_per_plan,
                step_size=self.step_size,
                sr_window_size=self.sr_window_size,
                **remainder_kwargs,
            )
        elif self.sim:
            self.system = self.dynamics_class(
                rhs=self.rhs, state_dim=self.D_s, action_dim=self.D_a, n_steps_per_plan=self.n_steps_per_plan, step_size=self.step_size
            )

    def _simulate(self):
        super()._simulate(action_seq = self.action_seq)
        self.trajs = self.trajs.reshape(-1, self.n_total_steps + 1, self.D_s + self.D_a)  # (n_samples * n_plan, T+1, D)
        return 


    def _verify(self):
        super()._verify(action_seq = self.action_seq)
        self.lowers = self.lowers.reshape(-1, self.n_total_steps + 1, self.D_s + self.D_a)  # (B * n_plan, T+1, D)
        self.uppers = self.uppers.reshape(-1, self.n_total_steps + 1, self.D_s + self.D_a)  # (B * n_plan, T+1, D)
        return


def main():
    run_cli(Launcher_PlanSys)


if __name__ == "__main__":
    main()
