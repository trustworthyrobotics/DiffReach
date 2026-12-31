from __future__ import annotations
from typing import Any, Dict, List

import jax.numpy as jnp

from src.utils.load import load_controller

from src.systems import CT_Ctl_Sys, DT_Ctl_Sys, _horizon_intervals, _positive_step_count
from src.reachability import CT_Ctl_Reach, DT_Ctl_Reach
from src.reachability_baseline import CT_Ctl_Reach_immrax
from run_dyn import Launcher_DynSys, run_cli

class Launcher_CtlSys(Launcher_DynSys):
    def __init__(
        self,
        cfg: Dict[str, Any],
        sim: bool = True,
        ver: bool = True,
        debug: bool = False,
    ) -> None:
        self.reference_dim = int(cfg.get("reference_dim", 0))
        self.reference_seq = cfg.get("reference_seq")
        super().__init__(cfg, sim=sim, ver=ver, debug=debug)

    def _load_reference_seq(self) -> None:
        if self.reference_seq is None:
            if self.reference_dim == 0:
                return
            self.reference_seq = jnp.zeros((self.control_steps, self.reference_dim))
            return

        reference_seq = jnp.asarray(self.reference_seq)
        expected_shape = (self.control_steps, self.reference_dim)
        if reference_seq.shape != expected_shape:
            raise ValueError(
                "reference_seq shape mismatch: expected "
                f"{expected_shape}, got {reference_seq.shape}."
            )
        self.reference_seq = reference_seq

    def _build_system(self):
        assert self.D_a > 0, "This launcher is for systems with control."
        if self.discrete:
            self.dynamics_class = DT_Ctl_Sys
            self.reach_class = DT_Ctl_Reach
        else:
            self.dynamics_class = CT_Ctl_Sys
            if self.cfg.get("engine", "") == "immrax":
                print("[info] Using immrax-based reachability engine.")
                self.reach_class = CT_Ctl_Reach_immrax
                self.output_dir += "_immrax"
            else:
                self.reach_class = CT_Ctl_Reach

        self.controller_path: str = str(self.cfg["controller"])
        self.n_steps_per_control = _positive_step_count(
            self.cfg["n_steps_per_control"], "n_steps_per_control"
        )
        self.control_steps = _horizon_intervals(
            self.n_total_steps, self.n_steps_per_control, "n_steps_per_control"
        )
        self._load_reference_seq()
        print(f"[info] Building reach function with n_total_steps={self.n_total_steps}, "
              f"step_size={self.step_size}, control_steps={self.control_steps}, n_steps_per_control={self.n_steps_per_control} "
              f"and B={self.B}...")
        self.model = load_controller(self.controller_path)

        if self.ver:
            self.system = self.reach_class(
                rhs=self.rhs,
                state_dim=self.D_s,
                action_dim=self.D_a,
                nn_dyn=self.nn_dyn,
                controller=self.model,
                n_steps_per_control=self.n_steps_per_control,
                step_size=self.step_size,
                init_remainder=self.init_remainder,
                frr_rounds=self.frr_rounds,
                frr_stop_ratio=self.frr_stop_ratio,
                sr_window_size=self.sr_window_size,
                reference_dim=self.reference_dim
            )
        elif self.sim:
            self.system = self.dynamics_class(
                rhs=self.rhs,
                state_dim=self.D_s,
                action_dim=self.D_a,
                controller=self.model,
                n_steps_per_control=self.n_steps_per_control,
                step_size=self.step_size,
                reference_dim=self.reference_dim
            )

    def _simulate(self):
        return super()._simulate(reference_seq = self.reference_seq) 

    def _verify(self):
        return super()._verify(reference_seq = self.reference_seq)


def main():
    run_cli(Launcher_CtlSys)


if __name__ == "__main__":
    main()
