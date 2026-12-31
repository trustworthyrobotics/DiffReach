# DiffReach

Research code for **Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers** (RSS 2026).

[Project Page](https://trustworthyrobotics.github.io/diffreach_site/) · [arXiv](https://arxiv.org/abs/2605.25346) · [Video](https://www.youtube.com/watch?v=E6zeKt26TcM)

DiffReach computes differentiable reachable-set bounds for continuous- and discrete-time systems with analytical or neural dynamics, neural controllers, and open-loop action plans. It runs on CPU and can parallelize reachability computations on GPU.

## Install from a checkout

Run the commands from the repository root. The setup uses Python 3.12, JAX 0.8.1, Git, and [uv](https://docs.astral.sh/uv/). On Linux, have a C compiler, Python development headers for the selected interpreter, and GMP development headers available to build the immrax dependency `pycddlib`. On Debian or Ubuntu, `build-essential` and `libgmp-dev` supply the compiler and GMP headers. A uv-managed Python includes its headers.

### CPU

```bash
uv venv --python 3.12
source .venv/bin/activate

CC=cc GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf \
  GIT_CONFIG_VALUE_0=git@github.com: \
  uv pip install -r pyproject.toml
uv pip check
```

The Git settings apply to the install command and fetch the pinned immrax submodule over HTTPS. Run the scripts and notebooks directly from the checkout. For the tools used by the model export scripts, add `--extra export` to the install command.

### CUDA 12

On a Linux system with a supported NVIDIA GPU and a CUDA 12-compatible driver, create and activate the same Python 3.12 environment and use the CUDA 12 extra. This installs JAX's CUDA 12 runtime dependencies into the environment.

```bash
CC=cc GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf \
  GIT_CONFIG_VALUE_0=git@github.com: \
  uv pip install -r pyproject.toml --extra cuda12
JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())'
```

### Tests

Add `--group test` to the install command and run the suite from the repository root.

```bash
python -m pytest -q
```

## Small CPU quickstart

Use short copies of the Van der Pol (analytical continuous-time) and neural (ONNX discrete-time) configs. The commands use eight simulated trajectories and a single initial box per example. The YAML copies and results go under `output/quickstart/`.

```bash
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
python -c 'import jax; print(jax.devices())'

python - <<'PY'
from pathlib import Path

import yaml

root = Path("output/quickstart")
root.mkdir(parents=True, exist_ok=True)

for name, source, steps in (
    ("van_der_pol", "config/ct_dyn/van_der_pol.yaml", 5),
    ("neural", "config/dt_dyn/test.yaml", 4),
):
    cfg = yaml.safe_load(Path(source).read_text())
    cfg.update(n_total_steps=steps, sim_n_samples=8, splits={}, output_dir=str(root / name))
    (root / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
PY

python run_dyn.py output/quickstart/van_der_pol.yaml --sim --ver
python run_dyn.py output/quickstart/neural.yaml --sim --ver
```

The launchers print JIT warmup times and aggregate bounds for the final step. Each example writes time-series PNGs, `trajectories_sim.npz` (`ts`, `trajs`), and `flowpipe_ver.npz` (`ts`, `lowers`, `uppers`, `shrinked`) to its `output_dir`. Add `--load` to the same command to redraw plots from saved arrays. Use `--sim` or `--ver` alone to run either stage.

## More examples

For cartpole, single pendulum and both notebooks, first fetch the two [ARCH-COMP 2025](https://github.com/verivital/ARCH-COMP2025) controllers from the repository root.

```bash
python -m src.utils.download_controllers
```

The command verifies each file against a pinned SHA-256 digest and reuses matching files offline. It leaves existing custom controllers untouched. For an offline setup, copy the [upstream models](#license-and-acknowledgments) to the listed paths and run the same command to verify them. The quickstart and tests run without these downloads.

Pass a YAML config to the corresponding launcher with `--sim --ver`.

| System | Launcher | Example config |
| --- | --- | --- |
| Continuous-time Van der Pol oscillator | `run_dyn.py` | [`config/ct_dyn/van_der_pol.yaml`](config/ct_dyn/van_der_pol.yaml) |
| Continuous-time cartpole with an ONNX controller (ARCH-COMP 2025) | `run_ctl.py` | [`config/ct_ctl/cartpole.yaml`](config/ct_ctl/cartpole.yaml) |
| Continuous-time single pendulum with an ONNX controller (ARCH-COMP 2025) | `run_ctl.py` | [`config/ct_ctl/single_pendulum.yaml`](config/ct_ctl/single_pendulum.yaml) |
| Continuous-time neural dynamics with a zero action plan | `run_plan.py` | [`config/ct_plan/test.yaml`](config/ct_plan/test.yaml) |
| Discrete-time neural dynamics | `run_dyn.py` | [`config/dt_dyn/test.yaml`](config/dt_dyn/test.yaml) |
| Discrete-time neural dynamics and controller | `run_ctl.py` | [`config/dt_ctl/test.yaml`](config/dt_ctl/test.yaml) |
| Discrete-time neural dynamics with a zero action plan | `run_plan.py` | [`config/dt_plan/test.yaml`](config/dt_plan/test.yaml) |

Keep the working directory at the repository root so model paths resolve. On CPU, shorten `n_total_steps`, reduce `sim_n_samples`, and set `splits: {}` for a first run. Discrete-time configs require `step_size: 1`. For control and planning, choose a horizon `n_total_steps` exactly divisible by `n_steps_per_control` or `n_steps_per_plan`, respectively. Size any supplied reference or action sequence to that number of periods.

For direct Python use, [`cartpole_reach.ipynb`](cartpole_reach.ipynb) builds the controlled cartpole pipeline and prints final bounds. [`cartpole_pgd.ipynb`](cartpole_pgd.ipynb) differentiates through reachability to search for a nominal initial point with a smaller reachable tube.

## Writing analytical dynamics

Define a pure JAX function `dynamics(x)` that returns one array of state derivatives (continuous time) or successor states (discrete time). The input includes any action coordinates after the state. The loader appends the action derivatives or held actions. See [cartpole](models/dynamics/ct_ctl/cartpole.py) for a controlled example.

The analytical interpreter supports arithmetic, squares, common unary functions, slicing, reshaping, stacking and selected reductions. Nested `jax.jit` functions use the same rules. Unsupported symbolic operations raise an error. Use [the interpreter tests](tests/test_rhs_eval.py) as examples when adding a rule.

## Interpreting bounds

- For continuous-time DiffReach runs, inspect every Picard status in `shrinked` across all steps, initial-set partitions, dimensions, and plans where applicable. Require every status to be true and check that every lower and upper bound is finite and ordered. Treat any failed inclusion or invalid bound as inconclusive, even if plots were saved. Discrete-time and baseline runs can use placeholders for `shrinked`.
- The launchers enable JAX 64-bit mode for operations such as neural bound propagation. The default initial boxes and Taylor coefficients still use float32. Floating-point rounding can still affect enclosure soundness, and interval calculations lack a general outward-rounding guarantee. Step size, horizon, partitioning, and the initial remainder can affect enclosure quality or cause the Picard check to fail. Neural verification requires ONNX operations supported by both the JAX importer and the bound propagation code. The optional discrete-time CROWN planning baseline also requires support for every operation in the unrolled dynamics. Use the default engine for analytical dynamics with sine terms.
- Simulation compares sampled trajectories with the computed boxes at recorded times. Finding a violation is a diagnostic, and seeing no violations only covers those samples. A safety proof requires a sound enclosure and a separate check of the safety property over it.

## License and acknowledgments

The original DiffReach code and documentation are available under the [MIT License](LICENSE).

The [CROWN adapter](src/crown_wrapper.py) uses [JAX Verify](https://github.com/keyis2/jax_verify) directly. We credit [immrax](https://github.com/gtfactslab/immrax) by Harapanahalli, Jafarpour and Coogan for the approach to extracting affine bounds. DiffReach also uses immrax as a continuous-time comparison baseline.

Third-party dependencies and the optional [ARCH-COMP 2025](https://github.com/verivital/ARCH-COMP2025) controllers fall outside the MIT grant. The controllers are downloaded separately.

| Local controller | Upstream model |
| --- | --- |
| `models/controllers/ct_ctl/cartpole.onnx` | [CartPole](https://github.com/verivital/ARCH-COMP2025/blob/7ed57810ab679ed6c757d330cb9647a52c2e579d/benchmarks/CartPole/model.onnx) |
| `models/controllers/ct_ctl/single_pendulum.onnx` | [Single Pendulum](https://github.com/verivital/ARCH-COMP2025/blob/7ed57810ab679ed6c757d330cb9647a52c2e579d/benchmarks/Single_Pendulum/controller_single_pendulum.onnx) |

Check the upstream terms or obtain permission before redistributing those materials.

## Citation

```bibtex
@inproceedings{shen2026diffreach,
  title={Parallel Differentiable Reachability for Learning and Planning with Certified Neural Dynamics and Controllers},
  author={Keyi Shen and Glen Chou},
  booktitle={Proceedings of Robotics: Science and Systems (RSS)},
  year={2026}
}
```
