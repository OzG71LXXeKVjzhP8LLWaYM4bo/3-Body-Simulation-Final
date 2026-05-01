# 3-Body Problem Simulation

Deterministic Python code for an equal-mass equilateral Lagrange three-body
simulation. The project measures finite-time phase-space divergence during the
bounded phase after applying small tangential velocity perturbations to one body.

## Prerequisites

- Python 3.12+
- [UV](https://docs.astral.sh/uv/) package manager

## Setup

```bash
uv sync
```

## Reproduce the Results

```bash
uv sync
uv run python sweep.py
uv run python analysis.py
uv run python convergence.py
```

`sweep.py` runs 6 simulations: 1 reference run and 5 perturbed runs. It writes
the raw `.npz` simulation data and metadata to `output/`.

`analysis.py` reads those outputs and writes the plots plus:

| Output | Description |
|---|---|
| `plot1_trajectories.png` | COM-frame x-y trajectory comparison (reference vs perturbed), bound phase only |
| `plot2_divergence.png` | COM-frame full phase-space separation vs time for each perturbation level |
| `plot3_lyapunov_fit.png` | ln(D) vs time with linear fits on the exponential window |
| `plot4_lyapunov_vs_perturbation.png` | Finite-time exponent vs perturbation magnitude |
| `plot5_energy_conservation.png` | Relative energy drift vs time |
| `plot6_min_separation.png` | Minimum pairwise separation vs time |
| `lyapunov_summary.csv` | Processed results table |
| `fit_window_sensitivity.csv` | Fit-window threshold sensitivity grid |

`convergence.py` re-runs the reference plus the 0.01% perturbation at
`dt`, `dt/2`, and `dt/5`. It writes `output/convergence.csv` and
`output/plot7_timestep_convergence.png`.

The simulations are deterministic: there is no random-number generator,
wall-clock-dependent branching, or parallel reduction.

## Original Two-Body Demo

The original two-body demo is still available:

```bash
uv run python sim.py
```

## Project Structure

| File | Purpose |
|------|---------|
| `gravity.py` | Physics engine (Newton's law, RK4 integrator, energy + min-separation helpers) |
| `collision.py` | Collision detection and merging |
| `sim.py` | Simulation engine and original 2-body demo |
| `sweep.py` | Perturbation sweep experiment (equal-mass equilateral Lagrange config, V = v_circ) |
| `analysis.py` | COM-frame separation, bound-phase detection, finite-time exponent fit on exponential window, plots |
| `convergence.py` | Timestep convergence study |

## Generated Outputs

- source code: `gravity.py`, `sim.py`, `sweep.py`, `analysis.py`, `convergence.py`, `collision.py`
- `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`
- final CSV tables from `output/`
- final plot images from `output/`

## License

MIT. See `LICENSE`.
