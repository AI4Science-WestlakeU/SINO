# Scale-Invariant Neural Operator (SINO)

This repository provides implementations of the Scale-Invariant Neural Operator (SINO) for learning physics-based correction terms in numerical PDE solvers. The framework is evaluated on six benchmark settings covering one-dimensional and two-dimensional nonlinear dynamical systems.

The repository contains the SINO architectures, numerical solver implementations, ground-truth data generation scripts, and corresponding training scripts.

## Repository Structure

```text
.
├── jax_cfd/                              # JAX-CFD solver library
├── sino_1d/                              # 1D SINO implementation
├── sino_2d/                              # 2D SINO implementation
│
├── generate_burgers_ground_truth.py      # Forced Burgers data generation
├── burgers_sino_correction.py            # Forced Burgers training
│
├── generate_burgers_decay_gt.py          # Decaying Burgers data generation
├── burgers_d_sino_correction.py          # Decaying Burgers training
│
├── generate_ks_ground_truth.py           # Kuramoto-Sivashinsky data generation
├── ks_sino_correction.py                 # Kuramoto-Sivashinsky training
│
├── gen_ns_d_gt_sim.py                    # Decaying NS data generation
├── ns_d_sino_correction.py               # Decaying NS training
│
├── gen_ns_k_gt_sim_re1000.py             # Forced NS (Re=1000) data generation
├── ns_k_sino_correction_re1000.py        # Forced NS (Re=1000) training
│
├── gen_ns_k_gt_sim_re4000.py             # Forced NS (Re=4000) data generation
└── ns_k_sino_correction_re4000.py        # Forced NS (Re=4000) training
```

All directories and Python scripts are located in the same repository root.

- `sino_1d/` contains the one-dimensional SINO architecture used for Burgers and Kuramoto-Sivashinsky equations.
- `sino_2d/` contains the two-dimensional SINO architecture used for Navier-Stokes equations.
- `jax_cfd/` provides the computational components for the Navier-Stokes simulations.

**Keep these directories and scripts in their original relative locations.**

## Requirements

- Python
- JAX and JAXlib
- Flax
- Optax
- Equinox
- NumPy

Install the dependencies:

```bash
pip install flax optax equinox numpy
```

Install JAX and JAXlib according to the available hardware and CUDA environment.

The `jax_cfd/` implementation is included in the repository.

## Quick Start

All experiments can be reproduced by running two Python scripts in sequence:

1. Run the corresponding ground-truth data generation script.
2. Run the corresponding SINO training script.

Execute all commands from the repository root. The generated datasets are automatically saved in the directories expected by the training scripts. No additional preprocessing or manual file transfer is required.

### 1. Forced Burgers Equation

```bash
python generate_burgers_ground_truth.py
python burgers_sino_correction.py
```

- Ground-truth solver: WENO5 finite-volume method with SSP-RK3 time integration.
- Fine-grid resolution: 512.
- Number of trajectories: 64.
- Default resampling factor: 4.
- Data directory: `burgers_ground_truth_rollout/`.

### 2. Decaying Burgers Equation

```bash
python generate_burgers_decay_gt.py
python burgers_d_sino_correction.py
```

- Ground-truth solver: Pseudospectral method with adaptive-CFL TVD-RK3 time integration.
- Fine-grid resolution: 2048.
- Number of trajectories: 64.
- Default resampling factor: 8.
- Data directory: `burgers_sgs_ground_truth_spectral/`.

### 3. Kuramoto-Sivashinsky Equation

```bash
python generate_ks_ground_truth.py
python ks_sino_correction.py
```

- Ground-truth solver: Pseudospectral method with ETDRK4 time integration.
- Fine-grid resolution: 256.
- Number of trajectories: 64.
- Default resampling factor: 4.
- Data directory: `ks_ground_truth_rollout/`.

### 4. Decaying Two-Dimensional Navier-Stokes Equation

```bash
python gen_ns_d_gt_sim.py
python ns_d_sino_correction.py
```

- Fine-grid resolution: 512 × 512.
- Reynolds number: 1000.
- Number of trajectories: 64.
- Default resampling factor: 8.
- Training resolution: 64 × 64.
- Data directory: `ns_decay_rollout/`.

### 5. Forced Two-Dimensional Navier-Stokes Equation (Re = 1000)

```bash
python gen_ns_k_gt_sim_re1000.py
python ns_k_sino_correction_re1000.py
```

- Fine-grid resolution: 512 × 512.
- Reynolds number: 1000.
- Number of trajectories: 64.
- Default resampling factor: 8.
- Training resolution: 64 × 64.
- Data directory: `ns_kolmogorov_rollout/`.

### 6. Forced Two-Dimensional Navier-Stokes Equation (Re = 4000)

```bash
python gen_ns_k_gt_sim_re4000.py
python ns_k_sino_correction_re4000.py
```

- Fine-grid resolution: 512 × 512.
- Reynolds number: 4000.
- Number of trajectories: 64.
- Default resampling factor: 8.
- Training resolution: 64 × 64.
- Data directory: `ns_kolmogorov_rollout/`.

**Important:** The two forced Navier-Stokes experiments share the same default data directory, `ns_kolmogorov_rollout/`. Their generated files use the same naming convention. Therefore, run each data generation script immediately before its corresponding training script. Do not generate both datasets before training.

## Benchmark Summary

| Benchmark | Fine resolution | Resampling factor | Training resolution |
|---|---:|---:|---:|
| Forced Burgers | 512 | 4 | 128 |
| Decaying Burgers | 2048 | 8 | 256 |
| Kuramoto-Sivashinsky | 256 | 4 | 64 |
| Decaying Navier-Stokes | 512 × 512 | 8 | 64 × 64 |
| Forced Navier-Stokes (Re=1000) | 512 × 512 | 8 | 64 × 64 |
| Forced Navier-Stokes (Re=4000) | 512 × 512 | 8 | 64 × 64 |

## SINO Architecture

The repository provides two SINO implementations:

**1D SINO (`sino_1d/`)**

Used for:
- Forced Burgers equation.
- Decaying Burgers equation.
- Kuramoto-Sivashinsky equation.

**2D SINO (`sino_2d/`)**

Used for:
- Decaying Navier-Stokes equation.
- Forced Navier-Stokes equation (Re=1000).
- Forced Navier-Stokes equation (Re=4000).

The architecture employs frequency-domain and spatial-domain branches to parameterize convolution kernels through compact bottleneck structures.

The learned correction is coupled with the underlying numerical PDE solver to model unresolved dynamics.

## Training Strategy

The training scripts implement autoregressive rollout-based optimization.

Key components include:

- Multi-step rollout training.
- Curriculum learning with progressively increasing rollout lengths.
- Input normalization where configured.
- Cosine learning-rate scheduling.
- Optional gradient clipping.
- Periodic checkpoint saving.

Model performance is evaluated over interpolation, extrapolation, and full-trajectory intervals. The best model is selected based on the extrapolation-interval MSE criterion implemented in the corresponding training script.

## Outputs

Generated ground-truth datasets are saved in their respective data directories.

Training results are automatically saved in experiment-specific directories, including model parameters, checkpoints, training histories, evaluation metrics, configuration files, and prediction results.

The exact output formats depend on the corresponding benchmark implementation.

## Reproducibility

To reproduce an experiment, execute the two corresponding Python scripts in the order specified above, starting from the repository root.

All benchmark configurations use their built-in default settings. The data generation and training scripts are paired with matching default data directories and resampling configurations.
