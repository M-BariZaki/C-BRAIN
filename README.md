# C-BRAIN
A 2D finite element framework for simulating the viscoelastic response of brain tissue. By adapting the material parameters based on experimental data for different tissue types, the same framework can be extended to investigate other brain regions, including the Corona Radiata, Corpus Callosum, and Basal Ganglia.

## Model Overview

The project uses a two-dimensional, plane-strain finite element model with Q4 elements and a finite-strain, two-branch viscoelastic constitutive formulation based on the Ogden model.

The material parameters are based on published experimental research on human brain tissue.

An augmented Lagrangian approach is used to enforce near-incompressibility.

## Simulations

Two C++ programs are provided:

**1. `brain_hysteresis.cpp`**
- Compression hysteresis
- Tension hysteresis
- Shear hysteresis

**2. `brain_relaxation.cpp`**
- Compression stress relaxation
- Tension stress relaxation
- Shear stress relaxation

The simulations investigate the stress response, hysteresis behaviour, and time-dependent stress relaxation of the material.

## Outputs

The programs generate:
- CSV files containing nominal stress, reaction forces, constitutive branch contributions, and numerical diagnostics.
- VTK files containing spatial distributions of displacement, strain, stress, and pressure-related fields.

The VTK results can be visualized and animated using ParaView.

## Compilation and Execution

A C++17-compatible compiler (e.g. GCC) is required.

Compile the programs using:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic brain_hysteresis.cpp -o brain_hysteresis

g++ -std=c++17 -O2 -Wall -Wextra -pedantic brain_relaxation.cpp -o brain_relaxation
```

Run the executables:

```bash
./brain_hysteresis
./brain_relaxation
```

On Windows, run the generated `.exe` files from the terminal.

Simulation results are automatically saved in the `results` directory.

## Purpose

This project is an ongoing computational research effort focused on the numerical implementation and investigation of the viscoelastic mechanical behaviour of brain tissue.
