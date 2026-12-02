# C-BRAIN
A 2D finite element framework for simulating the viscoelastic response of brain tissue. By adapting the material parameters based on experimental data for different tissue types, the same framework can be extended to investigate other brain regions, including the Corona Radiata, Corpus Callosum, and Basal Ganglia.

## Model Overview

The project uses a two-dimensional, plane-strain finite element model with Q4 elements and a finite-strain, two-branch viscoelastic constitutive formulation based on the Ogden model.

The constitutive model and its material parameters were selected based on published experimental and computational research on human brain tissue, particularly the work of Budday and colleagues.

The material parameters used for the current cortical tissue model are:

- μ∞ = 360 Pa
- μ₁ = 1780 Pa
- μ₂ = 820 Pa
- η₁ = 10180 Pa·s
- η₂ = 697880 Pa·s
- α = −16.07

An augmented Lagrangian approach is used to enforce near-incompressibility.

**The numerical implementation and C++ simulation codes were developed independently for this project, using the published literature as the scientific basis for model selection and material parameterization.**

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

## Project Files and Results

The repository is organized into the following directories:

1. **Code/**  
   Contains the C++ source codes used for the finite element implementation and simulations.

2. **Data/**  
   Contains Excel files with the numerical results obtained from the simulations.

3. **Plots/**  
   Contains plots illustrating the simulated mechanical responses under different loading conditions.

4. **ParaView_Animations/**  
   Contains MP4 animations of selected simulation results, generated using ParaView. The stress fields shown in these animations represent Cauchy stresses rather than nominal stresses.

## Extension to Other Brain Regions

Using the same modelling framework, other brain regions, such as the Corona Radiata, Corpus Callosum, and Basal Ganglia, can also be investigated by incorporating their respective viscoelastic material parameters obtained from experimental data.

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

## Scientific Background and References

The constitutive model selection and material parameterization are informed by the following publications:

1. Budday, S., Sommer, G., Steinmann, P., Holzapfel, G. A., & Kuhl, E. (2017). Viscoelastic parameter identification of human brain tissue. *Journal of the Mechanical Behavior of Biomedical Materials, 74*, 463–476.

2. Budday, S., Sommer, G., Haybaeck, J., Steinmann, P., Holzapfel, G. A., & Kuhl, E. (2017). Rheological characterization of human brain tissue. *Acta Biomaterialia, 60*, 315–329.

3. Budday, S., Ovaert, T. C., Holzapfel, G. A., Steinmann, P., & Kuhl, E. (2020). Fifty Shades of Brain: A Review on the Mechanical Testing and Modeling of Brain Tissue. *Archives of Computational Methods in Engineering, 27*, 1187–1230.





