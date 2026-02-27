# Solvent-Dependent Conformation Search coupled to Neural Network Potentials for small molecules (2026)

This repository provides an automated workflow for the **Solvent Dependent Conformational Search**. It utilizes modern Neural Network Potentials (NNP) to find molecular energy minima and evaluates solvent effects using implicit SASA models.

## Key Features
* **Multi-Engine NNP:** Support for **ANI-2x** (standard) and **AIMNet2** (charge-aware).
* **Implicit Solvation:** Evaluations available for Water, Ethanol, Chloroform, and Hexane and others.
* **Automated Reporting:** Generates a clean PDF summary with Boltzmann population distributions and relative stability tables.
* **Hardware Aware:** Real-time RAM usage monitoring, optimized for local execution.

## Installation
This project uses **Pixi** for dependency management. To set up the environment, run:

    pixi install

## Running the Analysis
You can execute the workflow using the following command structure:

    pixi run python app.py --smiles "CCCCC(=O)CCC[NH3+1]" --nconf 100 --solvent water --summary results_water.pdf  --rmsd 0.75

### Available Flags:
* `--smiles`: The SMILES string of the molecule (Required).
* `--model`: NNP Engine to use (ani2x or aimnet2).
* `--solvent`: Implicit solvent medium (gas, water, ethanol, chloroform, hexane).
* `--nconf`: Number of initial conformers to generate.
* `--rmsd`: Pruning threshold for redundant conformers (default: 0.5).
* `--summary`: Custom filename for the generated PDF report.


## Implementation Details
1. **ANI-2x:** Best for general neutral organic molecules. It uses Atomistic Neural Potentials to map chemical environments to energy.
2. **AIMNet2:** Specifically implemented to handle **formal charges**, making it the choice for ions, protonated species, or zwitterions.
3. **Solvent Models:** The script applies a surface tension coefficient (gamma) to the Solvent Accessible Surface Area (SASA) to approximate the free energy of solvation.
