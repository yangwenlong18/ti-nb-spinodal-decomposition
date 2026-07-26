# Data Directory

This directory contains the processed datasets used by the Jupyter notebooks in this repository.

## Data source

The data are generated locally using the MATLAB phase-field simulation included at:

`src/matlab/SpinodalDecomposition.m`

No external API or API key is required.

## Folder contents

### `processed/`

This folder will contain analysis-ready CSV files created by the notebooks, including:

- `simulation_timeseries.csv` — time-dependent simulation outputs such as time, composition standard deviation, mean composition, and free-energy terms.
- `simulation_summary.csv` — one-row-per-simulation summary of input parameters and final results.
- `model_dataset.csv` — cleaned feature table used by the machine-learning notebook.

## Reproducibility notes

The MATLAB solver uses periodic boundary conditions and a deterministic initial perturbation. Simulation parameters and output variables are documented in the source code and notebooks.

Large raw files over 50 MB should not be committed to GitHub.
