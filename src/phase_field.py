"""Phase-field solver for a simplified Ti-Nb-like spinodal decomposition model.

This module is a Python translation of the MATLAB implementation used in the
project. It solves a two-dimensional Cahn-Hilliard equation with:

- symmetric double-well chemical free energy,
- gradient-energy regularization,
- isotropic coherent elastic coupling,
- optional fixed, spatially uniform oxygen coupling,
- periodic boundary conditions,
- a semi-implicit Fourier spectral time integrator.

The elastic term is evaluated through its equivalent Fourier-space linear
operator, which is mathematically equivalent to the original isotropic solver
but substantially faster for repeated time stepping.

The model is phenomenological and is not a calibrated Ti-Nb-O thermodynamic model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulationConfig:
    """Input parameters for one phase-field simulation."""

    run_id: str
    beta: float
    oxygen_concentration: float = 0.0
    oxygen_coupling: float = 25.0

    # Chemical and kinetic parameters
    ca: float = 0.55
    cb: float = 0.45
    rho_s: float = 5.0
    kappa: float = 2.0
    mobility: float = 5.0

    # Initial condition
    initial_composition: float = 0.5
    perturbation_amplitude: float = 0.01

    # Elastic constants
    lame_lambda: float = 20.0
    shear_modulus: float = 20.0

    # Domain and numerical parameters
    length_x: float = 200.0
    length_y: float = 200.0
    grid_x: int = 128
    grid_y: int = 128
    time_step: float = 0.1
    final_time: float = 3000.0
    save_every: int = 100


def _validate_config(config: SimulationConfig) -> None:
    """Raise a clear error when a numerical input is invalid."""

    if config.grid_x <= 0 or config.grid_y <= 0:
        raise ValueError("grid_x and grid_y must be positive.")
    if config.grid_x % 2 != 0 or config.grid_y % 2 != 0:
        raise ValueError("grid_x and grid_y must be even.")
    if config.time_step <= 0 or config.final_time <= 0:
        raise ValueError("time_step and final_time must be positive.")
    if config.save_every <= 0:
        raise ValueError("save_every must be positive.")


def _build_grid(config: SimulationConfig) -> dict[str, np.ndarray | float]:
    """Construct the real-space grid and Fourier-space wave numbers."""

    dx = config.length_x / config.grid_x
    dy = config.length_y / config.grid_y

    x = np.arange(config.grid_x, dtype=float) * dx
    y = np.arange(config.grid_y, dtype=float) * dy
    x_grid, y_grid = np.meshgrid(x, y)

    kx = (2.0 * np.pi / config.length_x) * np.concatenate(
        [np.arange(config.grid_x // 2), np.arange(-config.grid_x // 2, 0)]
    )
    ky = (2.0 * np.pi / config.length_y) * np.concatenate(
        [np.arange(config.grid_y // 2), np.arange(-config.grid_y // 2, 0)]
    )
    kx_grid, ky_grid = np.meshgrid(kx, ky)

    wave_number_squared = kx_grid**2 + ky_grid**2

    return {
        "dx": dx,
        "dy": dy,
        "x": x,
        "y": y,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "kx_grid": kx_grid,
        "ky_grid": ky_grid,
        "wave_number_squared": wave_number_squared,
        "wave_number_fourth": wave_number_squared**2,
    }


def _initial_composition(
    config: SimulationConfig,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    """Create the same deterministic zero-mean perturbation used in MATLAB."""

    perturbation = (
        np.cos(0.105 * x_grid) * np.cos(0.11 * y_grid)
        + (np.cos(0.13 * x_grid) * np.cos(0.087 * y_grid)) ** 2
        + np.cos(0.025 * x_grid - 0.15 * y_grid)
        * np.cos(0.07 * x_grid - 0.02 * y_grid)
    )
    perturbation -= perturbation.mean()

    return (
        config.initial_composition
        + config.perturbation_amplitude * perturbation
    )


def _elastic_coefficient(config: SimulationConfig) -> float:
    """Return the linear elastic chemical-potential coefficient.

    For the isotropic, homogeneous, periodic model used here, solving mechanical
    equilibrium gives:

        mu_el = B * (c - mean(c))

    where B is returned by this function.
    """

    return (
        4.0
        * config.beta**2
        * config.shear_modulus
        * (config.lame_lambda + config.shear_modulus)
        / (config.lame_lambda + 2.0 * config.shear_modulus)
    )


def _free_energies(
    composition: np.ndarray,
    reference_composition: float,
    effective_barrier_height: float,
    elastic_coefficient: float,
    config: SimulationConfig,
    kx_grid: np.ndarray,
    ky_grid: np.ndarray,
    dx: float,
    dy: float,
) -> tuple[float, float, float, float]:
    """Return chemical, gradient, elastic, and total free energies."""

    chemical_energy_density = (
        effective_barrier_height
        * (composition - config.ca) ** 2
        * (composition - config.cb) ** 2
    )
    chemical_energy = float(chemical_energy_density.sum() * dx * dy)

    composition_hat = np.fft.fft2(composition)
    gradient_x = np.fft.ifft2(1j * kx_grid * composition_hat).real
    gradient_y = np.fft.ifft2(1j * ky_grid * composition_hat).real
    gradient_energy = float(
        0.5
        * config.kappa
        * (gradient_x**2 + gradient_y**2).sum()
        * dx
        * dy
    )

    composition_deviation = composition - reference_composition
    elastic_energy = float(
        0.5
        * elastic_coefficient
        * (composition_deviation**2).sum()
        * dx
        * dy
    )

    total_energy = chemical_energy + gradient_energy + elastic_energy
    return chemical_energy, gradient_energy, elastic_energy, total_energy


def run_simulation(config: SimulationConfig) -> dict[str, Any]:
    """Run one simulation and return its time history and final field."""

    _validate_config(config)
    grid = _build_grid(config)

    composition = _initial_composition(
        config,
        grid["x_grid"],
        grid["y_grid"],
    )
    reference_composition = float(composition.mean())

    effective_barrier_height = config.rho_s * (
        1.0
        + config.oxygen_coupling * config.oxygen_concentration
    )
    elastic_coefficient = _elastic_coefficient(config)

    number_of_steps = int(np.ceil(config.final_time / config.time_step))
    semi_implicit_denominator = (
        1.0
        + config.time_step
        * config.mobility
        * config.kappa
        * grid["wave_number_fourth"]
    )

    def chemical_derivative(field: np.ndarray) -> np.ndarray:
        return (
            2.0
            * effective_barrier_height
            * (field - config.ca)
            * (field - config.cb)
            * (2.0 * field - config.ca - config.cb)
        )

    records: list[dict[str, float | str]] = []

    def save_state(step: int) -> None:
        chemical_energy, gradient_energy, elastic_energy, total_energy = (
            _free_energies(
                composition,
                reference_composition,
                effective_barrier_height,
                elastic_coefficient,
                config,
                grid["kx_grid"],
                grid["ky_grid"],
                grid["dx"],
                grid["dy"],
            )
        )
        records.append(
            {
                "run_id": config.run_id,
                "time": step * config.time_step,
                "beta": config.beta,
                "oxygen_concentration": config.oxygen_concentration,
                "oxygen_coupling": config.oxygen_coupling,
                "mean_composition": float(composition.mean()),
                "std_composition": float(composition.std()),
                "chemical_energy": chemical_energy,
                "gradient_energy": gradient_energy,
                "elastic_energy": elastic_energy,
                "total_energy": total_energy,
            }
        )

    save_state(step=0)

    zero_mode_mask = grid["wave_number_squared"] == 0.0

    for step in range(1, number_of_steps + 1):
        composition_hat = np.fft.fft2(composition)

        # The elastic contribution is linear in Fourier space. The zero mode
        # is excluded so that the conserved average composition is unchanged.
        elastic_potential_hat = elastic_coefficient * composition_hat
        elastic_potential_hat[zero_mode_mask] = 0.0

        nonlinear_potential_hat = (
            np.fft.fft2(chemical_derivative(composition))
            + elastic_potential_hat
        )

        updated_composition_hat = (
            composition_hat
            - config.time_step
            * config.mobility
            * grid["wave_number_squared"]
            * nonlinear_potential_hat
        ) / semi_implicit_denominator

        composition = np.fft.ifft2(updated_composition_hat).real

        if step % config.save_every == 0 or step == number_of_steps:
            save_state(step)

    timeseries = pd.DataFrame.from_records(records)
    mass_conservation_error = float(
        np.abs(timeseries["mean_composition"] - reference_composition).max()
    )

    return {
        "config": asdict(config),
        "timeseries": timeseries,
        "final_composition": composition,
        "x": grid["x"],
        "y": grid["y"],
        "reference_composition": reference_composition,
        "mass_conservation_error": mass_conservation_error,
    }


def standard_parameter_sweep() -> list[SimulationConfig]:
    """Return the five conditions used for the repository analysis."""

    return [
        SimulationConfig(
            run_id="beta_0.00_no_oxygen",
            beta=0.00,
            oxygen_concentration=0.00,
        ),
        SimulationConfig(
            run_id="beta_0.01_no_oxygen",
            beta=0.01,
            oxygen_concentration=0.00,
        ),
        SimulationConfig(
            run_id="beta_0.02_no_oxygen",
            beta=0.02,
            oxygen_concentration=0.00,
        ),
        SimulationConfig(
            run_id="beta_0.04_no_oxygen",
            beta=0.04,
            oxygen_concentration=0.00,
        ),
        SimulationConfig(
            run_id="beta_0.02_with_oxygen",
            beta=0.02,
            oxygen_concentration=0.02,
            oxygen_coupling=25.0,
        ),
    ]


def quick_parameter_sweep() -> list[SimulationConfig]:
    """Return faster settings for a clean-install smoke test."""

    return [
        replace(
            config,
            grid_x=64,
            grid_y=64,
            final_time=300.0,
            save_every=50,
        )
        for config in standard_parameter_sweep()
    ]


def run_and_save_parameter_sweep(
    output_directory: str | Path,
    configs: list[SimulationConfig] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all conditions and save analysis-ready CSV and NPZ files."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    if configs is None:
        configs = standard_parameter_sweep()

    all_timeseries: list[pd.DataFrame] = []
    summary_records: list[dict[str, float | str]] = []

    for config in configs:
        print(f"Running {config.run_id} ...")
        result = run_simulation(config)

        timeseries = result["timeseries"]
        all_timeseries.append(timeseries)

        final_row = timeseries.iloc[-1]
        summary_records.append(
            {
                "run_id": config.run_id,
                "beta": config.beta,
                "oxygen_concentration": config.oxygen_concentration,
                "oxygen_coupling": config.oxygen_coupling,
                "grid_x": config.grid_x,
                "grid_y": config.grid_y,
                "time_step": config.time_step,
                "final_time": float(final_row["time"]),
                "final_mean_composition": float(
                    final_row["mean_composition"]
                ),
                "final_std_composition": float(
                    final_row["std_composition"]
                ),
                "final_total_energy": float(final_row["total_energy"]),
                "mass_conservation_error": result[
                    "mass_conservation_error"
                ],
            }
        )

        np.savez_compressed(
            output_path / f"{config.run_id}.npz",
            final_composition=result["final_composition"],
            x=result["x"],
            y=result["y"],
        )

        print(
            f"Finished {config.run_id}: "
            f"final std(c) = {final_row['std_composition']:.6e}"
        )

    combined_timeseries = pd.concat(all_timeseries, ignore_index=True)
    simulation_summary = pd.DataFrame.from_records(summary_records)

    combined_timeseries.to_csv(
        output_path / "simulation_timeseries.csv",
        index=False,
    )
    simulation_summary.to_csv(
        output_path / "simulation_summary.csv",
        index=False,
    )

    return combined_timeseries, simulation_summary
