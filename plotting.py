"""Matplotlib plots used by the Streamlit app."""

from __future__ import annotations

from math import ceil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_diesel_torque_curve(params: dict[str, Any]):
    rpm = np.asarray(params["torque_rpm_points"], dtype=float)
    torque = np.asarray(params["torque_nm_points"], dtype=float)
    scale = float(params["engine_rated_power_hp"]) / float(params["base_engine_hp"])
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(rpm, torque * scale, marker="o")
    ax.set_xlabel("Engine speed (rpm)")
    ax.set_ylabel("Maximum torque (N·m)")
    ax.set_title("Scaled engine torque curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_diesel_efficiency_curve(params: dict[str, Any]):
    load = np.asarray(params["efficiency_load_pct"], dtype=float)
    efficiency = np.asarray(params["efficiency_pct"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(load, efficiency, marker="o")
    ax.set_xlabel("Engine load (%)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title("Engine efficiency input")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_transmission_ratios(params: dict[str, Any]):
    ratios = np.asarray(params["gear_ratios"], dtype=float)
    gears = np.arange(1, len(ratios) + 1)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar(gears, ratios)
    ax.set_xlabel("Gear")
    ax.set_ylabel("Ratio")
    ax.set_title("Transmission ratios")
    ax.set_xticks(gears)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_fuel_cell_efficiency(params: dict[str, Any]):
    load = np.asarray(params["eff_x"], dtype=float) * 100.0
    efficiency = np.asarray(params["eff_y"], dtype=float) * 100.0
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(load, efficiency, marker="o")
    ax.set_xlabel("Fuel-cell load (%)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title("Fuel-cell efficiency input")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_battery_power_limits(params: dict[str, Any], title: str):
    selected_capacity = float(params["E_bat_cap"])
    max_capacity = max(selected_capacity * 1.5, 350.0)
    capacities = np.linspace(25.0, max_capacity, 40)
    regen = float(params["regen_power_multiplier"]) * capacities
    discharge = float(params["battery_discharge_multiplier"]) * capacities
    total_charge = float(params["total_charge_cap_multiplier"]) * capacities

    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(capacities, regen, label="Regen limit")
    ax.plot(capacities, discharge, label="Discharge limit")
    ax.plot(capacities, total_charge, label="Total charge limit")
    ax.axvline(selected_capacity, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Battery capacity (kWh)")
    ax.set_ylabel("Power limit (kW)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_drive_cycle_trace(trace: pd.DataFrame, powertrain: str):
    """Drive-cycle result figure; electric powertrains include an SOC panel."""
    is_electric = powertrain in {"FCEV", "BEV"}
    nrows = 4 if is_electric else 3
    figsize = (11, 10) if is_electric else (11, 8)
    fig, axes = plt.subplots(nrows, 1, figsize=figsize, sharex=True)
    time = trace["Time (s)"]

    axes[0].plot(time, trace["Vehicle speed (mph)"])
    axes[0].set_ylabel("Speed (mph)")
    axes[0].set_title(f"{powertrain}: drive cycle and power demand")
    axes[0].grid(True, alpha=0.3)

    if powertrain == "Diesel":
        axes[1].plot(time, trace["Wheel power demand (kW)"], label="Wheel demand")
        axes[1].plot(time, trace["Engine-side power demand (kW)"], label="Engine-side demand")
        axes[2].plot(time, trace["Engine delivered power (kW)"], label="Delivered engine power")
        axes[2].plot(time, trace["Unmet power (kW)"], label="Unmet power")
    else:
        axes[1].plot(time, trace["Wheel power demand (kW)"], label="Wheel demand")
        axes[1].plot(time, trace["DC load power demand (kW)"], label="DC load demand")
        if powertrain == "FCEV":
            axes[2].plot(time, trace["FC power output (kW)"], label="Fuel-cell output")
            axes[2].plot(time, trace["FC net to battery power (kW)"], label="FC to battery")
        axes[2].plot(time, trace["Battery discharge to load power (kW)"], label="Battery to load")
        axes[2].plot(time, trace["Regen net to battery power (kW)"], label="Regen to battery")
        axes[3].plot(time, trace["Battery SOC (end)"] * 100.0, label="Battery SOC")
        axes[3].set_ylabel("SOC (%)")
        axes[3].set_ylim(0.0, 100.0)
        axes[3].grid(True, alpha=0.3)
        axes[3].legend(loc="upper right", fontsize=8)

    axes[1].set_ylabel("Power (kW)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].set_ylabel("Power (kW)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def plot_contour_grid(grid: dict[str, Any], masses_kg: list[float]):
    count = len(masses_kg)
    if count < 1 or count > 4:
        raise ValueError("Contour plotting supports one to four masses.")

    if count == 1:
        fig, axes_obj = plt.subplots(1, 1, figsize=(8, 5.5))
        axes = np.asarray([axes_obj])
    else:
        rows = 2
        cols = 2
        fig, axes_obj = plt.subplots(rows, cols, figsize=(14, 8), sharex=True, sharey=True)
        axes = np.asarray(axes_obj).ravel()

    finite = []
    for mass in masses_kg:
        values = np.asarray(grid["z_by_mass"][float(mass)], dtype=float)
        available = values[np.isfinite(values)]
        if available.size:
            finite.append(available)

    all_values = np.concatenate(finite) if finite else np.asarray([])
    levels = None
    if all_values.size:
        zmin = float(np.min(all_values))
        zmax = float(np.max(all_values))
        if np.isclose(zmin, zmax):
            levels = np.linspace(zmin - 1e-6, zmax + 1e-6, 25)
        else:
            levels = np.linspace(zmin, zmax, 25)

    cmap = plt.cm.turbo.copy()
    cmap.set_bad(color="lightgray")
    contour_handle = None
    x = np.asarray(grid["x"], dtype=float)
    y = np.asarray(grid["y"], dtype=float)

    for ax, mass in zip(axes, masses_kg):
        z_raw = np.asarray(grid["z_by_mass"][float(mass)], dtype=float)
        z = np.ma.masked_invalid(z_raw)
        feasibility = np.asarray(grid["feasible_by_mass"][float(mass)], dtype=float)

        if levels is not None and np.any(np.isfinite(z_raw)) and len(x) >= 2 and len(y) >= 2:
            contour_handle = ax.contourf(x, y, z, levels=levels, cmap=cmap, extend="both")
            try:
                contour_lines = ax.contour(x, y, z, levels=levels[::3], colors="black", linewidths=0.8)
                ax.clabel(contour_lines, inline=True, fontsize=8, fmt="%.3g")
            except Exception:
                pass
        else:
            ax.text(
                0.5,
                0.5,
                "No feasible contour values",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        if len(x) >= 2 and len(y) >= 2:
            try:
                ax.contour(x, y, feasibility, levels=[0.5], colors="white", linewidths=2.4)
                ax.contour(x, y, feasibility, levels=[0.5], colors="black", linewidths=0.8)
            except Exception:
                pass

        ax.set_title(f"Mass = {int(mass):,} kg")
        ax.grid(False)

    for ax in axes[count:]:
        ax.set_visible(False)

    fig.supxlabel(grid["x_label"])
    fig.supylabel(grid["y_label"])
    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.10, top=0.94, wspace=0.16, hspace=0.22)
    if contour_handle is not None:
        cbar_axis = fig.add_axes([0.89, 0.15, 0.022, 0.70])
        cbar = fig.colorbar(contour_handle, cax=cbar_axis)
        cbar.set_label(grid["metric_label"])
    return fig
