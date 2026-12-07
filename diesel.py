"""Diesel model adapted directly from torque refuse.ipynb.

The default behavior intentionally preserves the uploaded notebook logic,
including its torque-curve scaling and unmet-power treatment. Optional torque
normalization is available but disabled by default.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd


def _array(params: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(params[key], dtype=float)


def engine_efficiency_from_curve(
    delivered_power_kw: np.ndarray,
    rated_power_kw: float,
    load_pct_points: np.ndarray,
    efficiency_pct_points: np.ndarray,
) -> np.ndarray:
    load_fraction = np.clip(
        np.asarray(delivered_power_kw, dtype=float) / max(float(rated_power_kw), 1e-9),
        0.0,
        1.0,
    )
    efficiency_pct = np.interp(100.0 * load_fraction, load_pct_points, efficiency_pct_points)
    return np.clip(efficiency_pct / 100.0, 1e-6, 0.95)


def torque_curve_for_engine(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    rpm_points = _array(params, "torque_rpm_points")
    torque_points = _array(params, "torque_nm_points")
    if len(rpm_points) != len(torque_points):
        raise ValueError("Torque RPM and torque arrays must have equal length.")
    if np.any(np.diff(rpm_points) <= 0):
        raise ValueError("Torque RPM points must be strictly increasing.")

    base_hp = float(params["base_engine_hp"])
    normalization = 1.0
    if bool(params.get("normalize_torque_curve", False)):
        power_kw = torque_points * (2.0 * np.pi * rpm_points / 60.0) / 1000.0
        curve_peak_hp = float(np.max(power_kw) / 0.7457)
        normalization = base_hp / max(curve_peak_hp, 1e-9)

    scale = float(params["engine_rated_power_hp"]) / base_hp
    return rpm_points.copy(), torque_points * normalization * scale, normalization


def engine_max_torque_nm(
    engine_rpm: float | np.ndarray,
    rpm_points: np.ndarray,
    torque_points: np.ndarray,
) -> np.ndarray:
    return np.interp(
        np.asarray(engine_rpm, dtype=float),
        rpm_points,
        torque_points,
        left=np.nan,
        right=np.nan,
    )


def preferred_gear_from_speed(speed_mph: float, shift_speeds_mph: list[float]) -> int:
    gear_idx = 0
    for idx, threshold in enumerate(shift_speeds_mph):
        if speed_mph >= threshold:
            gear_idx = idx
    return gear_idx


def choose_gear_with_shift_schedule(
    speed_mph: float,
    feasible_gears: list[dict[str, float]],
    previous_gear_idx: int | None,
    shift_speeds_mph: list[float],
    downshift_hysteresis_mph: float,
    upspeed_rpm_limit: float,
    downspeed_rpm_limit: float,
) -> dict[str, float] | None:
    if not feasible_gears:
        return None

    feasible_by_idx = {int(item["gear_idx"]): item for item in feasible_gears}
    feasible_indices = sorted(feasible_by_idx)
    preferred_idx = preferred_gear_from_speed(speed_mph, shift_speeds_mph)

    if previous_gear_idx is None:
        best_idx = min(feasible_indices, key=lambda idx: abs(idx - preferred_idx))
        return feasible_by_idx[best_idx]

    if previous_gear_idx in feasible_by_idx:
        previous = feasible_by_idx[previous_gear_idx]
        previous_rpm = float(previous["eng_rpm"])
        lower_boundary = max(
            0.0,
            shift_speeds_mph[min(previous_gear_idx, len(shift_speeds_mph) - 1)]
            - downshift_hysteresis_mph,
        )
        if previous_rpm > upspeed_rpm_limit and (previous_gear_idx + 1) in feasible_by_idx:
            return feasible_by_idx[previous_gear_idx + 1]
        if previous_rpm < downspeed_rpm_limit and (previous_gear_idx - 1) in feasible_by_idx:
            return feasible_by_idx[previous_gear_idx - 1]
        if speed_mph >= lower_boundary:
            return previous

    best_idx = min(feasible_indices, key=lambda idx: abs(idx - preferred_idx))
    return feasible_by_idx[best_idx]


def simulate_diesel(
    drive: pd.DataFrame,
    vehicle: dict[str, float],
    params: dict[str, Any],
    *,
    return_trace: bool = True,
) -> dict[str, Any]:
    """Run one diesel case while preserving the notebook calculations."""
    g = 9.80665
    dt = float(drive.attrs.get("dt_s", np.median(np.diff(drive["t_s"].to_numpy(float)))))

    time_s = drive["t_s"].to_numpy(float)
    mph = drive["speed_mph"].to_numpy(float)
    speed_mps = mph * 0.44704
    acceleration_mps2 = np.zeros_like(speed_mps)
    acceleration_mps2[1:] = np.diff(speed_mps) / dt

    mass_kg = float(vehicle["mass_kg"])
    theta = np.arctan(float(vehicle["grade_percent"]) / 100.0)
    wheel_radius_m = float(vehicle["wheel_radius_m"])
    final_drive = float(params["final_drive_ratio"])
    gear_ratios = _array(params, "gear_ratios")
    shift_speeds = list(map(float, params["SHIFT_SPEEDS_MPH"]))
    if len(gear_ratios) != len(shift_speeds):
        raise ValueError("Gear ratios and shift-speed arrays must have the same length.")

    eta_drv = float(params["eta_drv"])
    idle_rpm = float(params["engine_idle_rpm"])
    max_rpm = float(params["engine_max_rpm"])
    use_idle_floor = bool(params.get("USE_IDLE_RPM_FLOOR", True))
    engine_hp = float(params["engine_rated_power_hp"])
    rated_power_kw = engine_hp * 0.7457

    rpm_points, torque_points, normalization = torque_curve_for_engine(params)
    load_pct_points = _array(params, "efficiency_load_pct")
    efficiency_pct_points = _array(params, "efficiency_pct")
    if len(load_pct_points) != len(efficiency_pct_points):
        raise ValueError("Engine-efficiency load and efficiency arrays must have equal length.")
    if np.any(np.diff(load_pct_points) <= 0):
        raise ValueError("Engine-efficiency load points must be strictly increasing.")

    aero_force = (
        0.5
        * float(vehicle["rho_air"])
        * float(vehicle["Cd"])
        * float(vehicle["Af_m2"])
        * speed_mps**2
    )
    rolling_force = mass_kg * g * float(vehicle["Crr"]) * np.cos(theta)
    grade_force = mass_kg * g * np.sin(theta)
    inertial_force = mass_kg * acceleration_mps2
    tractive_force = aero_force + rolling_force + grade_force + inertial_force
    positive_tractive_force = np.maximum(tractive_force, 0.0)

    wheel_power_kw = positive_tractive_force * speed_mps / 1000.0
    auxiliary_power_kw = np.full_like(speed_mps, float(params["P_aux_kW_fixed"]))
    required_engine_side_kw = wheel_power_kw / max(eta_drv, 1e-9) + auxiliary_power_kw

    wheel_angular_speed = np.where(wheel_radius_m > 0, speed_mps / wheel_radius_m, 0.0)
    wheel_rpm = wheel_angular_speed * 60.0 / (2.0 * np.pi)

    n_rows = len(speed_mps)
    n_gears = len(gear_ratios)
    delivered_engine_power_kw = np.full(n_rows, np.nan)
    selected_gear = np.full(n_rows, np.nan)
    selected_engine_rpm = np.full(n_rows, np.nan)
    unmet_power_kw = np.zeros(n_rows)

    # Precompute RPM, torque and available-power matrices for every row/gear.
    # This is algebraically identical to the original nested row/gear loop but
    # is much faster for long drive cycles and contour sweeps.
    engine_rpm_matrix = wheel_rpm[:, None] * gear_ratios[None, :] * final_drive
    if use_idle_floor:
        engine_rpm_matrix = np.maximum(engine_rpm_matrix, idle_rpm)
    else:
        stopped = mph <= 1e-9
        engine_rpm_matrix[stopped, :] = idle_rpm

    valid_rpm = engine_rpm_matrix <= max_rpm
    if not use_idle_floor:
        valid_rpm &= engine_rpm_matrix >= idle_rpm

    max_torque_matrix = np.interp(
        engine_rpm_matrix,
        rpm_points,
        torque_points,
        left=np.nan,
        right=np.nan,
    )
    valid_rpm &= np.isfinite(max_torque_matrix)
    omega_matrix = 2.0 * np.pi * engine_rpm_matrix / 60.0
    available_power_matrix = np.where(
        valid_rpm,
        max_torque_matrix * omega_matrix / 1000.0,
        np.nan,
    )
    feasible_matrix = valid_rpm & (required_engine_side_kw[:, None] <= available_power_matrix + 1e-9)
    best_available_by_row = np.nanmax(
        np.where(np.isfinite(available_power_matrix), available_power_matrix, np.nan),
        axis=1,
    )
    best_available_by_row = np.where(np.isfinite(best_available_by_row), best_available_by_row, 0.0)
    max_available_power_kw = float(np.nanmax(available_power_matrix)) if np.any(np.isfinite(available_power_matrix)) else 0.0

    previous_gear_idx: int | None = None
    for row in range(n_rows):
        feasible_indices = np.flatnonzero(feasible_matrix[row])
        feasible_gears = [
            {
                "gear_idx": float(gear_idx),
                "eng_rpm": float(engine_rpm_matrix[row, gear_idx]),
                "P_delivered_kW": float(required_engine_side_kw[row]),
            }
            for gear_idx in feasible_indices
        ]

        chosen = choose_gear_with_shift_schedule(
            speed_mph=float(mph[row]),
            feasible_gears=feasible_gears,
            previous_gear_idx=previous_gear_idx,
            shift_speeds_mph=shift_speeds,
            downshift_hysteresis_mph=float(params["DOWNSHIFT_HYST_MPH"]),
            upspeed_rpm_limit=float(params["UPSPEED_RPM_LIMIT"]),
            downspeed_rpm_limit=float(params["DOWNSPEED_RPM_LIMIT"]),
        )

        if chosen is not None:
            delivered_engine_power_kw[row] = chosen["P_delivered_kW"]
            selected_gear[row] = chosen["gear_idx"] + 1.0
            selected_engine_rpm[row] = chosen["eng_rpm"]
            previous_gear_idx = int(chosen["gear_idx"])
        else:
            unmet_power_kw[row] = max(required_engine_side_kw[row] - best_available_by_row[row], 0.0)

    # This preserves the notebook: a timestep without a fully feasible gear is
    # assigned zero delivered engine power and therefore zero fuel consumption.
    delivered_for_fuel_kw = np.where(np.isfinite(delivered_engine_power_kw), delivered_engine_power_kw, 0.0)
    engine_efficiency = engine_efficiency_from_curve(
        delivered_for_fuel_kw,
        rated_power_kw,
        load_pct_points,
        efficiency_pct_points,
    )
    fuel_lhv_power_kw = np.where(
        delivered_for_fuel_kw < float(params["P_cutoff_kW"]),
        0.0,
        delivered_for_fuel_kw / engine_efficiency,
    )
    fuel_energy_mj = fuel_lhv_power_kw * (dt / 3600.0) * 3.6
    fuel_gal = fuel_energy_mj / float(params["diesel_LHV_MJ_per_gal"])
    distance_mi = mph * dt / 3600.0

    total_fuel_gal = float(np.sum(fuel_gal))
    total_distance_mi = float(np.sum(distance_mi))
    mpg = total_distance_mi / total_fuel_gal if total_fuel_gal > 0 else np.nan

    total_unmet_kwh = float(np.sum(unmet_power_kw) * dt / 3600.0)
    total_required_kwh = float(np.sum(required_engine_side_kw * dt / 3600.0))
    unmet_energy_fraction = total_unmet_kwh / total_required_kwh if total_required_kwh > 0 else 0.0
    unmet_time_fraction = float(np.mean(unmet_power_kw > 1e-9))
    max_unmet_kw = float(np.max(unmet_power_kw)) if n_rows else 0.0

    if bool(params["STRICT_FEASIBILITY"]):
        feasible = max_unmet_kw <= 5.0
    else:
        feasible = unmet_energy_fraction <= float(params["UNMET_ENERGY_FRAC_TOL"])

    summary = {
        "powertrain": "Diesel",
        "native_metric_name": "mpg",
        "native_metric_value": float(mpg) if feasible and np.isfinite(mpg) else np.nan,
        "mpdge": float(mpg) if feasible and np.isfinite(mpg) else np.nan,
        "feasible": bool(feasible),
        "distance_mi": total_distance_mi,
        "fuel_gal": total_fuel_gal,
        "unmet_kWh": total_unmet_kwh,
        "unmet_energy_frac": unmet_energy_fraction,
        "unmet_time_frac": unmet_time_fraction,
        "max_unmet_kW": max_unmet_kw,
        "max_required_power_kW": float(np.max(required_engine_side_kw)),
        "max_available_power_kW": max_available_power_kw,
        "torque_normalization_factor": normalization,
    }

    trace = None
    if return_trace:
        trace = pd.DataFrame(
            {
                "Time (s)": time_s,
                "Vehicle speed (mph)": mph,
                "Wheel power demand (kW)": wheel_power_kw,
                "Engine-side power demand (kW)": required_engine_side_kw,
                "Engine delivered power (kW)": delivered_for_fuel_kw,
                "Auxiliary power (kW)": auxiliary_power_kw,
                "Selected gear": selected_gear,
                "Engine speed (rpm)": selected_engine_rpm,
                "Engine efficiency (-)": engine_efficiency,
                "Unmet power (kW)": unmet_power_kw,
                "Fuel consumption (gal/step)": fuel_gal,
                "Distance (mile)": distance_mi,
            }
        )

    return {"summary": summary, "trace": trace}


def _inclusive_range(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0 or stop < start:
        raise ValueError("Sweep maximum must be at least the minimum and step must be positive.")
    return np.round(np.arange(start, stop + 1e-12, step), 10)


def run_diesel_grid(
    drive: pd.DataFrame,
    vehicle: dict[str, float],
    params: dict[str, Any],
    masses_kg: list[float],
) -> dict[str, Any]:
    engine_values = _inclusive_range(
        float(params["sweep_engine_hp_min"]),
        float(params["sweep_engine_hp_max"]),
        float(params["sweep_engine_hp_step"]),
    )
    final_drive_values = _inclusive_range(
        float(params["sweep_fd_min"]),
        float(params["sweep_fd_max"]),
        float(params["sweep_fd_step"]),
    )

    z_by_mass: dict[float, np.ndarray] = {}
    feasible_by_mass: dict[float, np.ndarray] = {}
    rows: list[dict[str, float | bool]] = []

    for mass in masses_kg:
        z = np.full((len(final_drive_values), len(engine_values)), np.nan)
        feasible_grid = np.zeros_like(z)
        for iy, final_drive in enumerate(final_drive_values):
            for ix, engine_hp in enumerate(engine_values):
                case_vehicle = deepcopy(vehicle)
                case_vehicle["mass_kg"] = float(mass)
                case_params = deepcopy(params)
                case_params["final_drive_ratio"] = float(final_drive)
                case_params["engine_rated_power_hp"] = float(engine_hp)
                result = simulate_diesel(drive, case_vehicle, case_params, return_trace=False)["summary"]
                if result["feasible"]:
                    z[iy, ix] = result["native_metric_value"]
                    feasible_grid[iy, ix] = 1.0
                rows.append(
                    {
                        "mass_kg": float(mass),
                        "engine_hp": float(engine_hp),
                        "final_drive_ratio": float(final_drive),
                        "mpg": float(result["native_metric_value"]),
                        "feasible": bool(result["feasible"]),
                        "unmet_energy_frac": float(result["unmet_energy_frac"]),
                    }
                )
        z_by_mass[float(mass)] = z
        feasible_by_mass[float(mass)] = feasible_grid

    return {
        "x": engine_values,
        "y": final_drive_values,
        "z_by_mass": z_by_mass,
        "feasible_by_mass": feasible_by_mass,
        "x_label": "Engine rated power (hp)",
        "y_label": "Final drive ratio",
        "metric_label": "Fuel economy (mpg)",
        "table": pd.DataFrame(rows),
    }
