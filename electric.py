"""Shared FCEV/BEV electric-drive model adapted from the uploaded notebooks.

FCEV uses the source fuel-cell dispatch, battery, regeneration, and SOC-neutral
hydrogen adjustment. BEV uses the same electric-drive/battery equations with
fuel-cell rated power set to zero. When the BEV reaches its discharge-block SOC,
it is instantaneously plug-in recharged to the initial SOC (charging time is not
modeled). Reported BEV mi/kWh preserves the source notebook's battery-side,
SOC-neutral definition: intermediate recharge energy plus the final battery
energy needed to restore the initial SOC are each counted once.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

import numpy as np
import pandas as pd

Powertrain = Literal["FCEV", "BEV"]


def _fc_efficiency(load_fraction: float, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.interp(float(np.clip(load_fraction, 0.0, 1.0)), x, y))


def simulate_electric_case(
    drive: pd.DataFrame,
    vehicle: dict[str, float],
    params: dict[str, Any],
    *,
    powertrain: Powertrain,
    return_trace: bool = True,
) -> dict[str, Any]:
    """Run one FCEV or BEV case using the source notebook equations."""
    if powertrain not in {"FCEV", "BEV"}:
        raise ValueError("powertrain must be 'FCEV' or 'BEV'.")

    g = 9.80665
    dt = float(drive.attrs.get("dt_s", np.median(np.diff(drive["t_s"].to_numpy(float)))))
    time_s = drive["t_s"].to_numpy(float)
    mph = drive["speed_mph"].to_numpy(float)
    speed_mps = mph * 0.44704

    acceleration = np.empty_like(speed_mps)
    acceleration[0] = 0.0
    acceleration[1:] = np.diff(speed_mps) / dt

    mass_kg = float(vehicle["mass_kg"])
    # The source electric notebook uses rise/run directly. The shared UI uses percent.
    grade_ratio = float(vehicle["grade_percent"]) / 100.0

    aero_force = (
        0.5
        * float(vehicle["rho_air"])
        * float(vehicle["Cd"])
        * float(vehicle["Af_m2"])
        * speed_mps**2
    )
    rolling_force = mass_kg * g * float(vehicle["Crr"]) * np.ones_like(speed_mps)
    grade_force = mass_kg * g * grade_ratio * np.ones_like(speed_mps)
    inertial_force = mass_kg * acceleration
    total_force = aero_force + rolling_force + grade_force + inertial_force

    wheel_power_kw = total_force * speed_mps / 1000.0
    positive_wheel_power_kw = np.maximum(wheel_power_kw, 0.0)

    eta_mot = float(params["eta_mot"])
    eta_gen = float(params["eta_gen"])
    eta_bat_ch = float(params["eta_bat_ch"])
    eta_bat_dis = float(params["eta_bat_dis"])

    battery_capacity_kwh = float(params["E_bat_cap"])
    if battery_capacity_kwh <= 0:
        raise ValueError("Battery capacity must be positive.")
    if powertrain == "BEV" and float(params["SOC0"]) <= float(params["SOC_discharge_block"]):
        raise ValueError("For BEV plug-in recharge logic, initial SOC must be greater than discharge-block SOC.")

    traction_energy_dc_kwh = (positive_wheel_power_kw * dt / 3600.0) / eta_mot

    regen_available_power_kw = np.where(
        wheel_power_kw < 0,
        np.maximum(-((inertial_force + grade_force) * speed_mps) / 1000.0, 0.0),
        0.0,
    )
    regen_power_limit_kw = float(params["regen_power_multiplier"]) * battery_capacity_kwh
    regen_energy_dc_kwh = np.minimum(
        regen_available_power_kw * dt / 3600.0 * eta_gen,
        regen_power_limit_kw * dt / 3600.0,
    )
    regen_to_battery_net_kwh = regen_energy_dc_kwh * eta_bat_ch

    auxiliary_power_kw = np.where(
        speed_mps == 0,
        float(params["P_aux_stop"]),
        float(params["P_aux_move"]),
    )
    auxiliary_energy_kwh = auxiliary_power_kw * dt / 3600.0
    dc_demand_energy_kwh = traction_energy_dc_kwh + auxiliary_energy_kwh
    dc_load_power_kw = dc_demand_energy_kwh * 3600.0 / dt

    fuel_cell_rated_kw = float(params.get("P_FC_rated", 0.0)) if powertrain == "FCEV" else 0.0
    fuel_cell_min_kw = float(params.get("fc_band_low_frac", 0.0)) * fuel_cell_rated_kw
    fuel_cell_band_max_kw = float(params.get("fc_band_high_frac", 0.0)) * fuel_cell_rated_kw

    battery_discharge_limit_kw = (
        float(params["battery_discharge_multiplier"]) * battery_capacity_kwh
    )
    total_charge_limit_kw = float(params["total_charge_cap_multiplier"]) * battery_capacity_kwh
    total_charge_limit_energy_kwh = total_charge_limit_kw * dt / 3600.0

    n_rows = len(time_s)
    soc_previous = np.empty(n_rows)
    soc_end = np.empty(n_rows)
    battery_energy_end_kwh = np.empty(n_rows)
    charging_mode = np.empty(n_rows, dtype=int)

    fuel_cell_target_kw = np.empty(n_rows)
    fuel_cell_output_kw = np.empty(n_rows)
    fuel_cell_efficiency = np.empty(n_rows)
    hydrogen_kg = np.empty(n_rows)
    fuel_cell_to_load_kwh = np.empty(n_rows)
    fuel_cell_to_battery_kwh = np.empty(n_rows)

    battery_removed_kwh = np.empty(n_rows)
    battery_to_load_kwh = np.empty(n_rows)
    true_unmet_kwh = np.empty(n_rows)

    regen_net_power_kw = np.empty(n_rows)
    fc_charge_net_power_kw = np.empty(n_rows)
    total_charge_net_power_kw = np.empty(n_rows)

    plugin_recharge_count = np.zeros(n_rows, dtype=int)
    plugin_recharge_stored_kwh = np.zeros(n_rows)

    battery_energy_kwh = float(params["SOC0"]) * battery_capacity_kwh
    mode = 0

    if powertrain == "FCEV":
        efficiency_x = np.asarray(params["eff_x"], dtype=float)
        efficiency_y = np.asarray(params["eff_y"], dtype=float)
        if len(efficiency_x) != len(efficiency_y):
            raise ValueError("Fuel-cell efficiency load and efficiency arrays must have equal length.")
        if np.any(np.diff(efficiency_x) <= 0):
            raise ValueError("Fuel-cell efficiency load points must be strictly increasing.")
    else:
        efficiency_x = np.asarray([0.0, 1.0])
        efficiency_y = np.asarray([1.0, 1.0])

    for row in range(n_rows):
        soc = battery_energy_kwh / battery_capacity_kwh
        soc_previous[row] = soc

        if row > 0:
            if mode == 1:
                mode = 0 if soc >= float(params["SOC_charge_off"]) else 1
            else:
                mode = 1 if soc <= float(params["SOC_charge_on"]) else 0
        charging_mode[row] = mode

        capacity_room_kwh = float(params["SOC_max"]) * battery_capacity_kwh - battery_energy_kwh

        added_regen_net_kwh = 0.0
        if capacity_room_kwh > 0 and soc < float(params["SOC_max"]):
            added_regen_net_kwh = min(
                regen_to_battery_net_kwh[row],
                total_charge_limit_energy_kwh,
                capacity_room_kwh,
            )

        energy_after_regen_kwh = battery_energy_kwh + added_regen_net_kwh
        room_after_regen_kwh = (
            float(params["SOC_max"]) * battery_capacity_kwh - energy_after_regen_kwh
        )
        remaining_charge_headroom_kwh = max(
            total_charge_limit_energy_kwh - added_regen_net_kwh,
            0.0,
        )

        load_kw = dc_load_power_kw[row]
        if load_kw < fuel_cell_min_kw:
            target_kw = fuel_cell_min_kw if mode == 1 else load_kw
        else:
            target_kw = min(load_kw, fuel_cell_band_max_kw)
        fuel_cell_target_kw[row] = target_kw
        target_energy_kwh = target_kw * dt / 3600.0

        above_target_kwh = max(dc_demand_energy_kwh[row] - target_energy_kwh, 0.0)
        discharge_floor_kwh = float(params["SOC_discharge_block"]) * battery_capacity_kwh
        available_battery_kwh = max(energy_after_regen_kwh - discharge_floor_kwh, 0.0)

        demand_limited_removal_kwh = above_target_kwh / eta_bat_dis
        power_limited_removal_kwh = (battery_discharge_limit_kw * dt / 3600.0) / eta_bat_dis
        removal_needed_with_power_limit_kwh = min(demand_limited_removal_kwh, power_limited_removal_kwh)

        # BEV-only plug-in recharge rule. If the current timestep would exhaust the
        # usable battery energy down to the discharge-block SOC, first use the
        # remaining energy to the floor, then instantaneously recharge from the
        # floor back to the initial SOC and continue the same drive-cycle timestep.
        # Charging time is intentionally not modeled. Plug-in recharge is counted
        # on the same battery-energy basis as the original SOC-neutral BEV metric;
        # eta_bat_ch remains the battery charging efficiency used for regen/internal
        # charging and is not applied a second time to external plug-in restoration.
        if powertrain == "BEV" and removal_needed_with_power_limit_kwh > available_battery_kwh + 1e-12:
            recharge_stored_per_event_kwh = (
                float(params["SOC0"]) - float(params["SOC_discharge_block"])
            ) * battery_capacity_kwh
            if recharge_stored_per_event_kwh <= 0:
                raise ValueError("BEV recharge energy must be positive; check initial and discharge-block SOC values.")
            remaining_after_available_kwh = removal_needed_with_power_limit_kwh - available_battery_kwh
            events = int(np.ceil(remaining_after_available_kwh / recharge_stored_per_event_kwh - 1e-12))
            events = max(events, 1)
            stored_added_kwh = events * recharge_stored_per_event_kwh
            plugin_recharge_count[row] = events
            plugin_recharge_stored_kwh[row] = stored_added_kwh
            available_battery_kwh += stored_added_kwh

        removed_from_battery_kwh = min(
            demand_limited_removal_kwh,
            power_limited_removal_kwh,
            available_battery_kwh,
        )
        battery_removed_kwh[row] = removed_from_battery_kwh
        delivered_from_battery_kwh = removed_from_battery_kwh * eta_bat_dis
        battery_to_load_kwh[row] = delivered_from_battery_kwh

        unmet_after_battery_vs_target_kwh = max(
            above_target_kwh - delivered_from_battery_kwh,
            0.0,
        )

        if dc_demand_energy_kwh[row] >= target_energy_kwh:
            extra_fc_capacity_kwh = max(
                fuel_cell_rated_kw * dt / 3600.0 - target_energy_kwh,
                0.0,
            )
            fc_to_load_kwh = min(
                target_energy_kwh
                + min(unmet_after_battery_vs_target_kwh, extra_fc_capacity_kwh),
                dc_demand_energy_kwh[row],
            )
        else:
            fc_to_load_kwh = dc_demand_energy_kwh[row]
        fuel_cell_to_load_kwh[row] = fc_to_load_kwh

        true_unmet_kwh[row] = max(
            dc_demand_energy_kwh[row] - (fc_to_load_kwh + delivered_from_battery_kwh),
            0.0,
        )

        fc_to_battery_kwh = 0.0
        if (
            mode == 1
            and dc_demand_energy_kwh[row] < target_energy_kwh
            and room_after_regen_kwh > 0
            and remaining_charge_headroom_kwh > 0
        ):
            surplus_before_charge_loss_kwh = target_energy_kwh - dc_demand_energy_kwh[row]
            allowed_by_room_before_loss_kwh = room_after_regen_kwh / eta_bat_ch
            allowed_by_total_cap_before_loss_kwh = remaining_charge_headroom_kwh / eta_bat_ch
            fc_to_battery_kwh = min(
                surplus_before_charge_loss_kwh,
                allowed_by_room_before_loss_kwh,
                allowed_by_total_cap_before_loss_kwh,
            )
        fuel_cell_to_battery_kwh[row] = fc_to_battery_kwh

        battery_energy_kwh = (
            energy_after_regen_kwh
            + plugin_recharge_stored_kwh[row]
            - removed_from_battery_kwh
            + fc_to_battery_kwh * eta_bat_ch
        )
        battery_energy_kwh = max(
            0.0,
            min(float(params["SOC_max"]) * battery_capacity_kwh, battery_energy_kwh),
        )
        battery_energy_end_kwh[row] = battery_energy_kwh
        soc_end[row] = battery_energy_kwh / battery_capacity_kwh

        regen_net_power_kw[row] = added_regen_net_kwh * 3600.0 / dt
        fc_charge_net_power_kw[row] = fc_to_battery_kwh * eta_bat_ch * 3600.0 / dt
        total_charge_net_power_kw[row] = (
            regen_net_power_kw[row] + fc_charge_net_power_kw[row]
        )

        fc_output_kw = (fc_to_load_kwh + fc_to_battery_kwh) * 3600.0 / dt
        fuel_cell_output_kw[row] = fc_output_kw
        if powertrain == "FCEV" and fc_output_kw > 0 and fuel_cell_rated_kw > 0:
            efficiency = _fc_efficiency(
                fc_output_kw / fuel_cell_rated_kw,
                efficiency_x,
                efficiency_y,
            )
            fuel_cell_efficiency[row] = efficiency
            hydrogen_kg[row] = (
                (fc_to_load_kwh + fc_to_battery_kwh)
                * 3.6
                / (efficiency * float(params["H2_LHV_MJ_per_kg"]))
            )
        else:
            fuel_cell_efficiency[row] = 0.0
            hydrogen_kg[row] = 0.0

    distance_mi = mph * dt / 3600.0
    distance_total_mi = float(np.sum(distance_mi))
    total_unmet_kwh = float(np.sum(true_unmet_kwh))
    initial_soc = float(soc_previous[0])
    final_soc = float(soc_end[-1])

    if powertrain == "FCEV":
        raw_hydrogen_kg = float(np.sum(hydrogen_kg))
        raw_mi_per_kg = distance_total_mi / raw_hydrogen_kg if raw_hydrogen_kg > 0 else np.nan

        fc_energy_total_kwh = fuel_cell_to_load_kwh + fuel_cell_to_battery_kwh
        total_fc_energy_kwh = float(np.sum(fc_energy_total_kwh))
        if total_fc_energy_kwh > 0:
            efficiency_for_adjustment = float(
                np.sum(fc_energy_total_kwh * fuel_cell_efficiency) / total_fc_energy_kwh
            )
        else:
            efficiency_for_adjustment = float(
                np.interp(float(params["fc_band_low_frac"]), efficiency_x, efficiency_y)
            )

        battery_restore_energy_kwh = (
            initial_soc - final_soc
        ) * battery_capacity_kwh
        hydrogen_adjustment_kg = (
            battery_restore_energy_kwh
            * 3.6
            / (efficiency_for_adjustment * float(params["H2_LHV_MJ_per_kg"]))
            if efficiency_for_adjustment > 0
            else 0.0
        )
        adjusted_hydrogen_kg = raw_hydrogen_kg + hydrogen_adjustment_kg
        adjusted_mi_per_kg = (
            distance_total_mi / adjusted_hydrogen_kg if adjusted_hydrogen_kg > 0 else np.nan
        )
        adjusted_mpdge = adjusted_mi_per_kg * float(params.get("h2_kg_per_dge", 1.14)) if np.isfinite(adjusted_mi_per_kg) else np.nan
        feasible = total_unmet_kwh <= float(params["unmet_tolerance_kWh"])

        summary: dict[str, Any] = {
            "powertrain": "FCEV",
            "native_metric_name": "mi/kg H₂",
            "native_metric_value": float(adjusted_mi_per_kg) if feasible else np.nan,
            "mpdge": float(adjusted_mpdge) if feasible else np.nan,
            "feasible": bool(feasible),
            "distance_mi": distance_total_mi,
            "unmet_kWh": total_unmet_kwh,
            "soc_initial": initial_soc,
            "soc_final": final_soc,
            "battery_restore_energy_kWh": battery_restore_energy_kwh,
            "h2_raw_kg": raw_hydrogen_kg,
            "h2_adjustment_kg": hydrogen_adjustment_kg,
            "h2_adjusted_kg": adjusted_hydrogen_kg,
            "raw_mi_per_kg": raw_mi_per_kg,
            "eta_used_for_soc_adjustment": efficiency_for_adjustment,
            "max_wheel_power_kW": float(np.max(wheel_power_kw)),
            "max_dc_load_power_kW": float(np.max(dc_load_power_kw)),
        }
    else:
        initial_energy_kwh = initial_soc * battery_capacity_kwh
        final_energy_kwh = final_soc * battery_capacity_kwh
        final_restore_energy_kwh = max(initial_energy_kwh - final_energy_kwh, 0.0)
        intermediate_recharge_count = int(np.sum(plugin_recharge_count))
        intermediate_recharge_energy_kwh = float(np.sum(plugin_recharge_stored_kwh))
        total_soc_neutral_energy_kwh = intermediate_recharge_energy_kwh + final_restore_energy_kwh
        mi_per_kwh = distance_total_mi / total_soc_neutral_energy_kwh if total_soc_neutral_energy_kwh > 0 else np.nan
        mpdge = (
            mi_per_kwh * float(params["diesel_equivalent_kWh_per_gal"])
            if np.isfinite(mi_per_kwh)
            else np.nan
        )
        feasible = total_unmet_kwh <= float(params["unmet_tolerance_kWh"])
        summary = {
            "powertrain": "BEV",
            "native_metric_name": "mi/kWh",
            "native_metric_value": float(mi_per_kwh) if feasible else np.nan,
            "mpdge": float(mpdge) if feasible else np.nan,
            "feasible": bool(feasible),
            "distance_mi": distance_total_mi,
            "unmet_kWh": total_unmet_kwh,
            "soc_initial": initial_soc,
            "soc_final": final_soc,
            "battery_restore_energy_kWh": final_restore_energy_kwh,
            "intermediate_recharge_count": intermediate_recharge_count,
            "intermediate_recharge_energy_kWh": intermediate_recharge_energy_kwh,
            "final_restore_energy_kWh": final_restore_energy_kwh,
            "total_soc_neutral_energy_kWh": total_soc_neutral_energy_kwh,
            # Backward-compatible battery-side aliases retained for old analysis code.
            "intermediate_recharge_stored_kWh": intermediate_recharge_energy_kwh,
            "final_restore_stored_kWh": final_restore_energy_kwh,
            "kWh_per_mile": 1.0 / mi_per_kwh if np.isfinite(mi_per_kwh) and mi_per_kwh > 0 else np.nan,
            "max_wheel_power_kW": float(np.max(wheel_power_kw)),
            "max_dc_load_power_kW": float(np.max(dc_load_power_kw)),
        }

    trace = None
    if return_trace:
        trace = pd.DataFrame(
            {
                "Time (s)": time_s,
                "Vehicle speed (mph)": mph,
                "Wheel power demand (kW)": wheel_power_kw,
                "DC load power demand (kW)": dc_load_power_kw,
                "Total DC energy demand (kWh)": dc_demand_energy_kwh,
                "Auxiliary power (kW)": auxiliary_power_kw,
                "Regen available power (kW)": regen_available_power_kw,
                "Regen net to battery power (kW)": regen_net_power_kw,
                "FC net to battery power (kW)": fc_charge_net_power_kw,
                "Total net battery charge power (kW)": total_charge_net_power_kw,
                "Plug-in recharge event count": plugin_recharge_count,
                "Plug-in recharge energy added to battery (kWh)": plugin_recharge_stored_kwh,
                "Battery discharge to load power (kW)": battery_to_load_kwh * 3600.0 / dt,
                "Battery SOC (prev)": soc_previous,
                "Battery SOC (end)": soc_end,
                "Battery energy end (kWh)": battery_energy_end_kwh,
                "Charging mode (0/1)": charging_mode,
                "FC target power (kW)": fuel_cell_target_kw,
                "FC power output (kW)": fuel_cell_output_kw,
                "FC efficiency (-)": fuel_cell_efficiency,
                "FC energy to load (kWh)": fuel_cell_to_load_kwh,
                "FC energy to battery (kWh)": fuel_cell_to_battery_kwh,
                "H2 consumption (kg)": hydrogen_kg,
                "Distance (mile)": distance_mi,
                "TRUE system unmet energy (kWh)": true_unmet_kwh,
            }
        )

    return {"summary": summary, "trace": trace}


def _inclusive_range(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0 or stop < start:
        raise ValueError("Sweep maximum must be at least the minimum and step must be positive.")
    return np.round(np.arange(start, stop + 1e-12, step), 10)


def run_fcev_grid(
    drive: pd.DataFrame,
    vehicle: dict[str, float],
    params: dict[str, Any],
    masses_kg: list[float],
) -> dict[str, Any]:
    fc_values = _inclusive_range(
        float(params["sweep_fc_min"]),
        float(params["sweep_fc_max"]),
        float(params["sweep_fc_step"]),
    )
    battery_values = _inclusive_range(
        float(params["sweep_battery_min"]),
        float(params["sweep_battery_max"]),
        float(params["sweep_battery_step"]),
    )

    z_by_mass: dict[float, np.ndarray] = {}
    feasible_by_mass: dict[float, np.ndarray] = {}
    rows: list[dict[str, float | bool]] = []

    for mass in masses_kg:
        z = np.full((len(battery_values), len(fc_values)), np.nan)
        feasible_grid = np.zeros_like(z)
        for iy, battery_kwh in enumerate(battery_values):
            for ix, fc_kw in enumerate(fc_values):
                case_vehicle = deepcopy(vehicle)
                case_vehicle["mass_kg"] = float(mass)
                case_params = deepcopy(params)
                case_params["E_bat_cap"] = float(battery_kwh)
                case_params["P_FC_rated"] = float(fc_kw)
                summary = simulate_electric_case(
                    drive,
                    case_vehicle,
                    case_params,
                    powertrain="FCEV",
                    return_trace=False,
                )["summary"]
                if summary["feasible"]:
                    z[iy, ix] = summary["mpdge"]
                    feasible_grid[iy, ix] = 1.0
                rows.append(
                    {
                        "mass_kg": float(mass),
                        "fuel_cell_power_kW": float(fc_kw),
                        "battery_capacity_kWh": float(battery_kwh),
                        "mi_per_kg_H2": float(summary["native_metric_value"]),
                        "MPDGe": float(summary["mpdge"]),
                        "feasible": bool(summary["feasible"]),
                        "unmet_kWh": float(summary["unmet_kWh"]),
                    }
                )
        z_by_mass[float(mass)] = z
        feasible_by_mass[float(mass)] = feasible_grid

    return {
        "x": fc_values,
        "y": battery_values,
        "z_by_mass": z_by_mass,
        "feasible_by_mass": feasible_by_mass,
        "x_label": "Fuel-cell rated power (kW)",
        "y_label": "Battery capacity (kWh)",
        "metric_label": "MPDGe (SOC-adjusted)",
        "table": pd.DataFrame(rows),
    }


def run_bev_grid(
    drive: pd.DataFrame,
    vehicle: dict[str, float],
    params: dict[str, Any],
    masses_kg: list[float],
) -> dict[str, Any]:
    """BEV contour using two parameters already present in the source model.

    X is battery capacity. Y is the regenerative-power multiplier (C-rate-like).
    A motor-power sweep is not used because the uploaded BEV source has no motor
    rated-power limit.
    """
    battery_values = _inclusive_range(
        float(params["sweep_battery_min"]),
        float(params["sweep_battery_max"]),
        float(params["sweep_battery_step"]),
    )
    regen_values = _inclusive_range(
        float(params["sweep_regen_min"]),
        float(params["sweep_regen_max"]),
        float(params["sweep_regen_step"]),
    )

    z_by_mass: dict[float, np.ndarray] = {}
    feasible_by_mass: dict[float, np.ndarray] = {}
    rows: list[dict[str, float | bool]] = []

    for mass in masses_kg:
        z = np.full((len(regen_values), len(battery_values)), np.nan)
        feasible_grid = np.zeros_like(z)
        for iy, regen_multiplier in enumerate(regen_values):
            for ix, battery_kwh in enumerate(battery_values):
                case_vehicle = deepcopy(vehicle)
                case_vehicle["mass_kg"] = float(mass)
                case_params = deepcopy(params)
                case_params["E_bat_cap"] = float(battery_kwh)
                case_params["regen_power_multiplier"] = float(regen_multiplier)
                summary = simulate_electric_case(
                    drive,
                    case_vehicle,
                    case_params,
                    powertrain="BEV",
                    return_trace=False,
                )["summary"]
                if summary["feasible"]:
                    z[iy, ix] = summary["native_metric_value"]
                    feasible_grid[iy, ix] = 1.0
                rows.append(
                    {
                        "mass_kg": float(mass),
                        "battery_capacity_kWh": float(battery_kwh),
                        "regen_power_multiplier": float(regen_multiplier),
                        "mi_per_kWh": float(summary["native_metric_value"]),
                        "MPDGe": float(summary["mpdge"]),
                        "feasible": bool(summary["feasible"]),
                        "unmet_kWh": float(summary["unmet_kWh"]),
                        "intermediate_recharge_count": int(summary["intermediate_recharge_count"]),
                        "intermediate_recharge_energy_kWh": float(summary["intermediate_recharge_energy_kWh"]),
                        "final_restore_energy_kWh": float(summary["final_restore_energy_kWh"]),
                        "total_soc_neutral_energy_kWh": float(summary["total_soc_neutral_energy_kWh"]),
                    }
                )
        z_by_mass[float(mass)] = z
        feasible_by_mass[float(mass)] = feasible_grid

    return {
        "x": battery_values,
        "y": regen_values,
        "z_by_mass": z_by_mass,
        "feasible_by_mass": feasible_by_mass,
        "x_label": "Battery capacity (kWh)",
        "y_label": "Regen power multiplier (kW/kWh)",
        "metric_label": "Energy economy (mi/kWh, SOC-neutral; intermediate recharge accounted)",
        "table": pd.DataFrame(rows),
    }
