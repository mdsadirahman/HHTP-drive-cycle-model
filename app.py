from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from defaults import (
    BEV_PRESETS,
    DIESEL_PRESETS,
    FCEV_PRESETS,
    REFERENCE_LINKS,
    VEHICLE_PRESETS,
)
from drive_cycle import (
    SPEED_CANDIDATES,
    TIME_CANDIDATES,
    cycle_statistics,
    detect_column,
    read_tabular,
    standardize_drive_cycle,
)
from diesel import run_diesel_grid, simulate_diesel
from electric import run_bev_grid, run_fcev_grid, simulate_electric_case
from plotting import (
    plot_battery_power_limits,
    plot_contour_grid,
    plot_diesel_efficiency_curve,
    plot_diesel_torque_curve,
    plot_drive_cycle_trace,
    plot_fuel_cell_efficiency,
    plot_transmission_ratios,
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR
BUILT_IN_CYCLES = {
    # These are the user-supplied default cycles for each vehicle type.
    # Files are stored under short deployment-safe names, while source_file
    # preserves the original filename shown in the Streamlit interface.
    "Refuse truck": {
        "label": "Default NLR Neighborhood Refuse Truck cycle",
        "path": DATA_DIR / "refuse.csv",
        "source_file": "NLR Neighborhood Refuse Truck Cycle.csv",
    },
    "Transit bus": {
        "label": "Default Orange County Bus cycle",
        "path": DATA_DIR / "bus.csv",
        "source_file": "orange county bus.csv",
    },
    "Drayage truck": {
        "label": "Default Drayage cycle",
        "path": DATA_DIR / "drayage.csv",
        "source_file": "drayage_fixed.csv",
    },
    "Long-haul truck": {
        "label": "Default Fleet DNA Long-Haul Maximum High Speed cycle",
        "path": DATA_DIR / "longhaul.csv",
        "source_file": "Fleet DNA Long-Haul Maximum High Speed_(1).csv",
    },
}
VEHICLE_OPTIONS = ["Refuse truck", "Transit bus", "Drayage truck", "Long-haul truck", "Custom vehicle"]
MAX_GRID_CASES = 20_000
MAX_ROW_CASES = 50_000_000

st.set_page_config(page_title="Drive-Cycle Powertrain Comparison", page_icon="🚛", layout="wide")


def _list_text(values: list[Any]) -> str:
    return ", ".join(map(str, values))


def load_vehicle_preset_into_session(vehicle_type: str) -> None:
    """Write every vehicle-dependent preset directly into Streamlit session state.

    Streamlit can preserve browser widget values even when the widget ``value=``
    changes. Writing all selected-vehicle presets in the Vehicle type callback
    guarantees that every displayed vehicle/powertrain field refreshes together.
    Users may edit any field after the callback rerun.
    """
    vehicle_defaults = VEHICLE_PRESETS[vehicle_type]
    diesel_defaults = DIESEL_PRESETS[vehicle_type]
    fcev_defaults = FCEV_PRESETS[vehicle_type]
    bev_defaults = BEV_PRESETS[vehicle_type]

    # General vehicle / mass values. Keep the user's Single/Multiple analysis
    # choice, but refresh all actual values from the selected vehicle preset.
    st.session_state["single_mass_kg"] = float(vehicle_defaults["mass_kg"])
    mass_defaults = list(map(float, vehicle_defaults["mass_defaults"]))
    for idx in range(4):
        st.session_state[f"multi_mass_{idx}"] = mass_defaults[min(idx, len(mass_defaults) - 1)]
    st.session_state["general_crr"] = float(vehicle_defaults["Crr"])
    st.session_state["general_rho"] = float(vehicle_defaults["rho_air"])
    st.session_state["general_cd"] = float(vehicle_defaults["Cd"])
    st.session_state["general_af"] = float(vehicle_defaults["Af_m2"])
    st.session_state["general_grade"] = float(vehicle_defaults["grade_percent"])
    st.session_state["general_wheel_radius"] = float(vehicle_defaults["wheel_radius_m"])

    # Drive cycle follows vehicle type. Clear column selectors so they are
    # re-detected for the newly loaded cycle.
    if vehicle_type in BUILT_IN_CYCLES:
        st.session_state["drive_source"] = BUILT_IN_CYCLES[vehicle_type]["label"]
    else:
        st.session_state.pop("drive_source", None)
    for key in ("drive_upload", "drive_speed_unit", "drive_time_col", "drive_speed_col"):
        st.session_state.pop(key, None)

    diesel_map = {
        "diesel_engine_hp": "engine_rated_power_hp",
        "diesel_final_drive": "final_drive_ratio",
        "diesel_aux": "P_aux_kW_fixed",
        "diesel_hp_min": "sweep_engine_hp_min",
        "diesel_hp_max": "sweep_engine_hp_max",
        "diesel_hp_step": "sweep_engine_hp_step",
        "diesel_fd_min": "sweep_fd_min",
        "diesel_fd_max": "sweep_fd_max",
        "diesel_fd_step": "sweep_fd_step",
        "diesel_eta_drv": "eta_drv",
        "diesel_base_hp": "base_engine_hp",
        "diesel_lhv": "diesel_LHV_MJ_per_gal",
        "diesel_idle": "engine_idle_rpm",
        "diesel_rated_rpm": "engine_rated_rpm",
        "diesel_max_rpm": "engine_max_rpm",
        "diesel_up_rpm": "UPSPEED_RPM_LIMIT",
        "diesel_down_rpm": "DOWNSPEED_RPM_LIMIT",
        "diesel_shift_hyst": "DOWNSHIFT_HYST_MPH",
        "diesel_cutoff": "P_cutoff_kW",
        "diesel_unmet_tol": "UNMET_ENERGY_FRAC_TOL",
        "diesel_strict": "STRICT_FEASIBILITY",
        "diesel_idle_floor": "USE_IDLE_RPM_FLOOR",
        "diesel_normalize": "normalize_torque_curve",
    }
    for widget_key, preset_key in diesel_map.items():
        st.session_state[widget_key] = diesel_defaults[preset_key]
    st.session_state["diesel_gear_ratios"] = _list_text(diesel_defaults["gear_ratios"])
    st.session_state["diesel_shift_speeds"] = _list_text(diesel_defaults["SHIFT_SPEEDS_MPH"])
    st.session_state["diesel_torque_rpm"] = _list_text(diesel_defaults["torque_rpm_points"])
    st.session_state["diesel_torque_nm"] = _list_text(diesel_defaults["torque_nm_points"])
    st.session_state["diesel_eff_load"] = _list_text(diesel_defaults["efficiency_load_pct"])
    st.session_state["diesel_eff_values"] = _list_text(diesel_defaults["efficiency_pct"])

    fcev_map = {
        "fcev_fc_power": "P_FC_rated",
        "fcev_battery": "E_bat_cap",
        "fcev_fc_min": "sweep_fc_min",
        "fcev_fc_max": "sweep_fc_max",
        "fcev_fc_step": "sweep_fc_step",
        "fcev_bat_min": "sweep_battery_min",
        "fcev_bat_max": "sweep_battery_max",
        "fcev_bat_step": "sweep_battery_step",
        "fcev_eta_mot": "eta_mot",
        "fcev_eta_gen": "eta_gen",
        "fcev_h2_lhv": "H2_LHV_MJ_per_kg",
        "fcev_eta_ch": "eta_bat_ch",
        "fcev_eta_dis": "eta_bat_dis",
        "fcev_h2_dge": "h2_kg_per_dge",
        "fcev_aux_stop": "P_aux_stop",
        "fcev_aux_move": "P_aux_move",
        "fcev_unmet_tol": "unmet_tolerance_kWh",
        "fcev_regen_mult": "regen_power_multiplier",
        "fcev_dis_mult": "battery_discharge_multiplier",
        "fcev_soc0": "SOC0",
        "fcev_socmax": "SOC_max",
        "fcev_soc_block": "SOC_discharge_block",
        "fcev_charge_mult": "total_charge_cap_multiplier",
        "fcev_charge_on": "SOC_charge_on",
        "fcev_charge_off": "SOC_charge_off",
        "fcev_band_low": "fc_band_low_frac",
        "fcev_band_high": "fc_band_high_frac",
    }
    for widget_key, preset_key in fcev_map.items():
        st.session_state[widget_key] = fcev_defaults[preset_key]
    st.session_state["fcev_eff_x"] = _list_text(fcev_defaults["eff_x"])
    st.session_state["fcev_eff_y"] = _list_text(fcev_defaults["eff_y"])

    bev_map = {
        "bev_battery": "E_bat_cap",
        "bev_bat_min": "sweep_battery_min",
        "bev_bat_max": "sweep_battery_max",
        "bev_bat_step": "sweep_battery_step",
        "bev_regen_min": "sweep_regen_min",
        "bev_regen_max": "sweep_regen_max",
        "bev_regen_step": "sweep_regen_step",
        "bev_eta_mot": "eta_mot",
        "bev_eta_gen": "eta_gen",
        "bev_eta_ch": "eta_bat_ch",
        "bev_eta_dis": "eta_bat_dis",
        "bev_aux_stop": "P_aux_stop",
        "bev_aux_move": "P_aux_move",
        "bev_unmet_tol": "unmet_tolerance_kWh",
        "bev_regen_mult": "regen_power_multiplier",
        "bev_dis_mult": "battery_discharge_multiplier",
        "bev_dge_kwh": "diesel_equivalent_kWh_per_gal",
        "bev_soc0": "SOC0",
        "bev_socmax": "SOC_max",
        "bev_soc_block": "SOC_discharge_block",
        "bev_charge_mult": "total_charge_cap_multiplier",
        "bev_charge_on": "SOC_charge_on",
        "bev_charge_off": "SOC_charge_off",
    }
    for widget_key, preset_key in bev_map.items():
        st.session_state[widget_key] = bev_defaults[preset_key]

    st.session_state["_active_vehicle_type"] = vehicle_type


def on_vehicle_type_change() -> None:
    load_vehicle_preset_into_session(st.session_state["vehicle_type"])


def reset_all_defaults() -> None:
    """Restore the currently selected vehicle's complete preset."""
    vehicle_type = st.session_state.get("vehicle_type", VEHICLE_OPTIONS[0])
    mass_mode = st.session_state.get("mass_mode", "Single mass")
    mass_count = st.session_state.get("mass_count", 4)
    selected_powertrains = st.session_state.get("selected_powertrains", ["Diesel", "FCEV", "BEV"])
    for key in list(st.session_state.keys()):
        if key not in {"vehicle_type", "mass_mode", "mass_count", "selected_powertrains"}:
            del st.session_state[key]
    st.session_state["vehicle_type"] = vehicle_type
    st.session_state["mass_mode"] = mass_mode
    st.session_state["mass_count"] = mass_count
    st.session_state["selected_powertrains"] = selected_powertrains
    load_vehicle_preset_into_session(vehicle_type)


def parse_float_list(text: str, fallback: list[float]) -> tuple[list[float], str | None]:
    try:
        values = [float(item.strip()) for item in text.replace(";", ",").split(",") if item.strip()]
        if not values:
            raise ValueError("No numeric values were entered.")
        return values, None
    except Exception as exc:
        return list(map(float, fallback)), str(exc)


def signature(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def mass_inputs(vehicle_defaults: dict[str, Any]) -> tuple[str, list[float], list[str]]:
    errors: list[str] = []
    mode = st.radio("Mass analysis", ["Single mass", "Multiple masses"], horizontal=True, key="mass_mode")
    if mode == "Single mass":
        mass = st.number_input(
            "Vehicle mass (kg)",
            min_value=1000.0,
            max_value=100000.0,
            value=float(vehicle_defaults["mass_kg"]),
            step=500.0,
            key="single_mass_kg",
        )
        return mode, [float(mass)], errors

    count = int(st.select_slider("Number of masses", options=[2, 3, 4], value=4, key="mass_count"))
    defaults = list(map(float, vehicle_defaults["mass_defaults"]))
    if len(defaults) < count:
        defaults.extend([defaults[-1]] * (count - len(defaults)))
    columns = st.columns(count)
    masses: list[float] = []
    for idx in range(count):
        with columns[idx]:
            value = st.number_input(
                f"Mass {idx + 1} (kg)",
                min_value=1000.0,
                max_value=100000.0,
                value=float(defaults[idx]),
                step=500.0,
                key=f"multi_mass_{idx}",
            )
            masses.append(float(value))
    if len(set(masses)) != len(masses):
        errors.append("Multiple-mass values must be unique so each contour panel has a unique mass.")
    return mode, masses, errors


def general_vehicle_inputs(vehicle_type: str) -> tuple[list[float], dict[str, float], list[str]]:
    defaults = VEHICLE_PRESETS[vehicle_type]
    st.subheader("General vehicle inputs")
    st.caption(
        "The same vehicle-input fields are used for every vehicle. Selecting a vehicle loads its own preset values; "
        "all fields remain editable for user-defined cases."
    )
    st.caption(defaults["source_note"])
    _, masses, errors = mass_inputs(defaults)

    col1, col2, col3 = st.columns(3)
    with col1:
        crr = st.number_input(
            "Rolling resistance coefficient", min_value=0.0, max_value=0.05,
            value=float(defaults["Crr"]), step=0.0001, format="%.4f", key="general_crr",
        )
        cd = st.number_input(
            "Drag coefficient", min_value=0.0, max_value=2.0,
            value=float(defaults["Cd"]), step=0.01, key="general_cd",
        )
    with col2:
        frontal_area = st.number_input(
            "Frontal area (m²)", min_value=0.1, max_value=30.0,
            value=float(defaults["Af_m2"]), step=0.1, key="general_af",
        )
        air_density = st.number_input(
            "Air density (kg/m³)", min_value=0.5, max_value=2.0,
            value=float(defaults["rho_air"]), step=0.01, key="general_rho",
        )
    with col3:
        grade_percent = st.number_input(
            "Road grade (%)", min_value=-20.0, max_value=20.0,
            value=float(defaults["grade_percent"]), step=0.1, key="general_grade",
        )
        wheel_radius = st.number_input(
            "Wheel radius (m)", min_value=0.1, max_value=1.5,
            value=float(defaults["wheel_radius_m"]), step=0.01, key="general_wheel_radius",
            help="Used directly by the Diesel transmission model.",
        )

    vehicle = {
        "mass_kg": float(masses[0]),
        "Crr": float(crr),
        "rho_air": float(air_density),
        "Cd": float(cd),
        "Af_m2": float(frontal_area),
        "grade_percent": float(grade_percent),
        "wheel_radius_m": float(wheel_radius),
    }
    return masses, vehicle, errors


def render_diesel_reference(vehicle_type: str, defaults: dict[str, Any]) -> None:
    st.markdown(f"**Preset drivetrain:** {defaults['engine_model']} + {defaults['transmission_model']}")
    if vehicle_type == "Custom vehicle":
        st.caption("Custom starts from the Refuse preset. Replace any engine/transmission setting below as needed.")
        return
    ref = REFERENCE_LINKS[vehicle_type]
    st.markdown(
        f"References: [engine specification]({ref['engine_url']}) · "
        f"[transmission/product reference]({ref['transmission_url']}) · "
        f"[gear-ratio reference]({ref['ratio_url']})"
    )
    st.caption(ref["note"])


def diesel_inputs(vehicle_type: str) -> tuple[dict[str, Any], list[str]]:
    defaults = DIESEL_PRESETS[vehicle_type]
    errors: list[str] = []
    st.subheader("Diesel powertrain inputs")
    render_diesel_reference(vehicle_type, defaults)

    c1, c2, c3 = st.columns(3)
    with c1:
        engine_hp = st.number_input(
            "Nominal engine power (hp)", min_value=50.0, max_value=2000.0,
            value=float(defaults["engine_rated_power_hp"]), step=10.0, key="diesel_engine_hp",
        )
    with c2:
        final_drive = st.number_input(
            "Nominal final-drive ratio", min_value=1.0, max_value=10.0,
            value=float(defaults["final_drive_ratio"]), step=0.05, key="diesel_final_drive",
        )
    with c3:
        auxiliary_power = st.number_input(
            "Fixed auxiliary power (kW)", min_value=0.0, max_value=200.0,
            value=float(defaults["P_aux_kW_fixed"]), step=1.0, key="diesel_aux",
        )

    st.markdown("**Contour sweep**")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        hp_min = st.number_input("Engine min (hp)", value=float(defaults["sweep_engine_hp_min"]), step=10.0, key="diesel_hp_min")
    with s2:
        hp_max = st.number_input("Engine max (hp)", value=float(defaults["sweep_engine_hp_max"]), step=10.0, key="diesel_hp_max")
    with s3:
        hp_step = st.number_input("Engine step (hp)", min_value=1.0, value=float(defaults["sweep_engine_hp_step"]), step=1.0, key="diesel_hp_step")
    with s4:
        fd_min = st.number_input("Final-drive min", value=float(defaults["sweep_fd_min"]), step=0.05, key="diesel_fd_min")
    with s5:
        fd_max = st.number_input("Final-drive max", value=float(defaults["sweep_fd_max"]), step=0.05, key="diesel_fd_max")
    with s6:
        fd_step = st.number_input("Final-drive step", min_value=0.01, value=float(defaults["sweep_fd_step"]), step=0.05, key="diesel_fd_step")

    params = deepcopy(defaults)
    params.update({
        "engine_rated_power_hp": float(engine_hp),
        "final_drive_ratio": float(final_drive),
        "P_aux_kW_fixed": float(auxiliary_power),
        "sweep_engine_hp_min": float(hp_min),
        "sweep_engine_hp_max": float(hp_max),
        "sweep_engine_hp_step": float(hp_step),
        "sweep_fd_min": float(fd_min),
        "sweep_fd_max": float(fd_max),
        "sweep_fd_step": float(fd_step),
    })
    if hp_max < hp_min:
        errors.append("Diesel engine sweep maximum must be at least the minimum.")
    if fd_max < fd_min:
        errors.append("Diesel final-drive sweep maximum must be at least the minimum.")

    with st.expander("Advanced engine and transmission settings"):
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            params["eta_drv"] = float(st.number_input("Driveline efficiency", 0.1, 1.0, float(defaults["eta_drv"]), 0.01, key="diesel_eta_drv"))
            params["base_engine_hp"] = float(st.number_input("Base torque-curve rating (hp)", 1.0, 2000.0, float(defaults["base_engine_hp"]), 10.0, key="diesel_base_hp"))
            params["diesel_LHV_MJ_per_gal"] = float(st.number_input("Diesel LHV (MJ/gal)", 1.0, 300.0, float(defaults["diesel_LHV_MJ_per_gal"]), 0.1, key="diesel_lhv"))
        with a2:
            params["engine_idle_rpm"] = float(st.number_input("Engine idle speed (rpm)", 100.0, 2000.0, float(defaults["engine_idle_rpm"]), 25.0, key="diesel_idle"))
            params["engine_rated_rpm"] = float(st.number_input("Engine rated speed (rpm)", 500.0, 5000.0, float(defaults["engine_rated_rpm"]), 50.0, key="diesel_rated_rpm"))
            params["engine_max_rpm"] = float(st.number_input("Maximum engine speed (rpm)", 500.0, 5000.0, float(defaults["engine_max_rpm"]), 50.0, key="diesel_max_rpm"))
        with a3:
            params["UPSPEED_RPM_LIMIT"] = float(st.number_input("Upshift RPM limit", 500.0, 5000.0, float(defaults["UPSPEED_RPM_LIMIT"]), 50.0, key="diesel_up_rpm"))
            params["DOWNSPEED_RPM_LIMIT"] = float(st.number_input("Downshift RPM limit", 100.0, 3000.0, float(defaults["DOWNSPEED_RPM_LIMIT"]), 25.0, key="diesel_down_rpm"))
            params["DOWNSHIFT_HYST_MPH"] = float(st.number_input("Downshift hysteresis (mph)", 0.0, 20.0, float(defaults["DOWNSHIFT_HYST_MPH"]), 0.5, key="diesel_shift_hyst"))
        with a4:
            params["P_cutoff_kW"] = float(st.number_input("Fuel cutoff power (kW)", 0.0, 100.0, float(defaults["P_cutoff_kW"]), 0.1, key="diesel_cutoff"))
            params["UNMET_ENERGY_FRAC_TOL"] = float(st.number_input("Unmet-energy tolerance", 0.0, 1.0, float(defaults["UNMET_ENERGY_FRAC_TOL"]), 0.001, format="%.4f", key="diesel_unmet_tol"))
            params["STRICT_FEASIBILITY"] = bool(st.checkbox("Strict feasibility (max unmet ≤ 5 kW)", value=bool(defaults["STRICT_FEASIBILITY"]), key="diesel_strict"))
            params["USE_IDLE_RPM_FLOOR"] = bool(st.checkbox("Use idle-RPM floor / launch-slip approximation", value=bool(defaults["USE_IDLE_RPM_FLOOR"]), key="diesel_idle_floor"))
            params["normalize_torque_curve"] = bool(st.checkbox("Normalize torque curve to stated base hp", value=bool(defaults["normalize_torque_curve"]), key="diesel_normalize"))

        gear_text = st.text_input("Gear ratios, comma separated", value=", ".join(map(str, defaults["gear_ratios"])), key="diesel_gear_ratios")
        shift_text = st.text_input("Shift-speed thresholds (mph), comma separated", value=", ".join(map(str, defaults["SHIFT_SPEEDS_MPH"])), key="diesel_shift_speeds")
        rpm_text = st.text_input("Torque-curve RPM points", value=", ".join(map(str, defaults["torque_rpm_points"])), key="diesel_torque_rpm")
        torque_text = st.text_input("Torque-curve values (N·m)", value=", ".join(map(str, defaults["torque_nm_points"])), key="diesel_torque_nm")
        load_text = st.text_input("Engine-efficiency load points (%)", value=", ".join(map(str, defaults["efficiency_load_pct"])), key="diesel_eff_load")
        efficiency_text = st.text_input("Engine-efficiency values (%)", value=", ".join(map(str, defaults["efficiency_pct"])), key="diesel_eff_values")

        params["gear_ratios"], err = parse_float_list(gear_text, defaults["gear_ratios"])
        if err:
            errors.append(f"Gear ratios: {err}")
        params["SHIFT_SPEEDS_MPH"], err = parse_float_list(shift_text, defaults["SHIFT_SPEEDS_MPH"])
        if err:
            errors.append(f"Shift speeds: {err}")
        params["torque_rpm_points"], err = parse_float_list(rpm_text, defaults["torque_rpm_points"])
        if err:
            errors.append(f"Torque RPM points: {err}")
        params["torque_nm_points"], err = parse_float_list(torque_text, defaults["torque_nm_points"])
        if err:
            errors.append(f"Torque values: {err}")
        params["efficiency_load_pct"], err = parse_float_list(load_text, defaults["efficiency_load_pct"])
        if err:
            errors.append(f"Efficiency load points: {err}")
        params["efficiency_pct"], err = parse_float_list(efficiency_text, defaults["efficiency_pct"])
        if err:
            errors.append(f"Efficiency values: {err}")

        if len(params["gear_ratios"]) != len(params["SHIFT_SPEEDS_MPH"]):
            errors.append("Gear-ratio and shift-speed arrays must have the same length.")
        if len(params["torque_rpm_points"]) != len(params["torque_nm_points"]):
            errors.append("Torque RPM and torque-value arrays must have the same length.")
        if len(params["efficiency_load_pct"]) != len(params["efficiency_pct"]):
            errors.append("Engine-efficiency load and value arrays must have the same length.")
        if len(params["torque_rpm_points"]) > 1 and np.any(np.diff(params["torque_rpm_points"]) <= 0):
            errors.append("Torque-curve RPM points must be strictly increasing.")
        if len(params["efficiency_load_pct"]) > 1 and np.any(np.diff(params["efficiency_load_pct"]) <= 0):
            errors.append("Engine-efficiency load points must be strictly increasing.")

        p1, p2, p3 = st.columns(3)
        with p1:
            fig = plot_diesel_torque_curve(params)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with p2:
            fig = plot_diesel_efficiency_curve(params)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with p3:
            fig = plot_transmission_ratios(params)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.caption(
            "Transmission model note: published mechanical gear ratios are used. Torque-converter multiplication/slip, lockup strategy, "
            "and proprietary shift-control logic are not explicitly modeled."
        )
    return params, errors


def fcev_inputs(vehicle_type: str) -> tuple[dict[str, Any], list[str]]:
    defaults = FCEV_PRESETS[vehicle_type]
    errors: list[str] = []
    st.subheader("FCEV powertrain inputs")
    if vehicle_type == "Transit bus":
        st.caption("No separate Bus FCEV notebook was supplied; this preset keeps the existing FCEV logic with Bus-style auxiliaries. All inputs are editable.")

    c1, c2 = st.columns(2)
    with c1:
        fc_power = st.number_input("Nominal fuel-cell rated power (kW)", 0.0, 2000.0, float(defaults["P_FC_rated"]), 10.0, key="fcev_fc_power")
    with c2:
        battery_capacity = st.number_input("Nominal battery capacity (kWh)", 1.0, 2000.0, float(defaults["E_bat_cap"]), 10.0, key="fcev_battery")

    st.markdown("**Contour sweep**")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        fc_min = st.number_input("FC min (kW)", value=float(defaults["sweep_fc_min"]), step=10.0, key="fcev_fc_min")
    with s2:
        fc_max = st.number_input("FC max (kW)", value=float(defaults["sweep_fc_max"]), step=10.0, key="fcev_fc_max")
    with s3:
        fc_step = st.number_input("FC step (kW)", min_value=1.0, value=float(defaults["sweep_fc_step"]), step=1.0, key="fcev_fc_step")
    with s4:
        bat_min = st.number_input("Battery min (kWh)", value=float(defaults["sweep_battery_min"]), step=10.0, key="fcev_bat_min")
    with s5:
        bat_max = st.number_input("Battery max (kWh)", value=float(defaults["sweep_battery_max"]), step=10.0, key="fcev_bat_max")
    with s6:
        bat_step = st.number_input("Battery step (kWh)", min_value=1.0, value=float(defaults["sweep_battery_step"]), step=1.0, key="fcev_bat_step")

    params = deepcopy(defaults)
    params.update({
        "P_FC_rated": float(fc_power), "E_bat_cap": float(battery_capacity),
        "sweep_fc_min": float(fc_min), "sweep_fc_max": float(fc_max), "sweep_fc_step": float(fc_step),
        "sweep_battery_min": float(bat_min), "sweep_battery_max": float(bat_max), "sweep_battery_step": float(bat_step),
    })
    if fc_max < fc_min:
        errors.append("FCEV fuel-cell sweep maximum must be at least the minimum.")
    if bat_max < bat_min:
        errors.append("FCEV battery sweep maximum must be at least the minimum.")

    with st.expander("Advanced fuel-cell and battery settings"):
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            params["eta_mot"] = float(st.number_input("Motor efficiency", 0.1, 1.0, float(defaults["eta_mot"]), 0.01, key="fcev_eta_mot"))
            params["eta_gen"] = float(st.number_input("Generator efficiency", 0.1, 1.0, float(defaults["eta_gen"]), 0.01, key="fcev_eta_gen"))
            params["H2_LHV_MJ_per_kg"] = float(st.number_input("Hydrogen LHV (MJ/kg)", 1.0, 300.0, float(defaults["H2_LHV_MJ_per_kg"]), 1.0, key="fcev_h2_lhv"))
        with e2:
            params["eta_bat_ch"] = float(st.number_input("Battery charge efficiency", 0.1, 1.0, float(defaults["eta_bat_ch"]), 0.01, key="fcev_eta_ch"))
            params["eta_bat_dis"] = float(st.number_input("Battery discharge efficiency", 0.1, 1.0, float(defaults["eta_bat_dis"]), 0.01, key="fcev_eta_dis"))
            params["h2_kg_per_dge"] = float(st.number_input("Hydrogen kg per DGE", 0.1, 5.0, float(defaults["h2_kg_per_dge"]), 0.01, key="fcev_h2_dge"))
        with e3:
            params["P_aux_stop"] = float(st.number_input("Auxiliary power while stopped (kW)", 0.0, 200.0, float(defaults["P_aux_stop"]), 1.0, key="fcev_aux_stop"))
            params["P_aux_move"] = float(st.number_input("Auxiliary power while moving (kW)", 0.0, 200.0, float(defaults["P_aux_move"]), 1.0, key="fcev_aux_move"))
            params["unmet_tolerance_kWh"] = float(st.number_input("Unmet-energy tolerance (kWh)", 0.0, 10.0, float(defaults["unmet_tolerance_kWh"]), 1e-6, format="%.6g", key="fcev_unmet_tol"))
        with e4:
            params["regen_power_multiplier"] = float(st.number_input("Regen power multiplier (kW/kWh)", 0.0, 10.0, float(defaults["regen_power_multiplier"]), 0.1, key="fcev_regen_mult"))
            params["battery_discharge_multiplier"] = float(st.number_input("Battery discharge multiplier", 0.0, 10.0, float(defaults["battery_discharge_multiplier"]), 0.1, key="fcev_dis_mult"))

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            params["SOC0"] = float(st.number_input("Initial SOC", 0.0, 1.0, float(defaults["SOC0"]), 0.01, key="fcev_soc0"))
            params["SOC_max"] = float(st.number_input("Maximum SOC", 0.0, 1.0, float(defaults["SOC_max"]), 0.01, key="fcev_socmax"))
        with b2:
            params["SOC_discharge_block"] = float(st.number_input("Discharge-block SOC", 0.0, 1.0, float(defaults["SOC_discharge_block"]), 0.01, key="fcev_soc_block"))
            params["total_charge_cap_multiplier"] = float(st.number_input("Total charge multiplier", 0.0, 10.0, float(defaults["total_charge_cap_multiplier"]), 0.1, key="fcev_charge_mult"))
        with b3:
            params["SOC_charge_on"] = float(st.number_input("FC charging turns on at SOC", 0.0, 1.0, float(defaults["SOC_charge_on"]), 0.01, key="fcev_charge_on"))
            params["SOC_charge_off"] = float(st.number_input("FC charging turns off at SOC", 0.0, 1.0, float(defaults["SOC_charge_off"]), 0.01, key="fcev_charge_off"))
        with b4:
            params["fc_band_low_frac"] = float(st.number_input("FC low-band fraction", 0.0, 1.0, float(defaults["fc_band_low_frac"]), 0.01, key="fcev_band_low"))
            params["fc_band_high_frac"] = float(st.number_input("FC high-band fraction", 0.0, 1.0, float(defaults["fc_band_high_frac"]), 0.01, key="fcev_band_high"))

        load_text = st.text_input("Fuel-cell efficiency load fractions", value=", ".join(map(str, defaults["eff_x"])), key="fcev_eff_x")
        efficiency_text = st.text_input("Fuel-cell efficiency values", value=", ".join(map(str, defaults["eff_y"])), key="fcev_eff_y")
        params["eff_x"], err = parse_float_list(load_text, defaults["eff_x"])
        if err:
            errors.append(f"Fuel-cell load points: {err}")
        params["eff_y"], err = parse_float_list(efficiency_text, defaults["eff_y"])
        if err:
            errors.append(f"Fuel-cell efficiency values: {err}")
        if len(params["eff_x"]) != len(params["eff_y"]):
            errors.append("Fuel-cell efficiency load and value arrays must have equal length.")
        if len(params["eff_x"]) > 1 and np.any(np.diff(params["eff_x"]) <= 0):
            errors.append("Fuel-cell efficiency load fractions must be strictly increasing.")
        if params["fc_band_low_frac"] > params["fc_band_high_frac"]:
            errors.append("FC low-band fraction cannot exceed the high-band fraction.")
        if params["SOC_charge_on"] > params["SOC_charge_off"]:
            errors.append("FC charging-on SOC cannot exceed charging-off SOC.")
        if params["SOC0"] > params["SOC_max"]:
            errors.append("Initial SOC cannot exceed maximum SOC.")

        p1, p2 = st.columns(2)
        with p1:
            fig = plot_fuel_cell_efficiency(params)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with p2:
            fig = plot_battery_power_limits(params, "FCEV battery power limits")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    return params, errors


def bev_inputs(vehicle_type: str) -> tuple[dict[str, Any], list[str]]:
    defaults = BEV_PRESETS[vehicle_type]
    errors: list[str] = []
    st.subheader("BEV powertrain inputs")

    battery_capacity = st.number_input(
        "Nominal battery capacity (kWh)", min_value=1.0, max_value=5000.0,
        value=float(defaults["E_bat_cap"]), step=10.0, key="bev_battery",
    )
    st.caption("The source BEV model has no motor rated-power limit; no motor-power sweep is introduced.")
    st.info(
        "BEV recharge rule: if SOC reaches the discharge-block floor, the model assumes an instantaneous plug-in recharge "
        "back to the initial SOC and continues the same drive cycle. Charging time is not modeled. Reported mi/kWh preserves "
        "the original battery-side SOC-neutral method: intermediate recharge energy plus the final battery energy needed to restore "
        "the initial SOC are counted once. Battery charge efficiency remains part of regen/internal battery charging only."
    )

    st.markdown("**Contour sweep**")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        bat_min = st.number_input("Battery min (kWh)", value=float(defaults["sweep_battery_min"]), step=10.0, key="bev_bat_min")
    with s2:
        bat_max = st.number_input("Battery max (kWh)", value=float(defaults["sweep_battery_max"]), step=10.0, key="bev_bat_max")
    with s3:
        bat_step = st.number_input("Battery step (kWh)", min_value=1.0, value=float(defaults["sweep_battery_step"]), step=1.0, key="bev_bat_step")
    with s4:
        regen_min = st.number_input("Regen multiplier min", value=float(defaults["sweep_regen_min"]), step=0.1, key="bev_regen_min")
    with s5:
        regen_max = st.number_input("Regen multiplier max", value=float(defaults["sweep_regen_max"]), step=0.1, key="bev_regen_max")
    with s6:
        regen_step = st.number_input("Regen multiplier step", min_value=0.01, value=float(defaults["sweep_regen_step"]), step=0.05, key="bev_regen_step")

    params = deepcopy(defaults)
    params.update({
        "E_bat_cap": float(battery_capacity),
        "sweep_battery_min": float(bat_min), "sweep_battery_max": float(bat_max), "sweep_battery_step": float(bat_step),
        "sweep_regen_min": float(regen_min), "sweep_regen_max": float(regen_max), "sweep_regen_step": float(regen_step),
    })
    if bat_max < bat_min:
        errors.append("BEV battery sweep maximum must be at least the minimum.")
    if regen_max < regen_min:
        errors.append("BEV regen sweep maximum must be at least the minimum.")

    with st.expander("Advanced motor and battery settings"):
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            params["eta_mot"] = float(st.number_input("Motor efficiency", 0.1, 1.0, float(defaults["eta_mot"]), 0.01, key="bev_eta_mot"))
            params["eta_gen"] = float(st.number_input("Generator efficiency", 0.1, 1.0, float(defaults["eta_gen"]), 0.01, key="bev_eta_gen"))
        with e2:
            params["eta_bat_ch"] = float(st.number_input("Battery charge efficiency", 0.1, 1.0, float(defaults["eta_bat_ch"]), 0.01, key="bev_eta_ch"))
            params["eta_bat_dis"] = float(st.number_input("Battery discharge efficiency", 0.1, 1.0, float(defaults["eta_bat_dis"]), 0.01, key="bev_eta_dis"))
        with e3:
            params["P_aux_stop"] = float(st.number_input("Auxiliary power while stopped (kW)", 0.0, 200.0, float(defaults["P_aux_stop"]), 1.0, key="bev_aux_stop"))
            params["P_aux_move"] = float(st.number_input("Auxiliary power while moving (kW)", 0.0, 200.0, float(defaults["P_aux_move"]), 1.0, key="bev_aux_move"))
            params["unmet_tolerance_kWh"] = float(st.number_input("Unmet-energy tolerance (kWh)", 0.0, 10.0, float(defaults["unmet_tolerance_kWh"]), 1e-6, format="%.6g", key="bev_unmet_tol"))
        with e4:
            params["regen_power_multiplier"] = float(st.number_input("Nominal regen multiplier", 0.0, 10.0, float(defaults["regen_power_multiplier"]), 0.1, key="bev_regen_mult"))
            params["battery_discharge_multiplier"] = float(st.number_input("Battery discharge multiplier", 0.0, 10.0, float(defaults["battery_discharge_multiplier"]), 0.1, key="bev_dis_mult"))
            params["diesel_equivalent_kWh_per_gal"] = float(st.number_input("Diesel-equivalent energy (kWh/DGE)", 1.0, 100.0, float(defaults["diesel_equivalent_kWh_per_gal"]), 0.01, key="bev_dge_kwh"))

        b1, b2, b3 = st.columns(3)
        with b1:
            params["SOC0"] = float(st.number_input("Initial SOC", 0.0, 1.0, float(defaults["SOC0"]), 0.01, key="bev_soc0"))
            params["SOC_max"] = float(st.number_input("Maximum SOC", 0.0, 1.0, float(defaults["SOC_max"]), 0.01, key="bev_socmax"))
        with b2:
            params["SOC_discharge_block"] = float(st.number_input("Discharge-block SOC", 0.0, 1.0, float(defaults["SOC_discharge_block"]), 0.01, key="bev_soc_block"))
            params["total_charge_cap_multiplier"] = float(st.number_input("Total charge multiplier", 0.0, 10.0, float(defaults["total_charge_cap_multiplier"]), 0.1, key="bev_charge_mult"))
        with b3:
            params["SOC_charge_on"] = float(st.number_input("Charging-mode on SOC", 0.0, 1.0, float(defaults["SOC_charge_on"]), 0.01, key="bev_charge_on"))
            params["SOC_charge_off"] = float(st.number_input("Charging-mode off SOC", 0.0, 1.0, float(defaults["SOC_charge_off"]), 0.01, key="bev_charge_off"))
        if params["SOC0"] > params["SOC_max"]:
            errors.append("Initial SOC cannot exceed maximum SOC.")
        if params["SOC0"] <= params["SOC_discharge_block"]:
            errors.append("For BEV plug-in recharge, initial SOC must be greater than discharge-block SOC.")

        fig = plot_battery_power_limits(params, "BEV battery power limits")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    return params, errors


def load_drive_cycle_ui(vehicle_type: str) -> tuple[pd.DataFrame | None, dict[str, float] | None, str | None, str | None]:
    st.subheader("Drive cycle")
    options: list[str] = []
    built_in_map: dict[str, dict[str, Any]] = {}

    if vehicle_type in BUILT_IN_CYCLES:
        info = BUILT_IN_CYCLES[vehicle_type]
        if info["path"].exists():
            options.append(info["label"])
            built_in_map[info["label"]] = info
    elif vehicle_type == "Custom vehicle":
        for info in BUILT_IN_CYCLES.values():
            if info["path"].exists():
                options.append(info["label"])
                built_in_map[info["label"]] = info

    options.append("Upload custom drive cycle")
    source = st.radio("Drive-cycle source", options, horizontal=True, key="drive_source")

    try:
        if source in built_in_map:
            info = built_in_map[source]
            raw = read_tabular(info["path"])
            speed_unit = "mph"
            cycle_name = source
            st.caption(f"Default file: `{info['source_file']}`")
        else:
            uploaded = st.file_uploader("Upload CSV, XLS, or XLSX", type=["csv", "xls", "xlsx"], key="drive_upload")
            if uploaded is None:
                st.info("Upload a drive-cycle file to continue.")
                return None, None, None, None
            raw = read_tabular(uploaded)
            speed_unit = st.selectbox("Uploaded speed unit", ["mph", "km/h", "m/s"], key="drive_speed_unit")
            cycle_name = getattr(uploaded, "name", "Uploaded drive cycle")

        columns = list(raw.columns)
        detected_time = detect_column(columns, TIME_CANDIDATES)
        detected_speed = detect_column(columns, SPEED_CANDIDATES)
        time_index = columns.index(detected_time) if detected_time in columns else 0
        speed_index = columns.index(detected_speed) if detected_speed in columns else min(1, len(columns) - 1)
        c1, c2 = st.columns(2)
        with c1:
            time_col = st.selectbox("Time column", columns, index=time_index, key="drive_time_col")
        with c2:
            speed_col = st.selectbox("Speed column", columns, index=speed_index, key="drive_speed_col")

        drive = standardize_drive_cycle(raw, time_col, speed_col, speed_unit=speed_unit)
        stats = cycle_statistics(drive)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows", f"{int(stats['rows']):,}")
        m2.metric("Duration", f"{stats['duration_s']:.0f} s")
        m3.metric("Distance", f"{stats['distance_mi']:.3f} mi")
        m4.metric("Maximum speed", f"{stats['max_speed_mph']:.1f} mph")
        m5.metric("Timestep", f"{stats['dt_s']:.3g} s")
        with st.expander("Preview uploaded/default data"):
            st.dataframe(raw.head(20), use_container_width=True)

        drive_hash = hashlib.sha256(pd.util.hash_pandas_object(drive, index=True).values.tobytes()).hexdigest()
        return drive, stats, drive_hash, cycle_name
    except Exception as exc:
        st.error(f"Drive-cycle error: {exc}")
        return None, None, None, None


def _range_count(start: float, stop: float, step: float) -> int:
    if step <= 0 or stop < start:
        return 0
    return int(np.floor((stop - start) / step + 1e-9)) + 1


def grid_case_count(powertrain: str, params: dict[str, Any], mass_count: int) -> int:
    if powertrain == "Diesel":
        return mass_count * _range_count(params["sweep_engine_hp_min"], params["sweep_engine_hp_max"], params["sweep_engine_hp_step"]) * _range_count(params["sweep_fd_min"], params["sweep_fd_max"], params["sweep_fd_step"])
    if powertrain == "FCEV":
        return mass_count * _range_count(params["sweep_fc_min"], params["sweep_fc_max"], params["sweep_fc_step"]) * _range_count(params["sweep_battery_min"], params["sweep_battery_max"], params["sweep_battery_step"])
    return mass_count * _range_count(params["sweep_battery_min"], params["sweep_battery_max"], params["sweep_battery_step"]) * _range_count(params["sweep_regen_min"], params["sweep_regen_max"], params["sweep_regen_step"])


def render_results(results: dict[str, Any], current_signature: str) -> None:
    st.divider()
    st.header("Results")
    st.caption(f"Vehicle: {results['vehicle_type']} · Drive cycle: {results.get('cycle_name', 'Unknown')}")
    if results.get("signature") != current_signature:
        st.warning("Inputs have changed since the last run. Press Run simulation again to update the results below.")

    summaries = []
    for powertrain, package in results["powertrains"].items():
        summary = package["detail"]["summary"]
        summaries.append({
            "Powertrain": powertrain,
            "Native metric": summary["native_metric_name"],
            "Value": summary["native_metric_value"],
            "MPDGe": summary["mpdge"],
            "Feasible": summary["feasible"],
            "Unmet energy (kWh)": summary.get("unmet_kWh", np.nan),
        })
    st.subheader("Powertrain comparison at the representative mass")
    st.dataframe(pd.DataFrame(summaries), use_container_width=True, hide_index=True)

    st.subheader("Drive cycle, demand, power split, and SOC")
    st.caption(f"Detailed time-series figures use the first selected mass: {results['masses'][0]:,.0f} kg.")
    for powertrain, package in results["powertrains"].items():
        with st.expander(f"{powertrain} time-series results", expanded=True):
            summary = package["detail"]["summary"]
            metric_cols = st.columns(4)
            native = summary["native_metric_value"]
            metric_cols[0].metric(summary["native_metric_name"], "N/A" if not np.isfinite(native) else f"{native:.4f}")
            mpdge = summary["mpdge"]
            metric_cols[1].metric("MPDGe", "N/A" if not np.isfinite(mpdge) else f"{mpdge:.3f}")
            metric_cols[2].metric("Feasible", "Yes" if summary["feasible"] else "No")
            metric_cols[3].metric("Unmet energy", f"{summary.get('unmet_kWh', 0.0):.6g} kWh")
            if powertrain == "BEV":
                recharge_cols = st.columns(4)
                recharge_cols[0].metric("Intermediate plug-in recharges", f"{int(summary.get('intermediate_recharge_count', 0))}")
                recharge_cols[1].metric("Intermediate recharge energy", f"{summary.get('intermediate_recharge_energy_kWh', 0.0):.3f} kWh")
                recharge_cols[2].metric("Final SOC restoration", f"{summary.get('final_restore_energy_kWh', 0.0):.3f} kWh")
                recharge_cols[3].metric("Total SOC-neutral energy", f"{summary.get('total_soc_neutral_energy_kWh', 0.0):.3f} kWh")
                st.caption(
                    "Charging time is not included. Each intermediate recharge returns the battery from the discharge-block SOC "
                    "to the selected initial SOC. Recharge/restoration energy is counted on the same battery-energy basis as the "
                    "original SOC-neutral BEV calculation; no extra plug-in/grid efficiency correction is applied."
                )
            fig = plot_drive_cycle_trace(package["detail"]["trace"], powertrain)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.subheader("Mass contour results")
    for powertrain, package in results["powertrains"].items():
        st.markdown(f"### {powertrain}")
        grid = package["grid"]
        finite_values = []
        for mass in results["masses"]:
            z = np.asarray(grid["z_by_mass"][float(mass)], dtype=float)
            finite_values.extend(z[np.isfinite(z)].tolist())
        if finite_values:
            r1, r2, r3 = st.columns(3)
            r1.metric("Minimum feasible value", f"{min(finite_values):.4f}")
            r2.metric("Maximum feasible value", f"{max(finite_values):.4f}")
            r3.metric("Feasible grid points", f"{len(finite_values):,}")
        else:
            st.warning("No feasible points were found in this sweep.")
        fig = plot_contour_grid(grid, results["masses"])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        csv_data = grid["table"].to_csv(index=False).encode("utf-8")
        st.download_button(
            f"Download {powertrain} grid results", data=csv_data,
            file_name=f"{results['vehicle_type'].lower().replace(' ', '_')}_{powertrain.lower()}_grid_results.csv",
            mime="text/csv", key=f"download_{powertrain}",
        )


st.title("Drive-Cycle Powertrain Comparison App")
st.caption("Compare Diesel, fuel-cell electric, and battery-electric powertrains for one selected vehicle and drive cycle.")

button_col, info_col = st.columns([1, 5])
with button_col:
    st.button("Restore all defaults", on_click=reset_all_defaults, type="secondary")
with info_col:
    st.info("Editing an input does not run a simulation. Calculations start only after you press Run simulation.")

if "_active_vehicle_type" not in st.session_state:
    initial_vehicle = st.session_state.get("vehicle_type", VEHICLE_OPTIONS[0])
    st.session_state["vehicle_type"] = initial_vehicle
    load_vehicle_preset_into_session(initial_vehicle)

vehicle_type = st.selectbox(
    "Vehicle type",
    VEHICLE_OPTIONS,
    key="vehicle_type",
    on_change=on_vehicle_type_change,
)
st.caption(
    "Changing vehicle type reloads that vehicle's drive cycle, general vehicle defaults, and Diesel/FCEV/BEV presets. "
    "Only the selected vehicle is calculated, and every loaded input remains editable."
)

st.divider()
drive, drive_stats, drive_hash, cycle_name = load_drive_cycle_ui(vehicle_type)

st.divider()
masses, vehicle, vehicle_errors = general_vehicle_inputs(vehicle_type)

st.divider()
selected_powertrains = st.multiselect(
    "Powertrains to compare", ["Diesel", "FCEV", "BEV"],
    default=["Diesel", "FCEV", "BEV"], key="selected_powertrains",
)
st.caption("Only the selected powertrain model(s) are executed after Run simulation is pressed.")

parameter_sets: dict[str, dict[str, Any]] = {}
all_errors: list[str] = list(vehicle_errors)
if selected_powertrains:
    input_tabs = st.tabs(selected_powertrains)
    for tab, powertrain in zip(input_tabs, selected_powertrains):
        with tab:
            if powertrain == "Diesel":
                params, errors = diesel_inputs(vehicle_type)
            elif powertrain == "FCEV":
                params, errors = fcev_inputs(vehicle_type)
            else:
                params, errors = bev_inputs(vehicle_type)
            parameter_sets[powertrain] = params
            all_errors.extend([f"{powertrain}: {message}" for message in errors])

if all_errors:
    st.error("Please correct these input issues before running:\n\n- " + "\n- ".join(all_errors))

case_counts = {
    pt: grid_case_count(pt, parameter_sets[pt], len(masses))
    for pt in selected_powertrains if pt in parameter_sets
}
planned_cases = sum(case_counts.values())
row_count = int(drive_stats["rows"]) if drive_stats is not None else 0
row_cases = planned_cases * row_count
if case_counts:
    st.caption(
        "Planned contour cases: " + ", ".join(f"{pt} {count:,}" for pt, count in case_counts.items())
        + f"; total {planned_cases:,}. Approximate drive-cycle row-cases: {row_cases:,}."
    )

payload = {
    "vehicle_type": vehicle_type,
    "selected_powertrains": selected_powertrains,
    "masses": masses,
    "vehicle": vehicle,
    "parameters": parameter_sets,
    "drive_hash": drive_hash,
}
current_signature = signature(payload)

run_disabled = drive is None or not selected_powertrains or bool(all_errors)
run_clicked = st.button("Run simulation", type="primary", disabled=run_disabled, use_container_width=True)

if run_clicked:
    if planned_cases > MAX_GRID_CASES:
        st.error(f"The selected grids exceed {MAX_GRID_CASES:,} cases. Increase the sweep step sizes before running.")
    elif row_cases > MAX_ROW_CASES:
        st.error(
            f"This request would evaluate about {row_cases:,} drive-cycle row-cases, above the {MAX_ROW_CASES:,} safety limit. "
            "Use fewer masses or larger contour step sizes."
        )
    else:
        output: dict[str, Any] = {
            "signature": current_signature,
            "vehicle_type": vehicle_type,
            "cycle_name": cycle_name,
            "masses": list(map(float, masses)),
            "vehicle": deepcopy(vehicle),
            "powertrains": {},
            "drive_stats": drive_stats,
        }
        progress = st.progress(0.0, text="Starting calculations...")
        total = max(len(selected_powertrains), 1)
        try:
            for index, powertrain in enumerate(selected_powertrains):
                progress.progress(index / total, text=f"Running {vehicle_type}: {powertrain}...")
                representative_vehicle = deepcopy(vehicle)
                representative_vehicle["mass_kg"] = float(masses[0])
                params = deepcopy(parameter_sets[powertrain])

                if powertrain == "Diesel":
                    detail = simulate_diesel(drive, representative_vehicle, params, return_trace=True)
                    grid = run_diesel_grid(drive, vehicle, params, masses)
                elif powertrain == "FCEV":
                    detail = simulate_electric_case(drive, representative_vehicle, params, powertrain="FCEV", return_trace=True)
                    grid = run_fcev_grid(drive, vehicle, params, masses)
                else:
                    detail = simulate_electric_case(drive, representative_vehicle, params, powertrain="BEV", return_trace=True)
                    grid = run_bev_grid(drive, vehicle, params, masses)

                output["powertrains"][powertrain] = {"detail": detail, "grid": grid, "params": params}
            progress.progress(1.0, text="Calculations complete.")
            st.session_state["last_results"] = output
        except Exception as exc:
            st.exception(exc)
        finally:
            progress.empty()

if "last_results" in st.session_state:
    render_results(st.session_state["last_results"], current_signature)
else:
    st.info("Set the inputs and press Run simulation to create results.")
