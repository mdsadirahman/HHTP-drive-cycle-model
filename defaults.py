"""Vehicle and powertrain presets for the Streamlit drive-cycle app.

The preset values are consolidated from the user's uploaded source notebooks.
All values remain editable in the Streamlit UI. Where an OEM data source does
not publish a complete torque-vs-RPM curve, the intermediate curve points are
explicitly marked as model assumptions anchored to the published rating.
"""

from __future__ import annotations

from copy import deepcopy

# Shared source-notebook engine-efficiency curve used by the diesel models.
DIESEL_EFFICIENCY_LOAD_PCT = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20,
    25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100,
]
DIESEL_EFFICIENCY_PCT = [
    0, 5, 9, 13, 16, 20, 23, 25, 27, 29, 31, 34, 36, 38, 39, 40,
    41, 41.5, 42, 42.5, 42.7, 42.8, 42.9, 43.0, 43.0, 43.0, 43.0, 43.0,
]

# Public references displayed in the app and retained here as code comments.
# Cummins L9 transit bus brochure:
# https://mart.cummins.com/imagelibrary/data/assetfiles/0077687.pdf
# Cummins X12 family / vocational-refuse ratings:
# https://www.cummins.com/en-na/engines/products/x12-2024
# Cummins X15 Productivity Series:
# https://www.cummins.com/en-na/engines/products/x15-productivity-series
# Allison 3000 Series product page:
# https://www.allisontransmission.com/applications--products/products/3000-series
# Allison public Vocational Model Guide (3000/Bus Series specifications):
# https://www.allisontransmission.com/applications--products/vocational-model-guide
# Eaton Fuller RT-18 brochure (RTLO-20918B ratios):
# https://www.eaton.com/content/dam/eaton/products/transmissions/vehicle-transmissions/rt-18/eaton-fuller-18-speed-transmissions-brochure-trsl0250-en-us.pdf

REFERENCE_LINKS = {
    "Refuse truck": {
        "engine_name": "Source-notebook 440 hp refuse torque curve; Cummins X12 family reference",
        "engine_url": "https://www.cummins.com/en-na/engines/products/x12-2024",
        "transmission_name": "Allison 3000 Series close-ratio 6-speed",
        "transmission_url": "https://www.allisontransmission.com/applications--products/products/3000-series",
        "ratio_url": "https://www.allisontransmission.com/applications--products/vocational-model-guide",
        "note": (
            "The refuse torque curve is preserved from torque refuse.ipynb rather than claimed as an exact OEM X12 map. "
            "Published Allison 3000 ratings should be checked against the selected engine rating/torque if the user changes the preset."
        ),
    },
    "Transit bus": {
        "engine_name": "Cummins L9 280 transit-bus rating",
        "engine_url": "https://mart.cummins.com/imagelibrary/data/assetfiles/0077687.pdf",
        "transmission_name": "Allison B400 / 3000-family close-ratio 6-speed",
        "transmission_url": "https://www.allisontransmission.com/newsroom/article/2024/10/21/allison-transmission-announces-b400-and-b3400-xfe-uprate-to-support-cummins-x10-engine-launch",
        "ratio_url": "https://www.allisontransmission.com/applications--products/vocational-model-guide",
        "note": (
            "Cummins publishes 280 hp (209 kW), 925 lb-ft (1254 N·m) at 1200 rpm, governed at 1900 rpm. "
            "The intermediate torque-curve points in this app are a smooth modeling curve anchored to those published values."
        ),
    },
    "Drayage truck": {
        "engine_name": "Cummins X15 Productivity 605V / 2050 lb-ft class",
        "engine_url": "https://www.cummins.com/en-na/engines/products/x15-productivity-series",
        "transmission_name": "Eaton Fuller RTLO-20918B 18-speed",
        "transmission_url": "https://www.eaton.com/content/dam/eaton/products/transmissions/vehicle-transmissions/rt-18/eaton-fuller-18-speed-transmissions-brochure-trsl0250-en-us.pdf",
        "ratio_url": "https://www.eaton.com/content/dam/eaton/products/transmissions/vehicle-transmissions/rt-18/eaton-fuller-18-speed-transmissions-brochure-trsl0250-en-us.pdf",
        "note": "The X15 torque points and the 18-speed ratio set follow the uploaded torque drayage.ipynb model.",
    },
    "Long-haul truck": {
        "engine_name": "Cummins X15 Productivity 605V / 2050 lb-ft class",
        "engine_url": "https://www.cummins.com/en-na/engines/products/x15-productivity-series",
        "transmission_name": "Eaton Fuller RTLO-20918B 18-speed",
        "transmission_url": "https://www.eaton.com/content/dam/eaton/products/transmissions/vehicle-transmissions/rt-18/eaton-fuller-18-speed-transmissions-brochure-trsl0250-en-us.pdf",
        "ratio_url": "https://www.eaton.com/content/dam/eaton/products/transmissions/vehicle-transmissions/rt-18/eaton-fuller-18-speed-transmissions-brochure-trsl0250-en-us.pdf",
        "note": (
            "The final app uses the same X15 + 18-speed drivetrain family as Drayage, while final-drive ratio, vehicle parameters, "
            "mass, and drive cycle remain Long-Haul-specific and editable."
        ),
    },
}

VEHICLE_PRESETS = {
    # Refuse values follow torque refuse.ipynb / mother_code_refuse (2).ipynb.
    "Refuse truck": {
        "mass_kg": 25000.0,
        "mass_defaults": [25000.0, 28000.0, 30000.0, 34000.0],
        "Crr": 0.0054,
        "rho_air": 1.2,
        "Cd": 0.55,
        "Af_m2": 8.96,
        "grade_percent": 0.0,
        "wheel_radius_m": 0.50,
        "source_note": "Vehicle/road defaults consolidated from the uploaded Refuse notebooks.",
    },
    # Bus values follow diesel bus.ipynb. The original simplified bus diesel model did not use wheel radius;
    # 0.50 m is retained as an explicit editable common-model assumption for the transmission solver.
    "Transit bus": {
        "mass_kg": 17960.0,
        "mass_defaults": [17000.0, 19000.0, 21000.0, 23000.0],
        "Crr": 0.0055,
        "rho_air": 1.2,
        "Cd": 0.50,
        "Af_m2": 8.70,
        "grade_percent": 0.0,
        "wheel_radius_m": 0.50,
        "source_note": "Bus road-load defaults follow diesel bus.ipynb; wheel radius is an editable shared-model assumption.",
    },
    # Drayage Diesel values follow the primary 18-speed cell in torque drayage.ipynb.
    "Drayage truck": {
        "mass_kg": 34000.0,
        "mass_defaults": [28000.0, 30000.0, 32000.0, 34000.0],
        "Crr": 0.0054,
        "rho_air": 1.2,
        "Cd": 0.55,
        "Af_m2": 8.96,
        "grade_percent": 0.0,
        "wheel_radius_m": 0.50,
        "source_note": "Vehicle/road defaults follow the primary 18-speed Diesel case in torque drayage.ipynb.",
    },
    # Long-Haul values follow the latest multi-mass torque longhaul(1).ipynb family of cases.
    "Long-haul truck": {
        "mass_kg": 34000.0,
        "mass_defaults": [28000.0, 30000.0, 32000.0, 34000.0],
        "Crr": 0.0073,
        "rho_air": 1.2,
        "Cd": 0.60,
        "Af_m2": 9.47,
        "grade_percent": 0.0,
        "wheel_radius_m": 0.50,
        "source_note": "Vehicle/road defaults follow the latest Long-Haul Diesel/FCEV source cases and remain fully editable.",
    },
}

# Custom begins from Refuse, matching the existing app behavior.
VEHICLE_PRESETS["Custom vehicle"] = deepcopy(VEHICLE_PRESETS["Refuse truck"])
VEHICLE_PRESETS["Custom vehicle"]["source_note"] = "Custom starts from Refuse defaults; every field can be edited."

# Common refuse/source torque curve.
REFUSE_RPM = [600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300]
REFUSE_TORQUE_NM = [700, 1100, 1500, 1830, 2007, 2115, 2115, 2115, 2061, 2007, 1950, 1880, 1800, 1720, 1640, 1560, 1450, 1320]

# X15 source-notebook torque curve used for Drayage and Long-Haul.
X15_RPM = [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100]
X15_TORQUE_NM = [2200, 2500, 2779, 2779, 2779, 2779, 2779, 2700, 2550, 2400, 2200, 2000, 1750, 1550]
X15_18_SPEED_RATIOS = [14.40, 12.29, 8.56, 7.30, 6.05, 5.16, 4.38, 3.74, 3.20, 2.73, 2.29, 1.95, 1.62, 1.38, 1.17, 1.00, 0.86, 0.73]
X15_18_SPEED_SHIFTS_MPH = [0.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 10.5, 12.5, 15.0, 18.0, 22.0, 27.0, 33.0, 40.0, 48.0]

# Bus L9 intermediate curve points are a modeling interpolation, not an OEM dyno map.
# Anchors: 280 hp (209 kW), 925 lb-ft (1254 N·m) @ 1200 rpm, governed 1900 rpm.
BUS_L9_RPM = [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
BUS_L9_TORQUE_NM = [760, 900, 1040, 1140, 1220, 1254, 1254, 1235, 1205, 1170, 1130, 1090, 1050]

DIESEL_PRESETS = {
    "Refuse truck": {
        "engine_model": "Source-notebook refuse 440 hp curve",
        "transmission_model": "Allison 3000 Series close-ratio 6-speed",
        "engine_rated_power_hp": 440.0,
        "final_drive_ratio": 5.50,
        "eta_drv": 0.95,
        "P_aux_kW_fixed": 20.0,
        "diesel_LHV_MJ_per_gal": 135.6,
        "engine_idle_rpm": 850.0,
        "engine_max_rpm": 2300.0,
        "engine_rated_rpm": 2100.0,
        "base_engine_hp": 440.0,
        "P_cutoff_kW": 0.5,
        "STRICT_FEASIBILITY": False,
        "UNMET_ENERGY_FRAC_TOL": 0.015,
        "USE_IDLE_RPM_FLOOR": True,
        # Verified Allison 3000/B400 close-ratio set. This replaces the notebook's mixed [3.49,2.30,...] array.
        "gear_ratios": [3.49, 1.86, 1.41, 1.00, 0.75, 0.65],
        "SHIFT_SPEEDS_MPH": [0.0, 5.0, 10.0, 16.0, 24.0, 35.0],
        "DOWNSHIFT_HYST_MPH": 2.0,
        "UPSPEED_RPM_LIMIT": 2100.0,
        "DOWNSPEED_RPM_LIMIT": 900.0,
        "torque_rpm_points": REFUSE_RPM,
        "torque_nm_points": REFUSE_TORQUE_NM,
        "efficiency_load_pct": DIESEL_EFFICIENCY_LOAD_PCT,
        "efficiency_pct": DIESEL_EFFICIENCY_PCT,
        "normalize_torque_curve": False,
        "sweep_engine_hp_min": 250.0,
        "sweep_engine_hp_max": 650.0,
        "sweep_engine_hp_step": 20.0,
        "sweep_fd_min": 4.0,
        "sweep_fd_max": 5.9,
        "sweep_fd_step": 0.25,
    },
    "Transit bus": {
        "engine_model": "Cummins L9 280",
        "transmission_model": "Allison B400 close-ratio 6-speed",
        "engine_rated_power_hp": 280.0,
        "final_drive_ratio": 5.00,
        "eta_drv": 0.95,
        "P_aux_kW_fixed": 20.0,
        "diesel_LHV_MJ_per_gal": 135.6,
        "engine_idle_rpm": 700.0,
        "engine_max_rpm": 1900.0,
        "engine_rated_rpm": 1900.0,
        "base_engine_hp": 280.0,
        "P_cutoff_kW": 0.5,
        "STRICT_FEASIBILITY": False,
        "UNMET_ENERGY_FRAC_TOL": 0.015,
        "USE_IDLE_RPM_FLOOR": True,
        "gear_ratios": [3.49, 1.86, 1.41, 1.00, 0.75, 0.65],
        "SHIFT_SPEEDS_MPH": [0.0, 5.0, 10.0, 16.0, 24.0, 35.0],
        "DOWNSHIFT_HYST_MPH": 2.0,
        "UPSPEED_RPM_LIMIT": 1800.0,
        "DOWNSPEED_RPM_LIMIT": 850.0,
        "torque_rpm_points": BUS_L9_RPM,
        "torque_nm_points": BUS_L9_TORQUE_NM,
        "efficiency_load_pct": DIESEL_EFFICIENCY_LOAD_PCT,
        "efficiency_pct": DIESEL_EFFICIENCY_PCT,
        "normalize_torque_curve": False,
        "sweep_engine_hp_min": 200.0,
        "sweep_engine_hp_max": 400.0,
        "sweep_engine_hp_step": 20.0,
        "sweep_fd_min": 3.5,
        "sweep_fd_max": 6.0,
        "sweep_fd_step": 0.25,
    },
    "Drayage truck": {
        "engine_model": "Cummins X15 Productivity 605V / 2050 lb-ft class",
        "transmission_model": "Eaton Fuller RTLO-20918B 18-speed",
        "engine_rated_power_hp": 605.0,
        "final_drive_ratio": 3.00,
        "eta_drv": 0.95,
        "P_aux_kW_fixed": 5.0,
        "diesel_LHV_MJ_per_gal": 135.6,
        "engine_idle_rpm": 800.0,
        "engine_max_rpm": 2100.0,
        "engine_rated_rpm": 1800.0,
        "base_engine_hp": 605.0,
        "P_cutoff_kW": 0.5,
        "STRICT_FEASIBILITY": False,
        "UNMET_ENERGY_FRAC_TOL": 0.01,
        "USE_IDLE_RPM_FLOOR": True,
        "gear_ratios": X15_18_SPEED_RATIOS,
        "SHIFT_SPEEDS_MPH": X15_18_SPEED_SHIFTS_MPH,
        "DOWNSHIFT_HYST_MPH": 1.5,
        "UPSPEED_RPM_LIMIT": 1800.0,
        "DOWNSPEED_RPM_LIMIT": 1000.0,
        "torque_rpm_points": X15_RPM,
        "torque_nm_points": X15_TORQUE_NM,
        "efficiency_load_pct": DIESEL_EFFICIENCY_LOAD_PCT,
        "efficiency_pct": DIESEL_EFFICIENCY_PCT,
        "normalize_torque_curve": False,
        "sweep_engine_hp_min": 430.0,
        "sweep_engine_hp_max": 850.0,
        "sweep_engine_hp_step": 50.0,
        "sweep_fd_min": 2.0,
        "sweep_fd_max": 4.0,
        "sweep_fd_step": 0.25,
    },
    "Long-haul truck": {
        "engine_model": "Cummins X15 Productivity 605V / 2050 lb-ft class",
        "transmission_model": "Eaton Fuller RTLO-20918B 18-speed",
        "engine_rated_power_hp": 605.0,
        "final_drive_ratio": 3.50,
        "eta_drv": 0.95,
        "P_aux_kW_fixed": 5.0,
        "diesel_LHV_MJ_per_gal": 135.6,
        "engine_idle_rpm": 800.0,
        "engine_max_rpm": 2100.0,
        "engine_rated_rpm": 1800.0,
        "base_engine_hp": 605.0,
        "P_cutoff_kW": 0.5,
        "STRICT_FEASIBILITY": False,
        "UNMET_ENERGY_FRAC_TOL": 0.01,
        "USE_IDLE_RPM_FLOOR": True,
        "gear_ratios": X15_18_SPEED_RATIOS,
        "SHIFT_SPEEDS_MPH": X15_18_SPEED_SHIFTS_MPH,
        "DOWNSHIFT_HYST_MPH": 1.5,
        "UPSPEED_RPM_LIMIT": 1800.0,
        "DOWNSPEED_RPM_LIMIT": 1000.0,
        "torque_rpm_points": X15_RPM,
        "torque_nm_points": X15_TORQUE_NM,
        "efficiency_load_pct": DIESEL_EFFICIENCY_LOAD_PCT,
        "efficiency_pct": DIESEL_EFFICIENCY_PCT,
        "normalize_torque_curve": False,
        # Coarser default sweep for the 79k-row Long-Haul cycle; fully editable in the UI.
        "sweep_engine_hp_min": 430.0,
        "sweep_engine_hp_max": 850.0,
        "sweep_engine_hp_step": 50.0,
        "sweep_fd_min": 2.5,
        "sweep_fd_max": 4.5,
        "sweep_fd_step": 0.25,
    },
}
DIESEL_PRESETS["Custom vehicle"] = deepcopy(DIESEL_PRESETS["Refuse truck"])
DIESEL_PRESETS["Custom vehicle"]["engine_model"] = "Custom (starts from Refuse preset)"
DIESEL_PRESETS["Custom vehicle"]["transmission_model"] = "Custom (starts from Refuse preset)"

FCEV_COMMON = {
    "eta_mot": 0.95,
    "eta_gen": 0.95,
    "eta_bat_ch": 0.95,
    "eta_bat_dis": 0.95,
    "SOC0": 0.90,
    "SOC_max": 1.00,
    "battery_discharge_multiplier": 3.0,
    "H2_LHV_MJ_per_kg": 120.0,
    "eff_x": [0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0],
    "eff_y": [0.65, 0.65, 0.60, 0.54, 0.51, 0.48, 0.45],
    "unmet_tolerance_kWh": 1e-9,
    "h2_kg_per_dge": 1.14,
}

FCEV_PRESETS = {
    "Refuse truck": {
        **FCEV_COMMON,
        "P_FC_rated": 130.0,
        "E_bat_cap": 100.0,
        "SOC_discharge_block": 0.50,
        "regen_power_multiplier": 2.5,
        "total_charge_cap_multiplier": 2.5,
        "P_aux_stop": 25.0,
        "P_aux_move": 20.0,
        "fc_band_low_frac": 0.15,
        "fc_band_high_frac": 0.35,
        "SOC_charge_on": 0.93,
        "SOC_charge_off": 0.95,
        "sweep_fc_min": 50.0,
        "sweep_fc_max": 400.0,
        "sweep_fc_step": 20.0,
        "sweep_battery_min": 50.0,
        "sweep_battery_max": 300.0,
        "sweep_battery_step": 20.0,
    },
    # No separate bus FCEV notebook was supplied; keep the existing FCEV control logic and use bus-like auxiliary loading.
    "Transit bus": {
        **FCEV_COMMON,
        "P_FC_rated": 130.0,
        "E_bat_cap": 100.0,
        "SOC_discharge_block": 0.50,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 3.0,
        "P_aux_stop": 25.0,
        "P_aux_move": 20.0,
        "fc_band_low_frac": 0.15,
        "fc_band_high_frac": 0.35,
        "SOC_charge_on": 0.93,
        "SOC_charge_off": 0.95,
        "sweep_fc_min": 50.0,
        "sweep_fc_max": 350.0,
        "sweep_fc_step": 20.0,
        "sweep_battery_min": 50.0,
        "sweep_battery_max": 300.0,
        "sweep_battery_step": 20.0,
    },
    "Drayage truck": {
        **FCEV_COMMON,
        "P_FC_rated": 130.0,
        "E_bat_cap": 100.0,
        "SOC_discharge_block": 0.20,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 3.0,
        "P_aux_stop": 10.0,
        "P_aux_move": 10.0,
        "fc_band_low_frac": 0.15,
        "fc_band_high_frac": 0.35,
        "SOC_charge_on": 0.93,
        "SOC_charge_off": 0.95,
        "sweep_fc_min": 50.0,
        "sweep_fc_max": 400.0,
        "sweep_fc_step": 25.0,
        "sweep_battery_min": 50.0,
        "sweep_battery_max": 300.0,
        "sweep_battery_step": 25.0,
    },
    "Long-haul truck": {
        **FCEV_COMMON,
        "P_FC_rated": 320.0,
        "E_bat_cap": 320.0,
        "SOC_discharge_block": 0.40,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 3.0,
        "P_aux_stop": 5.0,
        "P_aux_move": 5.0,
        "fc_band_low_frac": 0.15,
        "fc_band_high_frac": 0.50,
        "SOC_charge_on": 0.90,
        "SOC_charge_off": 0.95,
        "sweep_fc_min": 100.0,
        "sweep_fc_max": 500.0,
        "sweep_fc_step": 50.0,
        "sweep_battery_min": 100.0,
        "sweep_battery_max": 500.0,
        "sweep_battery_step": 50.0,
    },
}
FCEV_PRESETS["Custom vehicle"] = deepcopy(FCEV_PRESETS["Refuse truck"])

BEV_COMMON = {
    "eta_mot": 0.95,
    "eta_gen": 0.95,
    "eta_bat_ch": 0.95,
    "eta_bat_dis": 0.95,
    "SOC0": 0.90,
    "SOC_max": 1.00,
    "battery_discharge_multiplier": 3.0,
    "unmet_tolerance_kWh": 1e-9,
    # Agreed AFDC diesel lower-heating-value conversion used consistently in the final app.
    "diesel_equivalent_kWh_per_gal": 37.65,
    "SOC_charge_on": 0.93,
    "SOC_charge_off": 0.95,
}

BEV_PRESETS = {
    "Refuse truck": {
        **BEV_COMMON,
        "E_bat_cap": 300.0,
        "SOC_discharge_block": 0.50,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 2.5,
        "P_aux_stop": 25.0,
        "P_aux_move": 20.0,
        "sweep_battery_min": 50.0,
        "sweep_battery_max": 400.0,
        "sweep_battery_step": 25.0,
        "sweep_regen_min": 1.0,
        "sweep_regen_max": 3.0,
        "sweep_regen_step": 0.25,
    },
    "Transit bus": {
        **BEV_COMMON,
        "E_bat_cap": 200.0,
        "SOC_discharge_block": 0.50,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 3.0,
        "P_aux_stop": 25.0,
        "P_aux_move": 20.0,
        "sweep_battery_min": 50.0,
        "sweep_battery_max": 400.0,
        "sweep_battery_step": 25.0,
        "sweep_regen_min": 1.0,
        "sweep_regen_max": 3.0,
        "sweep_regen_step": 0.25,
    },
    "Drayage truck": {
        **BEV_COMMON,
        "E_bat_cap": 314.0,
        "SOC_discharge_block": 0.10,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 2.5,
        "P_aux_stop": 10.0,
        "P_aux_move": 10.0,
        "sweep_battery_min": 100.0,
        "sweep_battery_max": 500.0,
        "sweep_battery_step": 25.0,
        "sweep_regen_min": 1.0,
        "sweep_regen_max": 3.0,
        "sweep_regen_step": 0.25,
    },
    "Long-haul truck": {
        **BEV_COMMON,
        "E_bat_cap": 400.0,
        "SOC_discharge_block": 0.00,
        "regen_power_multiplier": 3.0,
        "total_charge_cap_multiplier": 2.5,
        "P_aux_stop": 5.0,
        "P_aux_move": 10.0,
        "sweep_battery_min": 100.0,
        "sweep_battery_max": 700.0,
        "sweep_battery_step": 50.0,
        "sweep_regen_min": 1.0,
        "sweep_regen_max": 3.0,
        "sweep_regen_step": 0.25,
    },
}
BEV_PRESETS["Custom vehicle"] = deepcopy(BEV_PRESETS["Refuse truck"])

# Backward-compatible aliases for modules/tests that import the original names.
GENERAL_DEFAULTS = deepcopy(VEHICLE_PRESETS["Refuse truck"])
DIESEL_DEFAULTS = deepcopy(DIESEL_PRESETS["Refuse truck"])
FCEV_DEFAULTS = deepcopy(FCEV_PRESETS["Refuse truck"])
BEV_DEFAULTS = deepcopy(BEV_PRESETS["Refuse truck"])
