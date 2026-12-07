"""Model-level checks for the final multi-vehicle Streamlit app."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from defaults import BEV_PRESETS, DIESEL_PRESETS, FCEV_PRESETS, REFERENCE_LINKS, VEHICLE_PRESETS
from drive_cycle import cycle_statistics, load_standard_cycle
from diesel import run_diesel_grid, simulate_diesel
from electric import run_bev_grid, run_fcev_grid, simulate_electric_case


CYCLES = {
    "Refuse truck": "refuse.csv",
    "Transit bus": "bus.csv",
    "Drayage truck": "drayage.csv",
    "Long-haul truck": "longhaul.csv",
}

EXPECTED_STATS = {
    "Refuse truck": {"rows": 1833, "duration_s": 1832.0, "distance_mi": 5.6858982914938885, "dt_s": 1.0},
    "Transit bus": {"rows": 1910, "duration_s": 1909.0, "distance_mi": 6.540622222222222, "dt_s": 1.0},
    "Drayage truck": {"rows": 39485, "duration_s": 39484.0, "distance_mi": 54.38616666666667, "dt_s": 1.0},
    "Long-haul truck": {"rows": 79439, "duration_s": 79438.0, "distance_mi": 1265.6498166666665, "dt_s": 1.0},
}


def close(actual: float, expected: float, tolerance: float = 1e-9) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=tolerance):
        raise AssertionError(f"Expected {expected}, got {actual}")


def vehicle_dict(name: str) -> dict[str, float]:
    source = VEHICLE_PRESETS[name]
    return {
        "mass_kg": float(source["mass_kg"]),
        "Crr": float(source["Crr"]),
        "rho_air": float(source["rho_air"]),
        "Cd": float(source["Cd"]),
        "Af_m2": float(source["Af_m2"]),
        "grade_percent": float(source["grade_percent"]),
        "wheel_radius_m": float(source["wheel_radius_m"]),
    }


def main() -> None:
    drives = {}
    for vehicle_name, filename in CYCLES.items():
        drive = load_standard_cycle(ROOT / filename)
        drives[vehicle_name] = drive
        stats = cycle_statistics(drive)
        expected = EXPECTED_STATS[vehicle_name]
        if int(stats["rows"]) != expected["rows"]:
            raise AssertionError(f"{vehicle_name}: expected {expected['rows']} rows, got {stats['rows']}")
        close(float(stats["duration_s"]), expected["duration_s"])
        close(float(stats["distance_mi"]), expected["distance_mi"])
        close(float(stats["dt_s"]), expected["dt_s"], tolerance=0.0)

    # Refuse reference outputs on its assigned NLR cycle.
    refuse = drives["Refuse truck"]
    refuse_vehicle = vehicle_dict("Refuse truck")
    diesel = simulate_diesel(refuse, refuse_vehicle, deepcopy(DIESEL_PRESETS["Refuse truck"]), return_trace=False)["summary"]
    close(diesel["native_metric_value"], 2.6312264134568077, tolerance=1e-12)
    if not diesel["feasible"]:
        raise AssertionError("Refuse Diesel preset should be feasible on the assigned Refuse cycle.")

    fcev = simulate_electric_case(refuse, refuse_vehicle, deepcopy(FCEV_PRESETS["Refuse truck"]), powertrain="FCEV", return_trace=False)["summary"]
    close(fcev["native_metric_value"], 4.879311166154948, tolerance=1e-12)
    close(fcev["mpdge"], 5.56241472941664, tolerance=1e-12)

    bev = simulate_electric_case(refuse, refuse_vehicle, deepcopy(BEV_PRESETS["Refuse truck"]), powertrain="BEV", return_trace=False)["summary"]
    close(bev["native_metric_value"], 0.2433071758389789, tolerance=1e-12)
    close(bev["mpdge"], 9.160515170337556, tolerance=1e-12)
    if bev["intermediate_recharge_count"] != 0:
        raise AssertionError("Refuse BEV should not require an intermediate plug-in recharge on the default cycle.")
    close(bev["total_soc_neutral_energy_kWh"], 23.36921741780779, tolerance=1e-12)
    close(BEV_PRESETS["Refuse truck"]["diesel_equivalent_kWh_per_gal"], 37.65, tolerance=0.0)

    # Bus and Drayage Diesel references on their assigned cycles.
    bus_vehicle = vehicle_dict("Transit bus")
    bus_diesel = simulate_diesel(drives["Transit bus"], bus_vehicle, deepcopy(DIESEL_PRESETS["Transit bus"]), return_trace=False)["summary"]
    close(bus_diesel["native_metric_value"], 3.9308944106472246, tolerance=1e-12)
    if not bus_diesel["feasible"]:
        raise AssertionError("Transit Bus Diesel preset should be feasible on the assigned Bus cycle.")

    drayage_vehicle = vehicle_dict("Drayage truck")
    drayage_result = simulate_diesel(drives["Drayage truck"], drayage_vehicle, deepcopy(DIESEL_PRESETS["Drayage truck"]), return_trace=True)
    drayage_diesel = drayage_result["summary"]
    close(drayage_diesel["native_metric_value"], 1.6280489840361707, tolerance=1e-12)
    if not drayage_diesel["feasible"]:
        raise AssertionError("Drayage Diesel preset should be feasible on the assigned Drayage cycle.")

    # The corrected Drayage cycle contains explicit zero-speed rows at 41-59 s.
    # Verify that the Diesel model treats these seconds as engine-on idle with the
    # 5 kW auxiliary load, not as engine-off stop/start operation.
    trace = drayage_result["trace"]
    idle = trace[(trace["Time (s)"] >= 41.0) & (trace["Time (s)"] <= 59.0)]
    if len(idle) != 19:
        raise AssertionError(f"Expected 19 corrected Drayage idle rows, got {len(idle)}")
    if not np.allclose(idle["Vehicle speed (mph)"].to_numpy(float), 0.0):
        raise AssertionError("Corrected Drayage rows 41-59 s must be 0 mph.")
    if not np.allclose(idle["Engine delivered power (kW)"].to_numpy(float), 5.0):
        raise AssertionError("Drayage zero-speed rows should keep the 5 kW engine-side auxiliary load.")
    if not np.allclose(idle["Engine speed (rpm)"].to_numpy(float), 800.0):
        raise AssertionError("Drayage zero-speed rows should use the 800 rpm idle floor.")
    if not np.all(idle["Fuel consumption (gal/step)"].to_numpy(float) > 0.0):
        raise AssertionError("Drayage zero-speed idle rows should consume fuel.")

    # BEV plug-in recharge behavior: reaching the SOC floor is an energy/range
    # event, not an automatic infeasibility. Charging time is not modeled.
    recharge_params = deepcopy(BEV_PRESETS["Drayage truck"])
    recharge_params.update({
        "E_bat_cap": 300.0,
        "SOC0": 0.90,
        "SOC_discharge_block": 0.10,
        "P_aux_stop": 25.0,
        "P_aux_move": 20.0,
        "regen_power_multiplier": 2.5,
        "battery_discharge_multiplier": 3.0,
    })
    recharge_result = simulate_electric_case(
        drives["Drayage truck"], drayage_vehicle, recharge_params,
        powertrain="BEV", return_trace=True,
    )
    recharge_summary = recharge_result["summary"]
    if not recharge_summary["feasible"]:
        raise AssertionError("Drayage BEV should complete the cycle by plug-in recharging when only stored energy is limiting.")
    if recharge_summary["intermediate_recharge_count"] != 1:
        raise AssertionError(f"Expected one intermediate Drayage BEV recharge, got {recharge_summary['intermediate_recharge_count']}")
    close(recharge_summary["intermediate_recharge_energy_kWh"], 240.0, tolerance=1e-9)
    close(recharge_summary["total_soc_neutral_energy_kWh"], 338.48153633350424, tolerance=1e-9)
    close(recharge_summary["native_metric_value"], 0.1606769079808248, tolerance=1e-12)
    if int(recharge_result["trace"]["Plug-in recharge event count"].sum()) != 1:
        raise AssertionError("Drayage BEV trace should record exactly one intermediate plug-in recharge event.")

    # A true instantaneous power shortage must still remain infeasible even with
    # plug-in energy recharging enabled.
    power_limited_params = deepcopy(recharge_params)
    power_limited_params["battery_discharge_multiplier"] = 0.5
    power_limited = simulate_electric_case(
        drives["Drayage truck"], drayage_vehicle, power_limited_params,
        powertrain="BEV", return_trace=False,
    )["summary"]
    if power_limited["feasible"] or power_limited["unmet_kWh"] <= 0:
        raise AssertionError("A BEV battery discharge-power limit must still produce infeasibility/unmet energy.")

    # Long-Haul Diesel reference on the assigned Fleet DNA cycle.
    longhaul_vehicle = vehicle_dict("Long-haul truck")
    longhaul_diesel = simulate_diesel(drives["Long-haul truck"], longhaul_vehicle, deepcopy(DIESEL_PRESETS["Long-haul truck"]), return_trace=False)["summary"]
    close(longhaul_diesel["native_metric_value"], 5.936556848692038, tolerance=1e-12)
    if not longhaul_diesel["feasible"]:
        raise AssertionError("Long-Haul Diesel preset should be feasible on the assigned Long-Haul cycle.")

    # Exercise all remaining nominal FCEV/BEV model paths with their own cycles.
    for vehicle_name in CYCLES:
        vehicle = vehicle_dict(vehicle_name)
        drive = drives[vehicle_name]
        for powertrain, preset in (("FCEV", FCEV_PRESETS[vehicle_name]), ("BEV", BEV_PRESETS[vehicle_name])):
            result = simulate_electric_case(drive, vehicle, deepcopy(preset), powertrain=powertrain, return_trace=False)["summary"]
            if result["distance_mi"] <= 0:
                raise AssertionError(f"{vehicle_name} {powertrain}: expected positive distance.")

    if len(DIESEL_PRESETS["Transit bus"]["gear_ratios"]) != 6:
        raise AssertionError("Transit Bus preset must use a 6-speed transmission.")
    if len(DIESEL_PRESETS["Drayage truck"]["gear_ratios"]) != 18:
        raise AssertionError("Drayage preset must use the agreed 18-speed transmission.")
    if DIESEL_PRESETS["Drayage truck"]["gear_ratios"] != DIESEL_PRESETS["Long-haul truck"]["gear_ratios"]:
        raise AssertionError("Drayage and Long-Haul must use the same agreed 18-speed ratio dataset.")

    for vehicle_name, links in REFERENCE_LINKS.items():
        for key in ("engine_url", "transmission_url", "ratio_url"):
            if not str(links[key]).startswith("https://"):
                raise AssertionError(f"{vehicle_name} {key} is not a public HTTPS link: {links[key]}")

    # Quick 2x2 contour smoke tests on a short Refuse-cycle slice.
    short_drive = refuse.iloc[:300].copy().reset_index(drop=True)
    short_drive.attrs["dt_s"] = refuse.attrs["dt_s"]
    one_mass = [25000.0]

    diesel_grid_params = deepcopy(DIESEL_PRESETS["Refuse truck"])
    diesel_grid_params.update({
        "sweep_engine_hp_min": 400.0,
        "sweep_engine_hp_max": 420.0,
        "sweep_engine_hp_step": 20.0,
        "sweep_fd_min": 5.0,
        "sweep_fd_max": 5.25,
        "sweep_fd_step": 0.25,
    })
    if len(run_diesel_grid(short_drive, refuse_vehicle, diesel_grid_params, one_mass)["table"]) != 4:
        raise AssertionError("Diesel 2x2 grid did not return four cases.")

    fcev_grid_params = deepcopy(FCEV_PRESETS["Refuse truck"])
    fcev_grid_params.update({
        "sweep_fc_min": 120.0,
        "sweep_fc_max": 130.0,
        "sweep_fc_step": 10.0,
        "sweep_battery_min": 90.0,
        "sweep_battery_max": 100.0,
        "sweep_battery_step": 10.0,
    })
    if len(run_fcev_grid(short_drive, refuse_vehicle, fcev_grid_params, one_mass)["table"]) != 4:
        raise AssertionError("FCEV 2x2 grid did not return four cases.")

    bev_grid_params = deepcopy(BEV_PRESETS["Refuse truck"])
    bev_grid_params.update({
        "sweep_battery_min": 280.0,
        "sweep_battery_max": 300.0,
        "sweep_battery_step": 20.0,
        "sweep_regen_min": 2.5,
        "sweep_regen_max": 3.0,
        "sweep_regen_step": 0.5,
    })
    if len(run_bev_grid(short_drive, refuse_vehicle, bev_grid_params, one_mass)["table"]) != 4:
        raise AssertionError("BEV 2x2 grid did not return four cases.")

    print("All final baseline checks passed.")
    print("Refuse Diesel MPG:", diesel["native_metric_value"])
    print("Transit Bus Diesel MPG:", bus_diesel["native_metric_value"])
    print("Drayage Diesel MPG:", drayage_diesel["native_metric_value"])
    print("Long-Haul Diesel MPG:", longhaul_diesel["native_metric_value"])
    print("Drayage idle test: 41-59 s = 0 mph, 800 rpm, 5 kW auxiliary load, fuel > 0")
    print("BEV recharge test: SOC floor triggers battery-side plug-in recharge; SOC-neutral energy is counted once; true power shortage remains infeasible")


if __name__ == "__main__":
    main()
