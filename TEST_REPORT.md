# Final App Test Report

## Tests completed in the build environment

1. **Python compilation**
   - `app.py`, `defaults.py`, `drive_cycle.py`, `plotting.py`, `diesel.py`, `electric.py`, and `verify_baseline.py` compile successfully.

2. **Four built-in vehicle cycles integrated and validated**
   - Refuse: `refuse.csv` from `NLR Neighborhood Refuse Truck Cycle.csv` — 1,833 rows, 1,832 s, 5.685898 mi, 1 s timestep.
   - Transit Bus: `bus.csv` from `orange county bus.csv` — 1,910 rows, 1,909 s, 6.540622 mi, 1 s timestep.
   - Drayage: `drayage.csv` from the corrected Drayage file — 39,485 rows, 39,484 s, 54.386167 mi, 1 s timestep.
   - Long-Haul: `longhaul.csv` from `Fleet DNA Long-Haul Maximum High Speed_(1).csv` — 79,439 rows, 79,438 s, 1,265.649817 mi, 1 s timestep.

3. **Corrected Drayage idle behavior verified**
   - The inserted timestamps 41–59 s are all 0 mph.
   - With the nominal Drayage Diesel preset, these rows remain engine-on at the 800 rpm idle floor.
   - Engine-side auxiliary demand remains 5 kW and fuel consumption is positive at every inserted idle row.
   - No engine stop/start behavior was introduced.

4. **Nominal powertrain smoke tests on each vehicle's own cycle**
   - All four Diesel presets execute on their assigned cycles.
   - All four FCEV and all four BEV model paths execute on their assigned cycles without exceptions.
   - Infeasible nominal FCEV/BEV cases are reported as infeasible rather than treated as successful results.

5. **Verified Diesel reference outputs**
   - Refuse Diesel: 2.6312264134568077 mpg.
   - Transit Bus Diesel: 3.9308944106472246 mpg.
   - Drayage Diesel: 1.6280489840361707 mpg.
   - Long-Haul Diesel: 5.936556848692038 mpg.

6. **Refuse FCEV/BEV references**
   - Refuse FCEV: 4.879311166154948 mi/kg H2; 5.56241472941664 MPDGe.
   - Refuse BEV: 0.2433071758389789 mi/kWh; 9.160515170337556 MPDGe using 37.65 kWh/DGE. It requires no intermediate recharge, so the original SOC-neutral baseline is preserved exactly.

7. **BEV plug-in recharge behavior**
   - Reaching the discharge-block SOC triggers an instantaneous plug-in recharge back to initial SOC; charging time is not modeled.
   - Intermediate plug-in recharge energy and final battery SOC-restoration energy are both included exactly once in BEV mi/kWh on the original battery-energy basis.
   - A Drayage stress case (300 kWh, SOC 0.90→0.10, 25/20 kW auxiliaries) completes with one intermediate recharge and essentially zero unmet energy.
   - A deliberately low battery discharge-power multiplier remains infeasible, confirming that plug-in recharge does not hide a true power-capability shortage.

8. **Contour-grid smoke tests**
   - Diesel, FCEV, and BEV 2x2 grids execute successfully and return four cases each.

9. **Execution behavior preserved**
   - Only the selected vehicle is configured and evaluated.
   - Only selected powertrain model(s) execute after the user presses **Run simulation**.
   - Editing inputs does not automatically launch simulation/contour calculations.
   - Existing results can remain visible with an input-change warning until the user reruns.

10. **Vehicle-preset synchronization logic**
   - Vehicle selection is tracked explicitly with `_active_vehicle_type`.
   - On a vehicle change, all drive-cycle, mass, general-vehicle, Diesel, FCEV, and BEV widget state is cleared before a forced Streamlit rerun.
   - The rerun therefore rebuilds the same common general vehicle-input fields using the newly selected vehicle's preset values; every field remains editable afterward.

11. **Input preservation**
   - The prior final-app input set remains present; the drive-cycle integration only changes the built-in cycle mapping and does not remove vehicle or powertrain parameter controls.

## Environment limitation

The build environment does not include the `streamlit` package and has no outbound package-network access, so an actual `streamlit run app.py` browser session cannot be launched here. The repository includes Streamlit in `requirements.txt`; Streamlit Community Cloud or a normal internet-connected Python environment will install it during deployment/setup. Model, drive-cycle, compilation, and grid verification are performed directly in Python.
