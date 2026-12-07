# Drive-Cycle Powertrain Comparison App

Streamlit app for comparing Diesel, fuel-cell electric (FCEV), and battery-electric (BEV) powertrains over measured or uploaded drive cycles.

## Final app behavior

- Select one vehicle: **Refuse truck, Transit bus, Drayage truck, Long-haul truck, or Custom vehicle**.
- Only the selected vehicle is evaluated; the app never runs all vehicle models in the background.
- Select Diesel, FCEV, BEV, or any combination. Only the selected powertrain models run.
- Editing an input does **not** launch a simulation. Expensive calculations start only after **Run simulation** is pressed.
- If an input changes after a run, the previous results remain visible with a warning until **Run simulation** is pressed again.
- Lightweight parameter-preview plots update immediately.
- Use one mass or up to four masses for contour analysis.
- A grid-size / drive-cycle row-case safety check prevents very large accidental calculations.
- **Restore all defaults** resets the Streamlit widgets.

## Vehicle presets

Changing **Vehicle type** resets all vehicle-dependent widgets and reloads that vehicle's built-in drive cycle, mass/default vehicle values, and Diesel/FCEV/BEV presets. The same general vehicle-input fields are shown for every vehicle and remain editable after the preset loads.


Vehicle road-load values are consolidated from the supplied source notebooks and remain editable.

- **Refuse truck:** source Refuse notebook vehicle/road-load values.
- **Transit bus:** source Bus notebook vehicle/road-load values.
- **Drayage truck:** primary 18-speed Drayage Diesel source case.
- **Long-haul truck:** latest Long-Haul Diesel/FCEV source-case vehicle values.
- **Custom vehicle:** starts from Refuse and is fully editable.

Each predefined vehicle now has its own user-supplied default drive-cycle CSV. Selecting a vehicle automatically makes that vehicle's cycle the default; the user can still choose **Upload custom drive cycle** to override it.

- **Refuse:** `refuse.csv` — source file `NLR Neighborhood Refuse Truck Cycle.csv`
- **Transit Bus:** `bus.csv` — source file `orange county bus.csv`
- **Drayage:** `drayage.csv` — corrected source file with missing 41–59 s rows inserted at 0 mph
- **Long-Haul:** `longhaul.csv` — source file `Fleet DNA Long-Haul Maximum High Speed_(1).csv`

All four default cycles are uniformly sampled at 1 s. The corrected Drayage cycle explicitly retains the 19 inserted seconds as zero-speed idle; the Diesel model remains engine-on during those seconds (800 rpm idle floor, 5 kW auxiliary load, positive fuel use).

## Diesel presets and references

The Diesel solver is shared across all vehicle types; the preset engine/transmission data change with vehicle selection. Every engine and transmission input remains editable in **Advanced engine and transmission settings**.

- **Refuse:** source-notebook 440 hp torque curve + Allison 3000-family close-ratio 6-speed mechanical ratios.
- **Transit Bus:** Cummins L9 280 + Allison B400 close-ratio 6-speed.
- **Drayage:** Cummins X15 Productivity 605 / 2050 lb-ft class + Eaton Fuller RTLO-20918B 18-speed.
- **Long-Haul:** the same X15 + RTLO-20918B drivetrain family, with Long-Haul-specific vehicle, final-drive, mass, and drive-cycle settings.

Public manufacturer links are displayed directly in the Streamlit Diesel input section and are also documented in `defaults.py`.

Important modeling note: Allison transmissions are represented with published mechanical gear ratios. Torque-converter multiplication, slip, lockup strategy, and proprietary shift-control behavior are not explicitly modeled.

## Preserved Diesel inputs

The final app retains the existing editable inputs and adds no hard-coded restriction to a preset. Inputs include:

- nominal engine power and final-drive ratio
- fixed auxiliary power
- engine-power and final-drive contour ranges/steps
- driveline efficiency
- base torque-curve rating
- diesel lower heating value
- idle, rated, and maximum engine speed
- upshift/downshift RPM settings and hysteresis
- fuel cutoff power
- unmet-energy tolerance and strict-feasibility option
- idle-RPM-floor / launch-slip approximation toggle
- torque-curve normalization toggle
- gear ratios and shift-speed thresholds
- torque-vs-RPM points
- engine-efficiency load/efficiency points

## FCEV model

The final app preserves the source FCEV dispatch and SOC-neutral hydrogen adjustment logic. Editable inputs include fuel-cell power, battery capacity, efficiencies, auxiliary loads, battery power limits, SOC thresholds, fuel-cell operating bands, H2 LHV, H2-to-DGE conversion, and the fuel-cell efficiency curve.

Contour axes: **fuel-cell rated power × battery capacity**.

Outputs include adjusted mi/kg H2, MPDGe, feasibility, unmet energy, power split, and SOC.

No separate Bus FCEV notebook was supplied. The Bus FCEV preset therefore uses the existing FCEV model with Bus-style auxiliary loading and remains fully editable; the UI states this explicitly.

## BEV model

The BEV model preserves the source electric-drive, battery-discharge, auxiliary-load, and regenerative-braking equations. For long cycles, reaching the user-selected discharge-block SOC is now treated as an **energy/range event rather than an automatic failure**: the battery is instantaneously plug-in recharged from the SOC floor back to the selected initial SOC and the drive cycle continues. Charging time is intentionally not modeled.

Reported BEV mi/kWh preserves the original battery-side SOC-neutral method. It uses **all intermediate plug-in recharge energy plus the final battery energy needed to restore the battery to its initial SOC**, with each amount counted once. No additional plug-in/grid efficiency correction is applied. The existing battery charge efficiency still applies to regenerative/internal charging. A true instantaneous battery discharge-power shortage still produces unmet energy and can make the BEV infeasible.

The source BEV model has no motor rated-power limit, so the final app does not invent one.

Contour axes: **battery capacity × regenerative-power multiplier**. Grid-result downloads also report recharge count, intermediate recharge energy, final SOC-restoration energy, and total SOC-neutral battery energy.

BEV outputs include mi/kWh and MPDGe. The final app uses the agreed **37.65 kWh/DGE** diesel-energy-equivalent conversion consistently for all vehicle types.

## Graphs retained in the final app

Input/parameter plots:

- Diesel torque vs RPM
- Diesel efficiency vs load
- transmission ratios by gear
- FCEV efficiency vs load
- FCEV battery charge/discharge limits
- BEV battery charge/discharge limits

Simulation plots:

- vehicle speed vs time
- wheel / powertrain demand vs time
- Diesel delivered/unmet power
- FCEV fuel-cell, battery, and regenerative power split
- BEV battery and regenerative power split
- battery SOC vs time for FCEV/BEV
- mass contour plots with feasible/infeasible boundaries

## Drive-cycle input and validation

Each predefined vehicle first offers its assigned built-in CSV, and CSV/XLS/XLSX upload remains available as an override. Users can select the time and speed columns and identify uploaded speed units as mph, km/h, or m/s.

The loader validates numeric/finite time and speed, nonnegative speed, strictly increasing time after duplicate handling, and uniform timestep. Simulations use the actual validated timestep. The Long-Haul source CSV also contains `Grade (rise/run)`; the current model still uses the separate editable road-grade input and does not automatically apply that varying grade column.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

For Streamlit Community Cloud, deploy `app.py` as the entry point and install dependencies from `requirements.txt`.

## Verification

Run the model-level verification suite with:

```bash
python verify_baseline.py
```

The verification checks:

- all four assigned default CSVs load with a uniform 1 s timestep
- exact row counts, durations, and distances for Refuse, Bus, Drayage, and Long-Haul
- final Refuse Diesel/FCEV/BEV reference outputs
- Bus, Drayage, and Long-Haul Diesel reference outputs on their own assigned cycles
- corrected Drayage 41–59 s idle behavior: 0 mph, 800 rpm, 5 kW auxiliary load, positive fuel use
- all four FCEV/BEV nominal model paths execute on their own cycles
- the 37.65 kWh/DGE BEV conversion
- drivetrain preset structure (6-speed Bus, 18-speed Drayage/Long-Haul)
- public HTTPS reference links
- small contour-grid execution

The optimized Diesel implementation was separately compared against the original supplied solver on the full Refuse drive cycle and reproduced its summary and time-series values to machine precision when given identical inputs.

## File structure

```text
app.py                    Streamlit interface and explicit run control
defaults.py               Vehicle/powertrain presets + public references
drive_cycle.py            Drive-cycle loading, mapping, conversion, validation
diesel.py                 Common Diesel solver + Diesel contour sweep
electric.py               Shared FCEV/BEV solver + contour sweeps
plotting.py               Input, time-series, SOC, and contour figures
BASELINE_RESULTS.csv       Final reference outputs
refuse.csv            NLR Neighborhood Refuse Truck default cycle
bus.csv               Orange County Bus default cycle
drayage.csv           Corrected Drayage default cycle
longhaul.csv          Fleet DNA Long-Haul default cycle
verify_baseline.py  Model-level verification
requirements.txt          Python dependencies
```


## Flat GitHub layout

This package intentionally uses no subfolders. Upload all files directly to the repository root. `app.py` imports `diesel.py` and `electric.py` directly, and the four built-in drive-cycle CSV files are read from the repository root.
