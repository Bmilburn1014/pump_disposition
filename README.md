# Pump Curve Disposition

Desktop Python tool for test engineers who currently disposition centrifugal pump curves in Excel.

It takes the dictionary your DAQ program already writes, checks each point’s waveforms, reduces hydraulics (including stand losses), fits a cleaned curve, and writes an Excel workbook you can still tweak before it goes to the customer.

## What it does

1. **Ingest** a LabVIEW TDMS session (or pickle / JSON / YAML / NPZ). ShopTech’s ~500 human-entry fields and `TestPoints/Point_00N` waveforms are mapped automatically.
2. **Waveform QA** against ANSI/HI 14.6 / ISO 9906 fluctuation tables, plus shop heuristics for drift, flatlined sensors, spikes, instability, and suction-pressure high-frequency content (cavitation hint).
3. **Hydraulic reduction** — flange total head, velocity heads, inlet/outlet friction, NPSHA, efficiency, affinity correction to rated speed.
4. **Curve cleanup** — include/exclude points, 2nd-order (default) polynomial through included points, guarantee-point check for grades 1B/1E/1U/2B/2U/3B.
5. **Export** a lean `.xlsx` with Test / Points / Waveform QA / Fitted curve / Customer curve sheets.

The engineer always has the last word: force a point valid or invalid and write a note.

## Run

```bash
cd pump_disposition
pip install -r requirements.txt
python run_pumpdisp.py
```

Headless demo workbook (no GUI):

```bash
python -m pumpdisp --demo-export demo_test.xlsx --no-gui
```

Real TDMS file:

```bash
python -m pumpdisp "../TDMS_test 1.tdms" --export TDMS_test_1_disposition.xlsx --no-gui
```

File → Open DAQ file in the GUI also accepts `*.tdms`.

## Expected DAQ shape

One session dict, list of points, waveforms as arrays or `{t, y, unit, fs}`:

```python
{
  "serial": "P-77821",
  "points": [
    {
      "point_id": "TP01",
      "waveforms": {
        "suction_p": {"y": [...], "t": [...], "unit": "psi", "fs": 200},
        "discharge_p": {...},
        "flow_rate": {...},
        "rpm": {...},
        "shaft_power": {...},
        "fluid_temp": {...}
      }
    }
  ]
}
```

Copy `pumpdisp/stands/example_closed_loop.yaml` per test stand and add whatever aliases your DAQ actually uses. Channel names vary by stand; the mapping file is the contract, not the Python code.

## Fluctuation rule

HI/ISO “amplitude of fluctuation as % of mean” is implemented as half of peak-to-peak divided by |mean|. Peak-to-peak and CV are also stored on the Waveform QA sheet if your shop uses a different reading of that table.
