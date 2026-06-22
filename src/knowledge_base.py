"""Synthetic maintenance knowledge base for the RAG demos.

Nothing here is proprietary — it's hand-written, plausible content so the
retrieval + generation pipeline has something realistic to work with. Two things
are produced:

1. **Documents** (manuals, FMEA, past work-orders) written as Markdown files into
   ``data/knowledge_base/`` — the corpus for **document RAG** (Pattern A).
2. **A past-incident database** (``incident_database``) — each row is a historical
   event with a numeric *sensor signature* + how it was resolved — the corpus for
   **case-based RAG** (Pattern B).

FMEA = Failure Mode and Effects Analysis (a standard reliability-engineering table).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"


# --------------------------------------------------------------------------- #
# 1) Documents for Pattern A (document RAG)
# --------------------------------------------------------------------------- #
DOCUMENTS: dict[str, str] = {
    "manual_bearings.md": """
# Maintenance Manual — Bearings & Vibration

## Symptoms of bearing wear
Rising broadband vibration, especially at 1x and 2x shaft speed, is the earliest
indicator of bearing degradation. A steady climb in vibration amplitude over several
operating cycles usually precedes spalling of the bearing races.

## Recommended action
When vibration RMS exceeds 1.5x the healthy baseline, schedule a bearing inspection at
the next maintenance window. If vibration exceeds 3x baseline, treat as urgent: stop
the unit to avoid secondary damage to the shaft and housing. Re-lubricate per the
schedule; if vibration persists after lubrication, replace the bearing assembly.

## Notes
Bearing failures rarely appear suddenly — trend the vibration signal. Combine with oil
debris analysis for confirmation.
""",
    "manual_overheating.md": """
# Maintenance Manual — Overheating & Exhaust Gas Temperature (EGT)

## Symptoms
A rising Exhaust Gas Temperature (EGT) margin erosion indicates the engine is working
harder to produce the same thrust — a classic sign of compressor fouling or turbine
section wear. Process-temperature spikes correlate with reduced cooling efficiency.

## Recommended action
First rule out a sensor fault by cross-checking redundant temperature probes. If EGT is
genuinely elevated, perform a compressor wash to remove fouling. If high EGT persists
after washing, inspect the turbine section for blade erosion. Persistent overheating
must not be ignored — it accelerates creep damage to hot-section components.
""",
    "manual_fuel_system.md": """
# Maintenance Manual — Fuel System

## Symptoms
Fluctuating or drifting fuel flow at a fixed throttle setting suggests a failing fuel
metering valve, a partially blocked nozzle, or a degrading fuel pump. Low fuel pressure
combined with unstable flow points to pump wear.

## Recommended action
Inspect and clean fuel nozzles; check the fuel filter for clogging and replace if the
differential pressure is high. If flow instability remains, test the fuel metering
valve actuator. A worn fuel pump should be replaced before it causes flameout risk.
""",
    "manual_lubrication.md": """
# Maintenance Manual — Lubrication & Oil System

## Symptoms
Falling oil pressure or rising oil temperature indicates lubrication problems: low oil
level, a failing oil pump, or a clogged oil filter. Metal particles in oil debris
analysis indicate active wear of a lubricated component (often bearings or gears).

## Recommended action
Check oil level and top up. Replace the oil filter if the bypass indicator is tripped.
If oil pressure remains low with adequate oil, suspect the oil pump. Always investigate
oil debris findings — they are a direct window into internal wear.
""",
    "manual_milling_tool_wear.md": """
# Maintenance Manual — Milling Machine Tool Wear

## Symptoms
High accumulated tool-wear minutes combined with rising torque and rotational-speed
deviation indicates a dull or chipped cutting tool. Overstrain failures occur when high
torque is applied with a worn tool, especially on low-quality (type L) product variants.

## Recommended action
Replace the cutting tool when tool wear exceeds the rated life or when torque rises
sharply at constant feed. For type L products, lower the feed rate to reduce overstrain
risk. Inspect the spindle for runout if speed deviation is observed.
""",
    "fmea.md": """
# FMEA — Failure Mode and Effects Analysis (rotating equipment)

| ID | Failure mode | Likely cause | Effect | Severity (1-10) | Recommended action |
|----|--------------|--------------|--------|-----------------|--------------------|
| FM-01 | Bearing spalling | Lubrication breakdown, fatigue | High vibration, shaft damage | 8 | Trend vibration; re-lubricate; replace bearing |
| FM-02 | Compressor fouling | Airborne contaminants | EGT margin erosion, power loss | 6 | Compressor wash |
| FM-03 | Turbine blade erosion | Hot-section creep | High EGT, efficiency loss | 9 | Inspect/replace turbine blades |
| FM-04 | Fuel nozzle clogging | Fuel contamination | Unstable fuel flow, flameout risk | 7 | Clean/replace nozzles, replace filter |
| FM-05 | Oil pump wear | Wear, age | Low oil pressure, lubrication loss | 8 | Replace oil pump |
| FM-06 | Tool overstrain (milling) | Worn tool + high torque | Tool breakage, scrap parts | 5 | Replace tool; reduce feed on type L |
""",
    "workorder_history.md": """
# Past Work-Order Highlights

## WO-2207 — Engine #14, high vibration
Vibration climbed to 2.8x baseline over 12 cycles. Re-lubrication gave no improvement.
Bearing assembly replaced; vibration returned to baseline. Root cause: race spalling
(FM-01). Downtime 6 h.

## WO-2231 — Engine #03, high EGT
EGT margin eroded ~4% over a month. Compressor wash performed; EGT recovered ~3%.
Scheduled turbine inspection at next window as a precaution (FM-02 / FM-03).

## WO-2240 — Engine #21, unstable fuel flow
Fuel flow oscillated at cruise. Fuel filter found clogged (high differential pressure),
replaced; nozzles cleaned. Flow stabilised. Root cause FM-04.

## WO-2255 — Mill #07, repeated tool overstrain
Type L parts scrapped due to tool breakage. Tool life limit reduced and feed rate
lowered 15%; overstrain failures stopped (FM-06).
""",
}


def write_documents(dest: Path | str = KB_DIR) -> Path:
    """Write the synthetic documents to disk; return the directory."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in DOCUMENTS.items():
        (dest / name).write_text(text.strip() + "\n", encoding="utf-8")
    return dest


# --------------------------------------------------------------------------- #
# 2) Past-incident database for Pattern B (case-based RAG)
# --------------------------------------------------------------------------- #
# Each failure mode has a characteristic *signature* across 6 normalised sensors.
# Sensors: vibration, egt (exhaust gas temp), fuel_flow_var, oil_pressure, rpm_dev, temp
SENSOR_NAMES = ["vibration", "egt", "fuel_flow_var", "oil_pressure", "rpm_dev", "temp"]

_FAILURE_MODES = {
    # mode: (signature mean per sensor, resolution text)
    "bearing wear (FM-01)": (
        [2.6, 0.3, 0.2, -0.2, 0.4, 0.3],
        "Re-lubricated then replaced bearing assembly; vibration returned to baseline.",
    ),
    "compressor fouling (FM-02)": (
        [0.4, 2.2, 0.3, 0.0, 0.2, 1.4],
        "Performed compressor wash; EGT margin recovered.",
    ),
    "fuel system fault (FM-04)": (
        [0.3, 0.6, 2.5, -0.6, 0.3, 0.2],
        "Replaced clogged fuel filter and cleaned nozzles; fuel flow stabilised.",
    ),
    "lubrication loss (FM-05)": (
        [1.2, 0.7, 0.2, -2.4, 0.3, 0.9],
        "Topped up oil and replaced oil pump; oil pressure restored.",
    ),
    "tool overstrain (FM-06)": (
        [0.5, 0.2, 0.3, 0.0, 2.3, 0.4],
        "Replaced cutting tool and lowered feed rate on type L parts.",
    ),
}


def incident_database(n_per_mode: int = 12, seed: int = 7) -> pd.DataFrame:
    """Build a table of past incidents, each with a sensor signature + resolution.

    Returns a DataFrame with the 6 sensor columns plus ``failure_mode``,
    ``resolution`` and a human-readable ``description``.
    """
    rng = np.random.RandomState(seed)
    rows = []
    for mode, (mean, resolution) in _FAILURE_MODES.items():
        for i in range(n_per_mode):
            sig = np.array(mean) + rng.normal(0, 0.35, size=len(SENSOR_NAMES))
            row = {s: round(float(v), 3) for s, v in zip(SENSOR_NAMES, sig)}
            top = SENSOR_NAMES[int(np.argmax(np.abs(sig)))]
            row["failure_mode"] = mode
            row["resolution"] = resolution
            row["description"] = (
                f"Incident with elevated '{top}'; diagnosed as {mode}."
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    df.insert(0, "incident_id", [f"INC-{1000 + i}" for i in range(len(df))])
    return df


def new_reading(failure_mode: str | None = None, seed: int | None = None) -> dict:
    """Simulate a *new* incoming sensor reading to query against the database.

    If ``failure_mode`` is given, the reading is drawn near that mode's signature
    (useful for a deterministic demo); otherwise a random mode is chosen.
    """
    rng = np.random.RandomState(seed)
    if failure_mode is None:
        failure_mode = list(_FAILURE_MODES)[rng.randint(len(_FAILURE_MODES))]
    mean = _FAILURE_MODES[failure_mode][0]
    sig = np.array(mean) + rng.normal(0, 0.4, size=len(SENSOR_NAMES))
    return {s: round(float(v), 3) for s, v in zip(SENSOR_NAMES, sig)} | {
        "_true_mode": failure_mode
    }
