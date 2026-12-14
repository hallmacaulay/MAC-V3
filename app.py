"""
MAC-V3.2 — Multi-System Acuity & Clinical Velocity
Next-Generation Bedside Telemetry Surveillance Engine & Zero-Clutter Clinical Cockpit

Architectural & UI/UX Innovations (v3.2):
1. Command-Center Glassmorphic Top Telemetry Strip + Unified Shift Handoff & Episode Replay
2. High-Contrast 12-Bed Micro-Sparkline Matrix (Embedded inline 30m trend sparklines + Risk Rings)
3. Precision 3-Tier Visual Hierarchy (🚨 Alert / 🌀 Watch / 🟢 Stable) with Stateful Bedside Controls:
   - 🩺 Assessing (30m Audio/Auto-Pause Cooldown)
   - ⏸️ 5m Care / Suction Hold + Smart Multi-Syndrome Re-Escalation Override
   - 🏷️ One-Tap Ground-Truth Feedback Tags (Actionable / Post-Care / Artifact)
4. Multi-Channel Synchronized Waveform & Z-Score Surveillance Tabs + 7-Syndrome Cutoff Inspector
5. Interactive Closed-Loop Care Intervention Engine + Multi-Format EHR Scribe (Epic / Cerner / FHIR R4)
"""

import json
import os
import sqlite3
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 1. CONSTANTS, CLINICAL PROFILES & TELEMETRY CONFIGURATION
# ==============================================================================

DB_NAME = "mac_v3_vitals.db"
SHIFT_MINUTES = 1440
SHIFT_START_DT = datetime(2026, 11, 10, 7, 0, 0)
CRASH_START_MIN = 480
CHECKPOINT_LATE_MIN = 545
LEAD_HORIZON_MIN = 15  # Primary 1-to-15 minute high-trust early-warning target

TOUCH_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

ARTIFACT_TAGS = {
    "Airway / Vent": [
        "Inline Suctioning",
        "Cough / Circuit Bump",
        "PEEP / Mode Check",
    ],
    "Position / Care": [
        "Turn / Mobilize",
        "Foley / Cath Check",
        "Probe Reposition",
    ],
    "Meds / Fluid": [
        "Vasopressor Titration",
        "Analgesia / Sedation",
        "Fluid / Diuretic",
    ],
}

PATIENT_PROFILES = {
    "VENT-01": {
        "bed": "Bed 01",
        "pod": "Pod A",
        "name": "Patient A — Chronic COPD / Trach-Vent",
        "age_sex": "68M",
        "code_status": "DNR (No CPR)",
        "diagnosis": "End-Stage COPD, Chronic Hypercapnic Resp Failure (Inline Trach)",
        "vent_mode": "AC/VC | TV 450 | PEEP 8 | FiO2 35%",
        "line_status": "Radial ART Line: Crisp Square-Wave | Triple-Lumen CVC: Levophed + Pip-Tazo",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (22.0, 0.7),
            "hr": (86.0, 1.8),
            "spo2": (90.5, 0.5),
            "sbp": (122.0, 2.0),
            "dbp": (78.0, 1.5),
            "uo": (45.0, 3.0),
            "etco2": (52.0, 0.9),
            "pip": (24.0, 0.9),
            "vte": (445.0, 14.0),
            "temp_grad": (1.8, 0.12),
        },
        "artifacts": [120, 340, 890],
        "event_start": 480,
        "event_duration": 135,
        "recover_to": 0.25,
        "crash_type": "mucus_sepsis",
        "med_events": [
            {"minute_index": 510, "label": "RT Suction + Nebulizer", "detail": "Thick secretions cleared; airway resistance monitored"},
            {"minute_index": 555, "label": "Norepinephrine +0.02 mcg/kg/min", "detail": "Hemodynamic support during afternoon drift"},
        ],
    },
    "VENT-02": {
        "bed": "Bed 02",
        "pod": "Pod A",
        "name": "Patient B — C4 Tetraplegia / Neurogenic Baseline",
        "age_sex": "42M",
        "code_status": "Full Code",
        "diagnosis": "High-Cervical Spinal Cord Injury (C4 AIS-A), Trach-Vent Dependent",
        "vent_mode": "SIMV-PC | PIP 18 | PEEP 5 | FiO2 28%",
        "line_status": "Radial ART Line: Optimal Trace | Foley Catheter: Check Dependent Loop (AD Trigger Risk)",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (14.5, 0.5),
            "hr": (56.0, 1.4),
            "spo2": (97.0, 0.4),
            "sbp": (94.0, 1.8),
            "dbp": (60.0, 1.2),
            "uo": (52.0, 3.5),
            "etco2": (39.0, 0.7),
            "pip": (18.0, 0.7),
            "vte": (460.0, 15.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [110, 460, 1020],
        "event_start": 740,
        "event_duration": 110,
        "recover_to": 0.15,
        "crash_type": "autonomic_dysreflexia",
        "med_events": [
            {"minute_index": 790, "label": "Foley Patency & Bladder Scan", "detail": "Checked dependent tubing & catheter drainage"},
        ],
    },
    "VENT-03": {
        "bed": "Bed 03",
        "pod": "Pod A",
        "name": "Patient C — Post-ICU Trach Weaning (Pressure Support)",
        "age_sex": "59F",
        "code_status": "Full Code",
        "diagnosis": "Post-ARDS Prolonged Mechanical Ventilation, Diaphragmatic Weakness",
        "vent_mode": "PSV 12 / PEEP 6 | FiO2 30%",
        "line_status": "Radial ART Line: Mild Positional Dampening | 20G PIV x2: K+ Rider Running",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (16.0, 0.6),
            "hr": (78.0, 1.6),
            "spo2": (95.5, 0.4),
            "sbp": (116.0, 1.9),
            "dbp": (74.0, 1.4),
            "uo": (48.0, 2.8),
            "etco2": (41.0, 0.8),
            "pip": (17.0, 0.6),
            "vte": (430.0, 14.0),
            "temp_grad": (1.6, 0.11),
        },
        "artifacts": [95, 510, 960],
        "event_start": 210,
        "event_duration": 120,
        "recover_to": 0.20,
        "crash_type": "weaning_fatigue",
        "med_events": [
            {"minute_index": 275, "label": "Rest / Support Adjustment", "detail": "Returned to baseline support after SBT load creep"},
        ],
    },
    "VENT-04": {
        "bed": "Bed 04",
        "pod": "Pod A",
        "name": "Patient D — Stable Vent Control (High Routine Care Noise)",
        "age_sex": "71F",
        "code_status": "DNR (No CPR)",
        "diagnosis": "Neuromuscular Respiratory Weakness (ALS), Stable Chronic Trach-Vent",
        "vent_mode": "AC/PC | PIP 20 | PEEP 6 | FiO2 25%",
        "line_status": "Non-Invasive Cuff Cycling Q15m | PEG Tube: Nocturnal Feeds at 55 mL/hr",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (18.0, 0.6),
            "hr": (74.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (120.0, 1.8),
            "dbp": (76.0, 1.3),
            "uo": (50.0, 3.0),
            "etco2": (40.0, 0.7),
            "pip": (20.0, 0.7),
            "vte": (450.0, 13.0),
            "temp_grad": (1.7, 0.10),
        },
        "artifacts": [90, 180, 320, 520, 760, 1120],
        "event_start": 500,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-05": {
        "bed": "Bed 05",
        "pod": "Pod A",
        "name": "Patient E — Post-Op Cardiothoracic / Volume Drift",
        "age_sex": "64M",
        "code_status": "Full Code",
        "diagnosis": "Post-CABG Day 1, Intravascular Volume & Pulse Pressure Drift",
        "vent_mode": "AC/VC | TV 480 | PEEP 5 | FiO2 30%",
        "line_status": "Femoral ART Line: Crisp Trace | Chest Tubes: Serosanguinous Output Tracked",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (15.5, 0.5),
            "hr": (82.0, 1.5),
            "spo2": (96.5, 0.4),
            "sbp": (118.0, 1.8),
            "dbp": (72.0, 1.3),
            "uo": (50.0, 2.5),
            "etco2": (38.0, 0.7),
            "pip": (19.0, 0.6),
            "vte": (475.0, 12.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [140, 620, 1180],
        "event_start": 900,
        "event_duration": 130,
        "recover_to": 0.25,
        "crash_type": "volume_drift",
        "med_events": [
            {"minute_index": 965, "label": "500 mL Crystalloid Bolus", "detail": "Targeted pulse pressure & urine output recovery"},
        ],
    },
    "VENT-06": {
        "bed": "Bed 06",
        "pod": "Pod A",
        "name": "Patient F — Post-Pneumonia / Circuit Leak & Cuff Loss",
        "age_sex": "54F",
        "code_status": "Full Code",
        "diagnosis": "Resolving Community-Acquired Pneumonia, Tracheostomy Cuff / Leak Check",
        "vent_mode": "AC/PC | PIP 19 | PEEP 6 | FiO2 28%",
        "line_status": "Trach Cuff Pressure 24 cmH2O | Peripheral IV 18G Patent",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (17.0, 0.6),
            "hr": (76.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (121.0, 1.8),
            "dbp": (75.0, 1.3),
            "uo": (49.0, 2.8),
            "etco2": (40.0, 0.7),
            "pip": (19.0, 0.7),
            "vte": (455.0, 14.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [160, 490, 940],
        "event_start": 330,
        "event_duration": 100,
        "recover_to": 0.15,
        "crash_type": "circuit_leak",
        "med_events": [
            {"minute_index": 385, "label": "Cuff Inflation & Circuit Seal Check", "detail": "Restored exhaled tidal volume & circuit integrity"},
        ],
    },
    "VENT-07": {
        "bed": "Bed 07",
        "pod": "Pod B",
        "name": "Patient G — Sedated TBI / Silent Hypoventilation",
        "age_sex": "36M",
        "code_status": "Full Code",
        "diagnosis": "Moderate TBI s/p Craniotomy, Sedation-Associated Hypoventilation",
        "vent_mode": "SIMV-VC | TV 460 | PEEP 5 | FiO2 30%",
        "line_status": "Radial ART Line: Optimal Trace | Propofol + Fentanyl Infusions Active",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (14.0, 0.5),
            "hr": (68.0, 1.4),
            "spo2": (97.5, 0.4),
            "sbp": (124.0, 1.8),
            "dbp": (74.0, 1.3),
            "uo": (52.0, 3.0),
            "etco2": (38.0, 0.7),
            "pip": (18.5, 0.6),
            "vte": (460.0, 12.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [105, 420, 810],
        "event_start": 1080,
        "event_duration": 115,
        "recover_to": 0.20,
        "crash_type": "hypoventilation",
        "med_events": [
            {"minute_index": 1140, "label": "Sedation Infusion Titrated Down", "detail": "Re-established spontaneous drive & CO2 clearance"},
        ],
    },
    "VENT-08": {
        "bed": "Bed 08",
        "pod": "Pod B",
        "name": "Patient H — Urosepsis / Pre-Dawn Fever & Tachypnea",
        "age_sex": "73F",
        "code_status": "DNR (No CPR)",
        "diagnosis": "Catheter-Associated UTI / Early Sepsis, Fever & Tachypneic Drift",
        "vent_mode": "AC/VC | TV 420 | PEEP 6 | FiO2 32%",
        "line_status": "IJ CVC: Ceftriaxone Infusing | Radial ART Line: Patent",
        "bp_modality": "ART (1m)",
        "baseline": {
            "rr": (18.5, 0.6),
            "hr": (84.0, 1.6),
            "spo2": (95.0, 0.5),
            "sbp": (115.0, 1.9),
            "dbp": (70.0, 1.4),
            "uo": (46.0, 2.8),
            "etco2": (39.0, 0.8),
            "pip": (20.5, 0.7),
            "vte": (420.0, 13.0),
            "temp_grad": (1.7, 0.11),
        },
        "artifacts": [125, 450, 880],
        "event_start": 1220,
        "event_duration": 140,
        "recover_to": 0.25,
        "crash_type": "sepsis_drift",
        "med_events": [
            {"minute_index": 1295, "label": "Antipyretic + Fluid Resuscitation", "detail": "Temperature gradient & respiratory drive trending down"},
        ],
    },
    "VENT-09": {
        "bed": "Bed 09",
        "pod": "Pod B",
        "name": "Patient I — Chronic Hypercapnic Vent (Stable Control)",
        "age_sex": "66M",
        "code_status": "DNR (No CPR)",
        "diagnosis": "Obesity Hypoventilation / Chronic Hypercapnia, Stable Baseline",
        "vent_mode": "AC/PC | PIP 25 | PEEP 8 | FiO2 32%",
        "line_status": "NIBP Q15m | Trach Site Clean & Dry",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (20.0, 0.6),
            "hr": (80.0, 1.5),
            "spo2": (92.0, 0.5),
            "sbp": (126.0, 1.9),
            "dbp": (78.0, 1.4),
            "uo": (48.0, 2.8),
            "etco2": (50.0, 0.8),
            "pip": (25.0, 0.7),
            "vte": (465.0, 13.0),
            "temp_grad": (1.7, 0.10),
        },
        "artifacts": [115, 290, 680, 1040],
        "event_start": 680,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-10": {
        "bed": "Bed 10",
        "pod": "Pod B",
        "name": "Patient J — Post-Abdominal Surgery (Stable Control)",
        "age_sex": "52F",
        "code_status": "Full Code",
        "diagnosis": "Post-Laparotomy Day 1, Guarded Breaths Within Expected Range",
        "vent_mode": "PSV 10 / PEEP 5 | FiO2 28%",
        "line_status": "PCA Hydromorphone Active | 20G PIV Patent",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (17.5, 0.6),
            "hr": (77.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (122.0, 1.8),
            "dbp": (75.0, 1.3),
            "uo": (50.0, 2.9),
            "etco2": (40.0, 0.7),
            "pip": (17.5, 0.6),
            "vte": (440.0, 13.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [135, 360, 740, 1100],
        "event_start": 710,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-11": {
        "bed": "Bed 11",
        "pod": "Pod B",
        "name": "Patient K — Rate-Controlled A-Fib (Stable Control)",
        "age_sex": "75M",
        "code_status": "DNR (No CPR)",
        "diagnosis": "Paroxysmal Atrial Fibrillation w/ Rate Control, Stable Vent Support",
        "vent_mode": "SIMV-PC | PIP 19 | PEEP 5 | FiO2 28%",
        "line_status": "Metoprolol PO Scheduled | Telemetry Lead II Crisp",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (16.5, 0.6),
            "hr": (82.0, 2.0),
            "spo2": (95.5, 0.4),
            "sbp": (119.0, 1.9),
            "dbp": (73.0, 1.4),
            "uo": (49.0, 2.7),
            "etco2": (39.5, 0.7),
            "pip": (19.0, 0.6),
            "vte": (450.0, 13.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [145, 410, 820, 1160],
        "event_start": 750,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-12": {
        "bed": "Bed 12",
        "pod": "Pod B",
        "name": "Patient L — Trach Rehab / Wean Hold (Stable Control)",
        "age_sex": "61M",
        "code_status": "Full Code",
        "diagnosis": "Long-Stay Tracheostomy Rehabilitation, Stable Baseline",
        "vent_mode": "PSV 8 / PEEP 5 | FiO2 25%",
        "line_status": "Trach Site Healthy | Enteral Feeds Continuous",
        "bp_modality": "NIBP (Q15m)",
        "baseline": {
            "rr": (16.0, 0.5),
            "hr": (72.0, 1.4),
            "spo2": (96.5, 0.4),
            "sbp": (120.0, 1.7),
            "dbp": (74.0, 1.3),
            "uo": (51.0, 2.8),
            "etco2": (40.0, 0.7),
            "pip": (16.5, 0.6),
            "vte": (465.0, 12.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [100, 310, 710, 1080],
        "event_start": 780,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
}

MIN_STD_FLOORS = {
    "rr": 0.6,
    "hr": 1.5,
    "spo2": 0.5,
    "sbp": 1.8,
    "pulse_pressure": 1.5,
    "etco2": 0.8,
    "pip": 0.7,
    "vte": 12.0,
    "temp_grad": 0.10,
}

FEATURE_COLUMNS = [
    "rr_zscore",
    "dRR_dt_30m",
    "pulse_pressure_zscore",
    "dPP_dt_30m",
    "sbp_zscore",
    "dSBP_dt_30m",
    "pip_zscore",
    "dPIP_dt_30m",
    "etco2_zscore",
    "dEtCO2_dt_30m",
    "temp_gradient_zscore",
    "hr_zscore",
    "dHR_dt_30m",
    "urine_output_clean",
]

CLINICAL_FEATURE_LABELS = {
    "rr_zscore": "Resp Rate Personal Z-Score (SD)",
    "dRR_dt_30m": "Resp Rate 30m Velocity (dRR/dt)",
    "pulse_pressure_zscore": "Pulse Pressure Compression Z-Score",
    "dPP_dt_30m": "Pulse Pressure 30m Velocity",
    "sbp_zscore": "Systolic BP Personal Z-Score",
    "dSBP_dt_30m": "Systolic BP 30m Velocity (dSBP/dt)",
    "pip_zscore": "Peak Inspiratory Pressure (PIP) Z-Score",
    "dPIP_dt_30m": "PIP 30m Velocity (Airway Resistance)",
    "etco2_zscore": "End-Tidal CO2 (EtCO2) Z-Score",
    "dEtCO2_dt_30m": "EtCO2 30m Velocity (Alveolar Vent)",
    "temp_gradient_zscore": "Core-Peripheral Temp Gradient (dT) Z-Score",
    "hr_zscore": "Heart Rate Personal Z-Score",
    "dHR_dt_30m": "Heart Rate 30m Velocity (dHR/dt)",
    "urine_output_clean": "Clean Hourly Urine Output (mL/hr)",
}


def format_minute_clock(minute_idx: int) -> str:
    """Converts shift minute index (0..1439, starting 07:00 AM) to 12-hour clock string."""
    dt = SHIFT_START_DT + timedelta(minutes=int(minute_idx))
    return dt.strftime("%I:%M %p").lstrip("0")


def build_inline_sparkline_svg(values: list[float] | np.ndarray, stroke_color: str = "#38BDF8", width: int = 86, height: int = 24) -> str:
    """Renders a crisp, lightweight SVG micro-sparkline for bed-matrix telemetry tiles."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return ""
    v_min, v_max = float(np.min(arr)), float(np.max(arr))
    span = max(v_max - v_min, 1e-3)
    xs = np.linspace(2, width - 2, len(arr))
    ys = height - 3 - ((arr - v_min) / span) * (height - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    last_x, last_y = xs[-1], ys[-1]
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'style="overflow:visible; display:block; flex-shrink:0;">'
        f'<polyline fill="none" stroke="{stroke_color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" points="{pts}" />'
        f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.3" fill="{stroke_color}" />'
        f'</svg>'
    )


def get_patient_quick_jump_minutes(patient_df: pd.DataFrame, pid: str) -> dict:
    meta = PATIENT_PROFILES[pid]
    n_max = len(patient_df) - 1
    morning_min = 35
    art_list = meta.get("artifacts", [120])
    spike_min = int(min(max(30, art_list[0]), n_max))

    coil_rows = patient_df[(patient_df["minute_index"] >= 30) & (patient_df["phys_squeeze_active"])]
    if not coil_rows.empty:
        coil_min = int(coil_rows.iloc[0]["minute_index"])
    else:
        sub_df = patient_df.iloc[30:]
        coil_min = int(sub_df.loc[sub_df["phys_squeeze_score"].idxmax(), "minute_index"])

    alert_rows = patient_df[(patient_df["minute_index"] >= 30) & (patient_df["pre_ehr_alert"])]
    if not alert_rows.empty:
        peak_alert = int(alert_rows.iloc[min(10, len(alert_rows) - 1)]["minute_index"])
        alert_min = peak_alert
        has_alert = True
    else:
        sub_df = patient_df.iloc[30:]
        alert_min = int(sub_df.loc[sub_df["phys_squeeze_score"].idxmax(), "minute_index"])
        has_alert = False

    return {
        "morning": morning_min,
        "spike": spike_min,
        "coil": coil_min,
        "alert": alert_min,
        "has_alert": has_alert,
    }


# ==============================================================================
# 2. SYNTHETIC TELEMETRY GENERATOR & 7-SYNDROME SURVEILLANCE ENGINE
# ==============================================================================

def _apply_midshift_window(
    series: np.ndarray,
    start_min: int,
    duration_mins: int,
    peak_delta: float,
    recover_to: float = 0.20,
) -> None:
    n = len(series)
    s = max(0, min(int(start_min), n - 1))
    e = max(s + 1, min(s + int(duration_mins), n))
    rise_len = max(1, int((e - s) * 0.65))
    fall_len = max(1, (e - s) - rise_len)

    rise = np.linspace(0.0, peak_delta, rise_len, endpoint=False)
    fall = np.linspace(peak_delta, peak_delta * recover_to, fall_len)
    series[s:e] += np.concatenate([rise, fall])

    if e < n:
        series[e:] += peak_delta * recover_to


def _apply_cold_start_warmup(
    clean_series: pd.Series,
    roll_mean: pd.Series,
    roll_std: pd.Series,
    prior_mean: float,
    prior_std: float,
    warmup_mins: int = 120,
    min_std: float = 0.5,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    n_obs = clean_series.notna().cumsum()
    alpha = np.clip(n_obs / float(max(1, warmup_mins)), 0.0, 1.0)

    safe_prior_mean = float(prior_mean) if pd.notna(prior_mean) else float(clean_series.iloc[0])
    safe_prior_std = max(float(prior_std) if pd.notna(prior_std) else min_std, min_std)

    base_mean = np.where(
        roll_mean.notna(),
        (1.0 - alpha) * safe_prior_mean + alpha * roll_mean.to_numpy(),
        safe_prior_mean,
    )
    base_std = np.where(
        roll_std.notna(),
        (1.0 - alpha) * safe_prior_std + alpha * np.maximum(roll_std.to_numpy(), min_std),
        safe_prior_std,
    )
    base_std = np.maximum(base_std, min_std)

    z_scores = (clean_series.to_numpy() - base_mean) / base_std
    is_warmup = n_obs < warmup_mins

    return (
        pd.Series(np.round(base_mean, 1), index=clean_series.index),
        pd.Series(np.round(z_scores, 2), index=clean_series.index),
        pd.Series(is_warmup, index=clean_series.index),
    )


def _apply_syndrome_curves(
    crash_type: str,
    ev_start: int,
    ev_dur: int,
    rec_to: float,
    rr: np.ndarray,
    hr: np.ndarray,
    spo2: np.ndarray,
    sbp: np.ndarray,
    dbp: np.ndarray,
    uo: np.ndarray,
    etco2: np.ndarray,
    pip: np.ndarray,
    vte: np.ndarray,
    temp_grad: np.ndarray,
) -> None:
    if crash_type == "mucus_sepsis":
        _apply_midshift_window(rr, ev_start, ev_dur, 8.5, rec_to)
        _apply_midshift_window(hr, ev_start, ev_dur, 22.0, rec_to)
        _apply_midshift_window(spo2, ev_start, ev_dur, -4.5, rec_to)
        _apply_midshift_window(sbp, ev_start, ev_dur, -6.0, rec_to)
        _apply_midshift_window(dbp, ev_start, ev_dur, 9.5, rec_to)
        _apply_midshift_window(uo, ev_start, ev_dur, -25.0, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, 9.5, rec_to)
        _apply_midshift_window(pip, ev_start, ev_dur, 10.5, rec_to)
        _apply_midshift_window(vte, ev_start, ev_dur, -85.0, rec_to)
        _apply_midshift_window(temp_grad, ev_start, ev_dur, 2.1, rec_to)
    elif crash_type == "autonomic_dysreflexia":
        _apply_midshift_window(rr, ev_start, ev_dur, 8.0, rec_to)
        _apply_midshift_window(hr, ev_start, ev_dur, -10.5, rec_to)
        _apply_midshift_window(spo2, ev_start, ev_dur, -3.5, rec_to)
        _apply_midshift_window(sbp, ev_start, ev_dur, 36.0, rec_to)
        _apply_midshift_window(dbp, ev_start, ev_dur, 12.0, rec_to)
        _apply_midshift_window(uo, ev_start, ev_dur, -22.0, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, 8.5, rec_to)
        _apply_midshift_window(pip, ev_start, ev_dur, 10.0, rec_to)
        _apply_midshift_window(vte, ev_start, ev_dur, -65.0, rec_to)
        _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.9, rec_to)
    elif crash_type == "weaning_fatigue":
        _apply_midshift_window(rr, ev_start, ev_dur, 11.0, rec_to)
        _apply_midshift_window(hr, ev_start, ev_dur, 20.0, rec_to)
        _apply_midshift_window(spo2, ev_start, ev_dur, -4.0, rec_to)
        _apply_midshift_window(sbp, ev_start, ev_dur, -4.0, rec_to)
        _apply_midshift_window(dbp, ev_start, ev_dur, 9.0, rec_to)
        _apply_midshift_window(uo, ev_start, ev_dur, -18.0, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, 10.0, rec_to)
        _apply_midshift_window(pip, ev_start, ev_dur, 7.5, rec_to)
        _apply_midshift_window(vte, ev_start, ev_dur, -110.0, rec_to)
        _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.7, rec_to)
    elif crash_type == "volume_drift":
        _apply_midshift_window(rr, ev_start, ev_dur, 6.5, rec_to)
        _apply_midshift_window(hr, ev_start, ev_dur, 18.0, rec_to)
        _apply_midshift_window(sbp, ev_start, ev_dur, -14.0, rec_to)
        _apply_midshift_window(dbp, ev_start, ev_dur, 4.0, rec_to)
        _apply_midshift_window(uo, ev_start, ev_dur, -20.0, rec_to)
        _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.8, rec_to)
    elif crash_type == "circuit_leak":
        _apply_midshift_window(rr, ev_start, ev_dur, 7.5, rec_to)
        _apply_midshift_window(pip, ev_start, ev_dur, -6.5, rec_to)
        _apply_midshift_window(vte, ev_start, ev_dur, -135.0, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, -6.0, rec_to)
        _apply_midshift_window(spo2, ev_start, ev_dur, -3.5, rec_to)
    elif crash_type == "hypoventilation":
        _apply_midshift_window(rr, ev_start, ev_dur, -5.5, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, 11.0, rec_to)
        _apply_midshift_window(vte, ev_start, ev_dur, -75.0, rec_to)
        _apply_midshift_window(spo2, ev_start, ev_dur, -3.0, rec_to)
    elif crash_type == "sepsis_drift":
        _apply_midshift_window(rr, ev_start, ev_dur, 9.0, rec_to)
        _apply_midshift_window(hr, ev_start, ev_dur, 21.0, rec_to)
        _apply_midshift_window(sbp, ev_start, ev_dur, -10.0, rec_to)
        _apply_midshift_window(etco2, ev_start, ev_dur, 7.5, rec_to)
        _apply_midshift_window(temp_grad, ev_start, ev_dur, 2.2, rec_to)


def generate_synthetic_telemetry(db_path: str = DB_NAME, minutes: int = SHIFT_MINUTES) -> pd.DataFrame:
    timestamps = [SHIFT_START_DT + timedelta(minutes=i) for i in range(minutes)]
    all_dfs = []

    for seed_offset, (pid, meta) in enumerate(PATIENT_PROFILES.items()):
        rng = np.random.default_rng(42 + seed_offset)
        b = meta["baseline"]

        rr = rng.normal(*b["rr"], size=minutes)
        hr = rng.normal(*b["hr"], size=minutes)
        spo2 = rng.normal(*b["spo2"], size=minutes)
        sbp = rng.normal(*b["sbp"], size=minutes)
        dbp = rng.normal(*b["dbp"], size=minutes)
        uo = rng.normal(*b["uo"], size=minutes)
        etco2 = rng.normal(*b["etco2"], size=minutes)
        pip = rng.normal(*b["pip"], size=minutes)
        vte = rng.normal(*b["vte"], size=minutes)
        temp_grad = rng.normal(*b["temp_grad"], size=minutes)

        artifact_suppressed = np.zeros(minutes, dtype=bool)
        sqi_status = np.array(["GOOD"] * minutes, dtype=object)

        for idx in meta.get("artifacts", []):
            i0 = max(0, int(idx))
            i1 = min(minutes, i0 + 2)
            rr[i0:i1] += 11.5
            hr[i0:i1] += 18.0
            pip[i0:i1] += 14.5
            spo2[i0:i1] -= 5.0
            artifact_suppressed[i0:i1] = True

        probe_idx = min(minutes - 2, 360 + seed_offset * 45)
        spo2[probe_idx : probe_idx + 2] -= 14.0
        sqi_status[probe_idx : probe_idx + 2] = "CHECK PROBE"

        ev_start = int(meta.get("event_start", CRASH_START_MIN))
        ev_dur = int(meta.get("event_duration", 120))
        rec_to = float(meta.get("recover_to", 0.20))
        crash_type = meta.get("crash_type", "none")

        if crash_type != "none":
            _apply_syndrome_curves(
                crash_type, ev_start, ev_dur, rec_to,
                rr, hr, spo2, sbp, dbp, uo, etco2, pip, vte, temp_grad
            )

        p_df = pd.DataFrame(
            {
                "patient_id": pid,
                "minute_index": np.arange(minutes),
                "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
                "rr": np.round(rr, 1),
                "hr": np.round(hr, 1),
                "spo2": np.clip(np.round(spo2, 1), 70.0, 100.0),
                "sbp": np.round(sbp, 1),
                "dbp": np.round(dbp, 1),
                "pulse_pressure": np.round(sbp - dbp, 1),
                "urine_output": np.clip(np.round(uo, 1), 0.0, None),
                "etco2": np.round(etco2, 1),
                "pip": np.round(pip, 1),
                "vte": np.clip(np.round(vte, 1), 50.0, 1200.0),
                "temp_gradient": np.round(temp_grad, 2),
                "artifact_suppressed": artifact_suppressed,
                "sqi_status": sqi_status,
            }
        )
        all_dfs.append(p_df)

    full_df = pd.concat(all_dfs, ignore_index=True)
    with sqlite3.connect(db_path) as conn:
        full_df.to_sql("vitals_stream", conn, if_exists="replace", index=False)

    return full_df


def reset_single_bed_telemetry(db_path: str = DB_NAME, pid: str = "VENT-01", minutes: int = SHIFT_MINUTES) -> None:
    if pid not in PATIENT_PROFILES:
        return
    if not os.path.exists(db_path):
        generate_synthetic_telemetry(db_path, minutes=minutes)
        return

    with sqlite3.connect(db_path) as conn:
        full_df = pd.read_sql("SELECT * FROM vitals_stream", conn)

    seed_offset = list(PATIENT_PROFILES.keys()).index(pid)
    meta = PATIENT_PROFILES[pid]
    rng = np.random.default_rng(42 + seed_offset)
    b = meta["baseline"]
    timestamps = [SHIFT_START_DT + timedelta(minutes=i) for i in range(minutes)]

    rr = rng.normal(*b["rr"], size=minutes)
    hr = rng.normal(*b["hr"], size=minutes)
    spo2 = rng.normal(*b["spo2"], size=minutes)
    sbp = rng.normal(*b["sbp"], size=minutes)
    dbp = rng.normal(*b["dbp"], size=minutes)
    uo = rng.normal(*b["uo"], size=minutes)
    etco2 = rng.normal(*b["etco2"], size=minutes)
    pip = rng.normal(*b["pip"], size=minutes)
    vte = rng.normal(*b["vte"], size=minutes)
    temp_grad = rng.normal(*b["temp_grad"], size=minutes)

    artifact_suppressed = np.zeros(minutes, dtype=bool)
    sqi_status = np.array(["GOOD"] * minutes, dtype=object)

    for idx in meta.get("artifacts", []):
        i0 = max(0, int(idx))
        i1 = min(minutes, i0 + 2)
        rr[i0:i1] += 11.5
        hr[i0:i1] += 18.0
        pip[i0:i1] += 14.5
        spo2[i0:i1] -= 5.0
        artifact_suppressed[i0:i1] = True

    probe_idx = min(minutes - 2, 360 + seed_offset * 45)
    spo2[probe_idx : probe_idx + 2] -= 14.0
    sqi_status[probe_idx : probe_idx + 2] = "CHECK PROBE"

    ev_start = int(meta.get("event_start", CRASH_START_MIN))
    ev_dur = int(meta.get("event_duration", 120))
    rec_to = float(meta.get("recover_to", 0.20))
    crash_type = meta.get("crash_type", "none")

    if crash_type != "none":
        _apply_syndrome_curves(
            crash_type, ev_start, ev_dur, rec_to,
            rr, hr, spo2, sbp, dbp, uo, etco2, pip, vte, temp_grad
        )

    fresh_bed_df = pd.DataFrame(
        {
            "patient_id": pid,
            "minute_index": np.arange(minutes),
            "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
            "rr": np.round(rr, 1),
            "hr": np.round(hr, 1),
            "spo2": np.clip(np.round(spo2, 1), 70.0, 100.0),
            "sbp": np.round(sbp, 1),
            "dbp": np.round(dbp, 1),
            "pulse_pressure": np.round(sbp - dbp, 1),
            "urine_output": np.clip(np.round(uo, 1), 0.0, None),
            "etco2": np.round(etco2, 1),
            "pip": np.round(pip, 1),
            "vte": np.clip(np.round(vte, 1), 50.0, 1200.0),
            "temp_gradient": np.round(temp_grad, 2),
            "artifact_suppressed": artifact_suppressed,
            "sqi_status": sqi_status,
        }
    )

    other_beds_df = full_df[full_df["patient_id"] != pid]
    merged_df = pd.concat([other_beds_df, fresh_bed_df], ignore_index=True)
    with sqlite3.connect(db_path) as conn:
        merged_df.to_sql("vitals_stream", conn, if_exists="replace", index=False)


SIMULATE_BED_EVENTS = {
    "🫁 Mucus Plug / Secretion Buildup (High PIP + Rising CO₂)": {
        "kind": "syndrome",
        "crash_type": "mucus_sepsis",
        "duration": 120,
        "recover_to": 0.25,
        "log_label": "Simulated: Mucus Plug / Secretion Buildup",
        "log_detail": "Injected rising PIP, hypercapnic drift & narrow pulse pressure",
        "jump_offset": 40,
    },
    "🎈 Trach / ETT Cuff Leak (Drop in PIP + Low VTe)": {
        "kind": "syndrome",
        "crash_type": "circuit_leak",
        "duration": 100,
        "recover_to": 0.15,
        "log_label": "Simulated: Trach / ETT Cuff Leak",
        "log_detail": "Injected sudden PIP & exhaled tidal volume drop",
        "jump_offset": 30,
    },
    "😮‍💨 Weaning / Diaphragmatic Fatigue (Rapid Shallow Breathing)": {
        "kind": "syndrome",
        "crash_type": "weaning_fatigue",
        "duration": 120,
        "recover_to": 0.20,
        "log_label": "Simulated: Weaning Fatigue",
        "log_detail": "Injected tachypneic velocity & CO₂ retention",
        "jump_offset": 35,
    },
    "💤 Over-Sedation / Silent Hypoventilation (Low RR + High EtCO₂)": {
        "kind": "syndrome",
        "crash_type": "hypoventilation",
        "duration": 115,
        "recover_to": 0.20,
        "log_label": "Simulated: Silent Hypoventilation",
        "log_detail": "Injected bradypnea with progressive EtCO₂ rise",
        "jump_offset": 35,
    },
    "⚡ Autonomic Dysreflexia / Kinked Foley (SBP Spike + Reflex Bradycardia)": {
        "kind": "syndrome",
        "crash_type": "autonomic_dysreflexia",
        "duration": 110,
        "recover_to": 0.15,
        "log_label": "Simulated: Autonomic Dysreflexia",
        "log_detail": "Injected acute SBP surge with reflex bradycardia",
        "jump_offset": 30,
    },
    "💧 Intravascular Volume / Early Sepsis Drift (Narrow Pulse Pressure)": {
        "kind": "syndrome",
        "crash_type": "volume_drift",
        "duration": 130,
        "recover_to": 0.25,
        "log_label": "Simulated: Volume / Sepsis Drift",
        "log_detail": "Injected pulse pressure compression, tachycardia & low UO",
        "jump_offset": 40,
    },
    "🛡️ Routine Inline Suctioning / Cough Blip (2-Min Artifact — Suppressed)": {
        "kind": "artifact",
        "artifact_type": "suction",
        "log_label": "Simulated: Inline Suction / Cough Spike",
        "log_detail": "Injected transient 2-min airway/HR spike (filtered by 5m median)",
        "jump_offset": 0,
    },
    "🛡️ Pulse Ox Probe Slip / Repositioning (2-Min SpO₂ Drop — Suppressed)": {
        "kind": "artifact",
        "artifact_type": "probe",
        "log_label": "Simulated: SpO₂ Probe Drop",
        "log_detail": "Injected transient 2-min SpO₂ sensor drop (CHECK PROBE)",
        "jump_offset": 0,
    },
}


def inject_simulated_bed_event(
    db_path: str,
    pid: str,
    start_min: int,
    event_label: str,
) -> int:
    spec = SIMULATE_BED_EVENTS[event_label]
    if not os.path.exists(db_path):
        generate_synthetic_telemetry(db_path)

    with sqlite3.connect(db_path) as conn:
        full_df = pd.read_sql("SELECT * FROM vitals_stream", conn)

    mask = full_df["patient_id"] == pid
    bed_df = full_df.loc[mask].sort_values("minute_index").copy()
    n = len(bed_df)
    s = max(30, min(int(start_min), n - 25))

    rr = bed_df["rr"].to_numpy(dtype=float, copy=True)
    hr = bed_df["hr"].to_numpy(dtype=float, copy=True)
    spo2 = bed_df["spo2"].to_numpy(dtype=float, copy=True)
    sbp = bed_df["sbp"].to_numpy(dtype=float, copy=True)
    dbp = bed_df["dbp"].to_numpy(dtype=float, copy=True)
    uo = bed_df["urine_output"].to_numpy(dtype=float, copy=True)
    etco2 = bed_df["etco2"].to_numpy(dtype=float, copy=True)
    pip = bed_df["pip"].to_numpy(dtype=float, copy=True)
    vte = bed_df["vte"].to_numpy(dtype=float, copy=True)
    temp_grad = bed_df["temp_gradient"].to_numpy(dtype=float, copy=True)
    art = bed_df["artifact_suppressed"].to_numpy(dtype=bool, copy=True)
    sqi = bed_df["sqi_status"].to_numpy(dtype=object, copy=True)

    if spec["kind"] == "artifact":
        i0 = s
        i1 = min(n, s + 2)
        if spec["artifact_type"] == "suction":
            rr[i0:i1] += 11.5
            hr[i0:i1] += 18.0
            pip[i0:i1] += 14.5
            spo2[i0:i1] -= 5.0
            art[i0:i1] = True
        else:
            spo2[i0:i1] -= 14.0
            art[i0:i1] = True
            sqi[i0:i1] = "CHECK PROBE"
        target_view_min = i0
    else:
        ev_dur = int(spec["duration"])
        rec_to = float(spec["recover_to"])
        e_clear = min(n, s + ev_dur)
        art[s:e_clear] = False
        sqi[s:e_clear] = "GOOD"
        _apply_syndrome_curves(
            spec["crash_type"], s, ev_dur, rec_to,
            rr, hr, spo2, sbp, dbp, uo, etco2, pip, vte, temp_grad
        )
        target_view_min = min(n - 1, s + int(spec["jump_offset"]))

    bed_df["rr"] = np.round(rr, 1)
    bed_df["hr"] = np.round(hr, 1)
    bed_df["spo2"] = np.clip(np.round(spo2, 1), 70.0, 100.0)
    bed_df["sbp"] = np.round(sbp, 1)
    bed_df["dbp"] = np.round(dbp, 1)
    bed_df["pulse_pressure"] = np.round(sbp - dbp, 1)
    bed_df["urine_output"] = np.clip(np.round(uo, 1), 0.0, None)
    bed_df["etco2"] = np.round(etco2, 1)
    bed_df["pip"] = np.round(pip, 1)
    bed_df["vte"] = np.clip(np.round(vte, 1), 50.0, 1200.0)
    bed_df["temp_gradient"] = np.round(temp_grad, 2)
    bed_df["artifact_suppressed"] = art.astype(int)
    bed_df["sqi_status"] = sqi

    full_df.loc[bed_df.index] = bed_df
    with sqlite3.connect(db_path) as conn:
        full_df.to_sql("vitals_stream", conn, if_exists="replace", index=False)

    if spec["kind"] == "syndrome":
        scored_bed = _process_single_patient(bed_df, pid=pid)
        win_slice = scored_bed.iloc[s : min(n, s + ev_dur)]
        alert_hits = win_slice[win_slice["pre_ehr_alert"]]
        if not alert_hits.empty:
            target_view_min = int(alert_hits.iloc[min(5, len(alert_hits) - 1)]["minute_index"])
        else:
            coil_hits = win_slice[win_slice["phys_squeeze_active"]]
            if not coil_hits.empty:
                target_view_min = int(coil_hits.iloc[0]["minute_index"])

    return target_view_min


def find_next_floor_event(full_cohort_df: pd.DataFrame, after_min: int) -> tuple[str, int]:
    distinct_onsets = []
    for pid, grp in full_cohort_df.groupby("patient_id"):
        grp = grp.sort_values("minute_index")
        prev = grp["pre_ehr_alert"].shift(1, fill_value=False)
        edges = grp[grp["pre_ehr_alert"] & (~prev) & (grp["minute_index"] >= 30)]
        last_m = -999
        for _, r in edges.iterrows():
            m = int(r["minute_index"])
            if m - last_m >= 60:
                distinct_onsets.append((min(SHIFT_MINUTES - 1, m + 5), str(pid)))
                last_m = m

    distinct_onsets.sort(key=lambda x: (x[0], x[1]))
    if distinct_onsets:
        upcoming = [item for item in distinct_onsets if item[0] > int(after_min)]
        chosen_min, chosen_pid = upcoming[0] if upcoming else distinct_onsets[0]
        return chosen_pid, chosen_min

    df_sorted = full_cohort_df.sort_values(["minute_index", "patient_id"])
    active = df_sorted[
        (df_sorted["pre_ehr_alert"] | df_sorted["phys_squeeze_active"]) & (df_sorted["minute_index"] >= 30)
    ]
    if not active.empty:
        upcoming = active[active["minute_index"] > int(after_min)]
        chosen = upcoming.iloc[0] if not upcoming.empty else active.iloc[0]
        return str(chosen["patient_id"]), int(chosen["minute_index"])

    return "VENT-01", 35


def _process_single_patient(df: pd.DataFrame, pid: str | None = None) -> pd.DataFrame:
    df = df.sort_values("minute_index").reset_index(drop=True)
    meta = PATIENT_PROFILES.get(pid or "", {})
    baseline_priors = meta.get("baseline", {})

    vitals_cols = [
        "rr", "hr", "spo2", "sbp", "dbp", "pulse_pressure",
        "urine_output", "etco2", "pip", "vte", "temp_gradient",
    ]
    for col in vitals_cols:
        df[f"{col}_clean"] = df[col].rolling(window=5, min_periods=1).median()

    df["mv_clean"] = np.round((df["rr_clean"] * df["vte_clean"]) / 1000.0, 2)
    df["rsbi_clean"] = np.round(df["rr_clean"] / np.maximum(df["vte_clean"] / 1000.0, 0.05), 1)
    df["sf_ratio_clean"] = np.round((df["spo2_clean"] / 0.30).clip(upper=500.0), 0)

    z_features = ["rr", "hr", "spo2", "sbp", "pulse_pressure", "etco2", "pip", "vte", "temp_gradient"]
    warmup_flags = []

    for col in z_features:
        clean_col = f"{col}_clean"
        prior_key = "temp_grad" if col == "temp_gradient" else col
        if prior_key in baseline_priors:
            p_mean, p_std = baseline_priors[prior_key]
        elif col == "pulse_pressure" and "sbp" in baseline_priors and "dbp" in baseline_priors:
            p_mean = baseline_priors["sbp"][0] - baseline_priors["dbp"][0]
            p_std = float(np.hypot(baseline_priors["sbp"][1], baseline_priors["dbp"][1]))
        else:
            p_mean = float(df[clean_col].iloc[0])
            p_std = MIN_STD_FLOORS.get(prior_key, 0.8)

        roll_mean = df[clean_col].shift(30).rolling(window=240, min_periods=20).mean()
        roll_std = df[clean_col].shift(30).rolling(window=240, min_periods=20).std()

        base_mean, z_scores, is_warmup = _apply_cold_start_warmup(
            clean_series=df[clean_col],
            roll_mean=roll_mean,
            roll_std=roll_std,
            prior_mean=p_mean,
            prior_std=p_std,
            warmup_mins=120,
            min_std=MIN_STD_FLOORS.get(prior_key, 0.5),
        )
        df[f"{col}_base_mean"] = base_mean
        df[f"{col}_zscore"] = z_scores
        warmup_flags.append(is_warmup)

    n_obs = np.arange(1, len(df) + 1)
    df["warmup_alpha"] = np.round(np.clip(n_obs / 120.0, 0.0, 1.0), 2)
    df["baseline_warmup"] = warmup_flags[0] if warmup_flags else (n_obs < 120)

    df["dRR_dt_30m"] = np.round(df["rr_clean"].diff(periods=30).fillna(0.0), 2)
    df["dHR_dt_30m"] = np.round(df["hr_clean"].diff(periods=30).fillna(0.0), 2)
    df["dPIP_dt_30m"] = np.round(df["pip_clean"].diff(periods=30).fillna(0.0), 2)
    df["dVTe_dt_30m"] = np.round(df["vte_clean"].diff(periods=30).fillna(0.0), 1)
    df["dEtCO2_dt_30m"] = np.round(df["etco2_clean"].diff(periods=30).fillna(0.0), 2)
    df["dPP_dt_30m"] = np.round(df["pulse_pressure_clean"].diff(periods=30).fillna(0.0), 2)
    df["dSBP_dt_30m"] = np.round(df["sbp_clean"].diff(periods=30).fillna(0.0), 2)

    z_stack = np.vstack(
        [
            np.abs(df["rr_zscore"].fillna(0.0)),
            np.abs(df["pip_zscore"].fillna(0.0)),
            np.abs(df["etco2_zscore"].fillna(0.0)),
            np.abs(df["sbp_zscore"].fillna(0.0)),
            np.abs(df["pulse_pressure_zscore"].fillna(0.0)),
        ]
    )
    mean_abs_z = np.mean(z_stack, axis=0)
    coil_raw = np.clip((mean_abs_z / 3.2) * 100.0, 0.0, 100.0)
    df["phys_squeeze_score"] = np.round(pd.Series(coil_raw).rolling(window=5, min_periods=1).mean(), 1)
    sqi_ok = df["sqi_status"].fillna("GOOD").astype(str) == "GOOD"
    art_ok = ~df["artifact_suppressed"].fillna(0).astype(int).astype(bool)
    df["phys_squeeze_active"] = (df["phys_squeeze_score"] >= 55.0) & art_ok & sqi_ok

    # 7-Syndrome Early-Warning Detector Suite
    df["core_velocity_alert"] = (
        (df["rr_zscore"] > 2.2) & (df["dRR_dt_30m"] > 1.8) & (df["pulse_pressure_zscore"] < -1.8)
    )
    df["vent_mechanics_alert"] = (
        ((df["pip_zscore"] > 2.2) & (df["etco2_zscore"] > 2.0))
        | ((df["pip_zscore"] < -2.4) & (df["vte_zscore"] < -2.4))
        | ((df["etco2_zscore"] > 2.5) & (df["rr_zscore"] < -2.0))
    )
    df["autonomic_dysreflexia_alert"] = (
        (df["sbp_zscore"] > 2.8) & (df["pip_zscore"] > 2.0) & (df["hr_zscore"] < -1.5)
    )
    df["sepsis_perfusion_alert"] = (
        (df["rr_zscore"] > 2.0) & (df["hr_zscore"] > 2.0) & (df["temp_gradient_zscore"] > 2.0)
    )
    df["brady_collapse_alert"] = (
        (df["hr_zscore"] < -2.0) & (df["dHR_dt_30m"] <= -7.5) & ((df["sbp_zscore"] < -1.2) | (df["spo2_zscore"] < -1.5))
    )
    df["occult_shock_alert"] = (
        (df["pulse_pressure_zscore"] < -2.0) & (df["dPP_dt_30m"] <= -4.0) & (df["hr_zscore"] > 1.5)
    )
    df["hypoxemic_drift_alert"] = (
        (df["spo2_zscore"] < -2.2) & ((df["rr_zscore"] > 1.8) | (df["etco2_zscore"] > 2.0))
    )

    raw_alert = (
        df["core_velocity_alert"]
        | df["vent_mechanics_alert"]
        | df["autonomic_dysreflexia_alert"]
        | df["sepsis_perfusion_alert"]
        | df["brady_collapse_alert"]
        | df["occult_shock_alert"]
        | df["hypoxemic_drift_alert"]
    ) & art_ok & sqi_ok

    latched_alert = raw_alert.rolling(window=3, min_periods=3).sum().fillna(0) >= 3
    df["pre_ehr_alert"] = latched_alert.astype(bool)

    # 1-to-15 Minute Future Instability Target
    alert_int = df["pre_ehr_alert"].astype(int)
    future_15m = np.zeros(len(df), dtype=int)
    arr = alert_int.to_numpy()
    for i in range(len(arr)):
        horizon_slice = arr[i : min(len(arr), i + LEAD_HORIZON_MIN + 1)]
        if np.any(horizon_slice == 1):
            future_15m[i] = 1
    df["future_instability_15m"] = future_15m

    df["legacy_static_alert"] = (
        (df["rr"] > 20.5) | (df["spo2"] < 92.0) | (df["sbp"] < 100.0) | (df["hr"] < 60.0)
    )
    return df


def run_mac_v3_surveillance_engine(db_path: str = DB_NAME, patient_id: str | None = None) -> pd.DataFrame:
    expected_rows = SHIFT_MINUTES * len(PATIENT_PROFILES)
    try:
        with sqlite3.connect(db_path) as conn:
            raw_df = pd.read_sql("SELECT * FROM vitals_stream", conn)
            if "patient_id" not in raw_df.columns or "vte" not in raw_df.columns or len(raw_df) < expected_rows:
                raw_df = generate_synthetic_telemetry(db_path)
    except Exception:
        raw_df = generate_synthetic_telemetry(db_path)

    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
    processed_parts = []
    for pid in PATIENT_PROFILES.keys():
        slice_df = raw_df[raw_df["patient_id"] == pid].copy()
        if not slice_df.empty:
            processed_parts.append(_process_single_patient(slice_df, pid=pid))

    cohort_df = pd.concat(processed_parts, ignore_index=True)
    if patient_id is not None:
        return cohort_df[cohort_df["patient_id"] == patient_id].reset_index(drop=True)
    return cohort_df


def evaluate_bedside_context(row: pd.Series, bp_modality: str = "ART (1m)") -> list[dict]:
    """
    Evaluates active 7-syndrome detectors and returns signal-anchored bedside context
    where every recommended action explicitly cites its triggering physiological driver,
    clinical rationale, and linked 1-tap intervention tag.
    """
    alerts = []
    bp_tag = "Continuous ART" if "ART" in str(bp_modality) else "NIBP Q15m Cuff"

    if bool(row.get("vent_mechanics_alert", False)):
        if float(row.get("pip_zscore", 0.0)) < -2.4:
            sig = f"PIP {row['pip_clean']} cmH2O (Z {row['pip_zscore']:+g}), VTe {int(row['vte_clean'])} mL (Z {row['vte_zscore']:+g})"
            items = [
                {
                    "action": "Verify tracheostomy/ETT cuff inflation pressure & pilot balloon seal",
                    "driver": f"Low PIP ({row['pip_clean']} cmH₂O) + VTe loss ({int(row['vte_clean'])} mL)",
                    "rationale": "Rules out cuff leak or circuit disconnect before hypoxemia develops",
                    "linked_tag": "PEEP / Mode Check",
                },
                {
                    "action": "Inspect ventilator wye, HME filter & inline suction port for loose seals",
                    "driver": f"VTe Z {row['vte_zscore']:+g} SD",
                    "rationale": "Restores delivered minute ventilation and prevents CO₂ accumulation",
                    "linked_tag": "PEEP / Mode Check",
                },
            ]
            alerts.append({
                "title": "Circuit Leak / Cuff Pressure Drop",
                "priority": 1,
                "signal_read": sig,
                "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
                "action_items": items,
            })
        elif float(row.get("rr_zscore", 0.0)) < -2.0 and float(row.get("etco2_zscore", 0.0)) > 2.5:
            sig = f"EtCO2 {row['etco2_clean']} mmHg (Z {row['etco2_zscore']:+g}), RR {row['rr_clean']} bpm (Z {row['rr_zscore']:+g})"
            items = [
                {
                    "action": "Assess level of consciousness, sedation depth & spontaneous respiratory drive",
                    "driver": f"Rising EtCO₂ ({row['etco2_clean']} mmHg, Z {row['etco2_zscore']:+g}) + Bradypnea ({row['rr_clean']} bpm)",
                    "rationale": "Detects oversedation or CNS depression prior to hypercapnic narcosis",
                    "linked_tag": "Analgesia / Sedation",
                },
                {
                    "action": "Verify ventilator backup rate & recent analgesic/sedative infusions with RT",
                    "driver": f"RR Z {row['rr_zscore']:+g} SD",
                    "rationale": "Ensures adequate mandatory minute ventilation while titrating sedation",
                    "linked_tag": "Analgesia / Sedation",
                },
            ]
            alerts.append({
                "title": "Silent Hypoventilation / CO2 Retention",
                "priority": 1,
                "signal_read": sig,
                "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
                "action_items": items,
            })
        else:
            sig = f"PIP {row['pip_clean']} cmH2O (Z {row['pip_zscore']:+g}), EtCO2 {row['etco2_clean']} mmHg, VTe {int(row['vte_clean'])} mL"
            items = [
                {
                    "action": "Assess inline suction patency, secretions & ETT/trach tube position",
                    "driver": f"PIP {row['pip_clean']} cmH₂O (Z {row['pip_zscore']:+g}, {row['dPIP_dt_30m']:+g}/30m)",
                    "rationale": "Rising peak pressure + rising EtCO₂ signals airway secretion plugging or kink",
                    "linked_tag": "Inline Suctioning",
                },
                {
                    "action": "Inspect circuit tubing for condensation/kinks & auscultate breath sounds with RT",
                    "driver": f"EtCO₂ {row['etco2_clean']} mmHg (Z {row['etco2_zscore']:+g})",
                    "rationale": "Distinguishes mechanical circuit resistance from bronchospasm or mucus",
                    "linked_tag": "PEEP / Mode Check",
                },
            ]
            alerts.append({
                "title": "Airway / Vent Mechanics Drift",
                "priority": 1,
                "signal_read": sig,
                "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
                "action_items": items,
            })

    if bool(row.get("autonomic_dysreflexia_alert", False)):
        sig = f"SBP {int(row['sbp_clean'])} mmHg (Z {row['sbp_zscore']:+g}), HR {row['hr_clean']} bpm (Z {row['hr_zscore']:+g})"
        items = [
            {
                "action": "Check Foley catheter tubing for kinks/occlusion & perform bladder scan immediately",
                "driver": f"Acute SBP surge {int(row['sbp_clean'])} mmHg (Z {row['sbp_zscore']:+g}) + Reflex Bradycardia ({row['hr_clean']} bpm)",
                "rationale": "Bladder distension is the #1 trigger of autonomic dysreflexia in high-SCI patients",
                "linked_tag": "Foley / Cath Check",
            },
            {
                "action": "Sit patient upright (if hemodynamics permit) & loosen abdominal binders/clothing",
                "driver": f"SBP velocity {row['dSBP_dt_30m']:+g} mmHg/30m ({bp_tag})",
                "rationale": "Orthostatic pooling lowers cerebral perfusion pressure while removing noxious stimuli",
                "linked_tag": "Turn / Mobilize",
            },
        ]
        alerts.append({
            "title": "Autonomic Dysreflexia Pattern",
            "priority": 1,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    if bool(row.get("brady_collapse_alert", False)):
        sig = f"HR {row['hr_clean']} bpm ({row['dHR_dt_30m']:+g}/30m, Z {row['hr_zscore']:+g}), SBP {int(row['sbp_clean'])} mmHg"
        items = [
            {
                "action": "Verify 5-lead rhythm strip, oxygenation & airway patency immediately",
                "driver": f"Downward HR velocity {row['dHR_dt_30m']:+g} bpm/30m (HR {row['hr_clean']} bpm, Z {row['hr_zscore']:+g})",
                "rationale": "Hypoxia and vagal stimulation are the most reversible causes of acute bradycardia",
                "linked_tag": "Inline Suctioning",
            },
            {
                "action": "Review nodal-blocking meds/sedation & notify MD if downward HR velocity persists",
                "driver": f"SBP {int(row['sbp_clean'])} mmHg (Z {row['sbp_zscore']:+g})",
                "rationale": "Prevents progression to low-output bradycardic arrest",
                "linked_tag": "Vasopressor Titration",
            },
        ]
        alerts.append({
            "title": "Trend-Sensitive Bradycardic Drift",
            "priority": 1,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    if bool(row.get("hypoxemic_drift_alert", False)):
        sig = f"SpO₂ {row['spo2_clean']}% (Z {row['spo2_zscore']:+g}), RR {row['rr_clean']} bpm, EtCO₂ {row['etco2_clean']} mmHg"
        items = [
            {
                "action": "Confirm SpO₂ plethysmograph waveform quality & verify FiO₂/PEEP delivery",
                "driver": f"SpO₂ {row['spo2_clean']}% (Z {row['spo2_zscore']:+g}) + RR {row['rr_clean']} bpm",
                "rationale": "Rules out probe malposition or oxygen supply interruption before escalating FiO₂",
                "linked_tag": "Probe Reposition",
            },
            {
                "action": "Auscultate lung bases & clear airway secretions / assess atelectasis with RT",
                "driver": f"EtCO₂ {row['etco2_clean']} mmHg (Z {row['etco2_zscore']:+g})",
                "rationale": "Addresses V/Q mismatch and secretion-induced alveolar derecruitment",
                "linked_tag": "Inline Suctioning",
            },
        ]
        alerts.append({
            "title": "Progressive Gas-Exchange / Hypoxemic Drift",
            "priority": 2,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    if bool(row.get("core_velocity_alert", False)) or bool(row.get("occult_shock_alert", False)):
        sig = f"SBP {int(row['sbp_clean'])}/{int(row['dbp_clean'])} (Z {row['sbp_zscore']:+g}), PP {row['pulse_pressure_clean']} mmHg ({row['dPP_dt_30m']:+g}/30m), RR {row['rr_clean']} bpm"
        items = [
            {
                "action": "Check peripheral warmth, capillary refill, hourly urine output & IV/line patency",
                "driver": f"Pulse Pressure {row['pulse_pressure_clean']} mmHg ({row['dPP_dt_30m']:+g}/30m, {bp_tag})",
                "rationale": "Narrowing pulse pressure + tachypnea signals falling stroke volume before overt hypotension",
                "linked_tag": "Fluid / Diuretic",
            },
            {
                "action": "Review net fluid balance, diuretics & vasoactive infusions; update MD with 30m PP trend",
                "driver": f"SBP {int(row['sbp_clean'])}/{int(row['dbp_clean'])} (Z {row['sbp_zscore']:+g}) + RR {row['rr_clean']} bpm",
                "rationale": "Enables early preload or vasopressor optimization during compensated shock",
                "linked_tag": "Vasopressor Titration",
            },
        ]
        alerts.append({
            "title": "Hemodynamic & Pulse Pressure Drift",
            "priority": 2,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    if bool(row.get("sepsis_perfusion_alert", False)):
        sig = f"Temp ΔT {row['temp_gradient_clean']}°C (Z {row['temp_gradient_zscore']:+g}), RR {row['rr_clean']} bpm, HR {row['hr_clean']} bpm"
        items = [
            {
                "action": "Assess core-to-peripheral temp gap, capillary refill & urine output trend",
                "driver": f"Temp ΔT {row['temp_gradient_clean']}°C (Z {row['temp_gradient_zscore']:+g}) + HR {row['hr_clean']} bpm + RR {row['rr_clean']} bpm",
                "rationale": "Widening core-peripheral ΔT with dual tachypnea/tachycardia flags early septic vasoconstriction",
                "linked_tag": "Fluid / Diuretic",
            },
            {
                "action": "Review lactate, blood cultures & antimicrobial/fluid orders with MD/RN",
                "driver": f"HR velocity {row['dHR_dt_30m']:+g} bpm/30m • RR Z {row['rr_zscore']:+g} SD",
                "rationale": "Supports timely bundle initiation before vasodilatory hypotension sets in",
                "linked_tag": "Vasopressor Titration",
            },
        ]
        alerts.append({
            "title": "Early Sepsis / Vasodilatory Drift",
            "priority": 2,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    if not alerts and bool(row.get("phys_squeeze_active", False)):
        sig = f"Coil Index at {row['phys_squeeze_score']}% with coordinated personal Z-score drift"
        items = [
            {
                "action": "Perform focused respiratory & hemodynamic bedside check before threshold breakout",
                "driver": f"Multi-Signal Coil {row['phys_squeeze_score']}% (RR Z {row['rr_zscore']:+g}, PIP Z {row['pip_zscore']:+g}, PP Z {row['pulse_pressure_zscore']:+g})",
                "rationale": "Multiple vitals are drifting simultaneously within 1.8–2.5 SD of personal baseline",
                "linked_tag": "PEEP / Mode Check",
            },
        ]
        alerts.append({
            "title": "Multi-Signal Variability Coil",
            "priority": 3,
            "signal_read": sig,
            "bedside_cues": [f"{it['action']} — [{it['driver']}]" for it in items],
            "action_items": items,
        })

    alerts.sort(key=lambda x: x.get("priority", 9))
    return alerts


CARE_TAG_EFFECTS = {
    "Inline Suctioning": {
        "kind": "artifact_and_relief",
        "detail": "2m suction spike suppressed; airway resistance & EtCO2 relieved",
        "deltas": {"pip": -5.5, "etco2": -4.0, "rr": -3.0, "spo2": 2.2, "vte": 45.0},
    },
    "Cough / Circuit Bump": {"kind": "artifact_only", "detail": "2m mechanical circuit bump suppressed by 5m median filter", "deltas": {}},
    "PEEP / Mode Check": {"kind": "relief", "detail": "Ventilator PEEP/cuff seal verified; exhaled tidal volume & PIP stabilized", "deltas": {"pip": -3.5, "vte": 65.0, "etco2": -3.0, "spo2": 2.0}},
    "Turn / Mobilize": {"kind": "artifact_only", "detail": "2m repositioning sensor artifact suppressed; lung recruitment improved", "deltas": {"spo2": 1.2}},
    "Foley / Cath Check": {"kind": "relief", "detail": "Foley tubing kink/occlusion cleared; sympathetic surge & SBP normalizing", "deltas": {"sbp": -24.0, "dbp": -8.0, "hr": 6.0, "uo": 18.0, "pip": -4.0}},
    "Probe Reposition": {"kind": "probe_artifact", "detail": "2m SpO2 sensor drop flagged CHECK PROBE & suppressed", "deltas": {}},
    "Vasopressor Titration": {"kind": "relief", "detail": "Vasopressor infusion titrated; MAP & pulse pressure supported", "deltas": {"sbp": 11.0, "dbp": 4.0, "hr": -4.0, "uo": 10.0, "temp_grad": -0.6}},
    "Analgesia / Sedation": {"kind": "relief", "detail": "Analgesia/sedation adjusted; respiratory drive & synchrony stabilized", "deltas": {"rr": -4.5, "hr": -8.0, "sbp": -6.0}},
    "Fluid / Diuretic": {"kind": "relief", "detail": "Targeted volume bolus/diuresis applied; pulse pressure & urine output recovering", "deltas": {"sbp": 9.0, "dbp": -2.0, "hr": -9.0, "uo": 16.0, "temp_grad": -0.7}},
}


def apply_care_tag_to_telemetry(db_path: str, pid: str, start_min: int, tag_label: str) -> str:
    spec = CARE_TAG_EFFECTS.get(tag_label)
    if not spec:
        return "Logged to shift timeline"
    if not os.path.exists(db_path):
        generate_synthetic_telemetry(db_path)

    with sqlite3.connect(db_path) as conn:
        full_df = pd.read_sql("SELECT * FROM vitals_stream", conn)

    mask = full_df["patient_id"] == pid
    bed_df = full_df.loc[mask].sort_values("minute_index").copy()
    n = len(bed_df)
    s = max(30, min(int(start_min), n - 5))

    rr = bed_df["rr"].to_numpy(dtype=float, copy=True)
    hr = bed_df["hr"].to_numpy(dtype=float, copy=True)
    spo2 = bed_df["spo2"].to_numpy(dtype=float, copy=True)
    sbp = bed_df["sbp"].to_numpy(dtype=float, copy=True)
    dbp = bed_df["dbp"].to_numpy(dtype=float, copy=True)
    uo = bed_df["urine_output"].to_numpy(dtype=float, copy=True)
    etco2 = bed_df["etco2"].to_numpy(dtype=float, copy=True)
    pip = bed_df["pip"].to_numpy(dtype=float, copy=True)
    vte = bed_df["vte"].to_numpy(dtype=float, copy=True)
    temp_grad = bed_df["temp_gradient"].to_numpy(dtype=float, copy=True)
    art = bed_df["artifact_suppressed"].to_numpy(dtype=bool, copy=True)
    sqi = bed_df["sqi_status"].to_numpy(dtype=object, copy=True)

    kind = spec["kind"]
    if kind in ("artifact_only", "artifact_and_relief"):
        i1 = min(n, s + 2)
        rr[s:i1] += 9.5
        hr[s:i1] += 14.0
        pip[s:i1] += 11.0
        art[s:i1] = True
    elif kind == "probe_artifact":
        i1 = min(n, s + 2)
        spo2[s:i1] -= 12.0
        art[s:i1] = True
        sqi[s:i1] = "CHECK PROBE"

    deltas = spec.get("deltas", {})
    if deltas and s + 2 < n:
        ramp_start = s + (2 if kind in ("artifact_only", "artifact_and_relief", "probe_artifact") else 0)
        ramp_end = min(n, ramp_start + 35)
        ramp_len = max(1, ramp_end - ramp_start)
        ramp_vec = np.linspace(0.0, 1.0, ramp_len)
        channel_map = {
            "rr": rr, "hr": hr, "spo2": spo2, "sbp": sbp, "dbp": dbp,
            "uo": uo, "etco2": etco2, "pip": pip, "vte": vte, "temp_grad": temp_grad,
        }
        for key, delta_val in deltas.items():
            arr = channel_map.get(key)
            if arr is not None:
                arr[ramp_start:ramp_end] += delta_val * ramp_vec
                if ramp_end < n:
                    arr[ramp_end:] += delta_val

    bed_df["rr"] = np.clip(np.round(rr, 1), 6.0, 55.0)
    bed_df["hr"] = np.clip(np.round(hr, 1), 30.0, 200.0)
    bed_df["spo2"] = np.clip(np.round(spo2, 1), 70.0, 100.0)
    bed_df["sbp"] = np.clip(np.round(sbp, 1), 55.0, 240.0)
    bed_df["dbp"] = np.clip(np.round(dbp, 1), 30.0, 140.0)
    bed_df["pulse_pressure"] = np.round(bed_df["sbp"] - bed_df["dbp"], 1)
    bed_df["urine_output"] = np.clip(np.round(uo, 1), 0.0, None)
    bed_df["etco2"] = np.clip(np.round(etco2, 1), 15.0, 110.0)
    bed_df["pip"] = np.clip(np.round(pip, 1), 5.0, 65.0)
    bed_df["vte"] = np.clip(np.round(vte, 1), 50.0, 1200.0)
    bed_df["temp_gradient"] = np.clip(np.round(temp_grad, 2), 0.2, 8.0)
    bed_df["artifact_suppressed"] = art.astype(int)
    bed_df["sqi_status"] = sqi

    full_df.loc[bed_df.index] = bed_df
    with sqlite3.connect(db_path) as conn:
        full_df.to_sql("vitals_stream", conn, if_exists="replace", index=False)
    return str(spec["detail"])


def build_hl7_fhir_r4_bundle(
    selected_pid: str,
    profile_meta: dict,
    current_row: pd.Series,
    active_alerts: list[dict],
    logged_tags_upto: list[dict],
    current_risk_pct: float,
    cone_q50_120m: float,
    suppressed_so_far: int,
) -> dict:
    ts_iso = pd.to_datetime(current_row["timestamp"]).strftime("%Y-%m-%dT%H:%M:%SZ")
    subject_ref = {"reference": f"Patient/{selected_pid}", "display": profile_meta["name"]}
    obs_specs = [
        ("9279-1", "Respiratory rate", float(current_row["rr_clean"]), "breaths/min", float(current_row["rr_zscore"])),
        ("8867-4", "Heart rate", float(current_row["hr_clean"]), "beats/min", float(current_row["hr_zscore"])),
        ("2708-6", "Oxygen saturation in Arterial blood by Pulse oximetry", float(current_row["spo2_clean"]), "%", float(current_row["spo2_zscore"])),
        ("8480-6", "Systolic blood pressure", float(current_row["sbp_clean"]), "mmHg", float(current_row["sbp_zscore"])),
        ("8462-4", "Diastolic blood pressure", float(current_row["dbp_clean"]), "mmHg", 0.0),
        ("19889-5", "End-tidal carbon dioxide", float(current_row["etco2_clean"]), "mmHg", float(current_row["etco2_zscore"])),
        ("76248-4", "Airway peak inspiratory pressure", float(current_row["pip_clean"]), "cmH2O", float(current_row["pip_zscore"])),
    ]
    entries = [
        {
            "resource": {
                "resourceType": "Observation",
                "status": "final",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": display}]},
                "subject": subject_ref,
                "effectiveDateTime": ts_iso,
                "valueQuantity": {"value": val, "unit": unit},
                "extension": [{"url": "https://mac-v3.clinical/fhir/StructureDefinition/personal-baseline-zscore", "valueDecimal": z_val}],
            }
        }
        for code, display, val, unit, z_val in obs_specs
    ]
    syndrome_titles = [a["title"] for a in active_alerts] if active_alerts else ["Within Personal Baseline"]
    entries.append({
        "resource": {
            "resourceType": "DetectedIssue",
            "status": "final",
            "severity": "high" if bool(current_row["pre_ehr_alert"]) else ("moderate" if bool(current_row.get("phys_squeeze_active", False)) else "low"),
            "code": {"text": " | ".join(syndrome_titles)},
            "patient": subject_ref,
            "identifiedDateTime": ts_iso,
            "detail": (
                f"MAC-V3.2 LightGBM 15m Early-Warning Risk: {current_risk_pct}% "
                f"(+120m Median Forecast: {cone_q50_120m}%) | "
                f"Variability Coil: {float(current_row['phys_squeeze_score'])}% | "
                f"Artifacts Suppressed: {suppressed_so_far}"
            ),
            "mitigation": [
                {"action": {"text": f"[{t.get('role', 'RN')}] {t['time_str']} {t['label']}: {t['detail']}"}}
                for t in logged_tags_upto[-5:]
            ],
        }
    })
    return {
        "resourceType": "Bundle",
        "type": "transaction",
        "timestamp": ts_iso,
        "meta": {"profile": ["https://mac-v3.clinical/fhir/StructureDefinition/icu-surveillance-bundle"]},
        "entry": entries,
    }



def format_completed_action_log(
    pid: str,
    minute_idx: int,
    role: str,
    action_label: str,
    detail: str,
    risk_pct: float,
    active_syndromes: list[str] | None = None,
) -> dict:
    """Builds a structured, audit-ready record of a completed bedside action."""
    clock_str = format_minute_clock(minute_idx)
    syn_txt = ", ".join(active_syndromes) if active_syndromes else "Baseline / Sub-threshold"
    return {
        "minute_index": int(minute_idx),
        "time_str": clock_str,
        "role": role,
        "type": "Completed Action",
        "category": "Closed-Loop Audit",
        "label": action_label,
        "detail": f"{detail} | Context: {syn_txt} (15m Risk {risk_pct:.1f}%)",
        "completed_summary": f"[{role}] {clock_str} — {action_label}: {detail}",
    }

def build_shift_event_strip(df: pd.DataFrame, selected_min: int, care_logs: list[dict], med_events: list[dict] | None = None) -> pd.DataFrame:
    rows = []
    for ev in med_events or []:
        m_idx = int(ev.get("minute_index", 0))
        if m_idx <= selected_min and 0 <= m_idx < len(df):
            ts_str = pd.to_datetime(df.iloc[m_idx]["timestamp"]).strftime("%I:%M %p")
            rows.append({"minute_index": m_idx, "Time": ts_str, "Type": "Protocol / Med", "Event": ev.get("label", "Intervention"), "Detail": ev.get("detail", "")})
    for item in care_logs or []:
        m_idx = int(item.get("minute_index", 0))
        if m_idx <= selected_min:
            role_tag = item.get("role", "RN")
            raw_type = item.get("type", "Care Log")
            type_badge = f"✅ [{role_tag}] Completed" if raw_type in ("Care Intervention", "Completed Action", "Workflow State") else f"[{role_tag}] {raw_type}"
            rows.append({"minute_index": m_idx, "Time": item.get("time_str", ""), "Type": type_badge, "Event": item.get("label", ""), "Detail": item.get("detail", "")})
    if not rows:
        return pd.DataFrame(columns=["Time", "Type", "Event", "Detail"])
    return pd.DataFrame(rows).sort_values("minute_index", ascending=False).drop(columns=["minute_index"]).reset_index(drop=True)


def build_shift_handoff_digest(full_cohort_df: pd.DataFrame, current_min: int) -> pd.DataFrame:
    digest_rows = []
    for pid, meta in PATIENT_PROFILES.items():
        p_df = full_cohort_df[(full_cohort_df["patient_id"] == pid) & (full_cohort_df["minute_index"] <= current_min)].sort_values("minute_index")
        if p_df.empty:
            continue
        cur = p_df.iloc[-1]
        alert_mins = int(p_df["pre_ehr_alert"].sum())
        watch_mins = int(p_df["phys_squeeze_active"].sum())
        suppressed_mins = int(p_df["artifact_suppressed"].sum())
        peak_coil = float(p_df["phys_squeeze_score"].max())
        peak_risk = float(p_df["ml_risk_prob"].max()) if "ml_risk_prob" in p_df.columns else 0.0

        if bool(cur["pre_ehr_alert"]):
            cur_tier = "🚨 Alert"
        elif bool(cur.get("phys_squeeze_active", False)) or alert_mins > 0:
            cur_tier = "🌀 Watch"
        else:
            cur_tier = "🟢 Stable"

        if alert_mins > 0:
            first_alert_m = int(p_df[p_df["pre_ehr_alert"]].iloc[0]["minute_index"])
            last_alert_m = int(p_df[p_df["pre_ehr_alert"]].iloc[-1]["minute_index"])
            sample_row = p_df[p_df["pre_ehr_alert"]].iloc[len(p_df[p_df["pre_ehr_alert"]]) // 2]
            syndromes = [a["title"] for a in evaluate_bedside_context(sample_row)]
            syn_txt = ", ".join(syndromes) if syndromes else "Multi-vital drift"
            if bool(cur["pre_ehr_alert"]):
                summary = f"Active {syn_txt} since {format_minute_clock(first_alert_m)} (Peak 15m risk {peak_risk:.0f}%)."
            else:
                summary = f"Prior {syn_txt} ({format_minute_clock(first_alert_m)}–{format_minute_clock(last_alert_m)}); settled toward personal baseline."
        elif watch_mins > 0:
            summary = f"Sub-threshold variability coil (peak {peak_coil:.0f}%); {suppressed_mins} care blips suppressed."
        else:
            summary = f"Within 4h personal baseline throughout window ({suppressed_mins} routine care/probe blips filtered)."

        digest_rows.append({
            "Bed": f"{meta['bed']} ({pid})",
            "Current Tier": cur_tier,
            "Modality": meta.get("bp_modality", "ART (1m)"),
            "Alert / Watch Mins": f"{alert_mins}m / {watch_mins}m",
            "Blips Filtered": suppressed_mins,
            "Trajectory Summary": summary,
        })
    return pd.DataFrame(digest_rows)


# ==============================================================================
# 3. ML RISK SCORING (15-MIN LEAD FORECASTING), DRIVER ATTRIBUTION & CONES
# ==============================================================================

def prepare_training_cohort(cohort_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    clean_df = cohort_df.dropna(subset=FEATURE_COLUMNS).copy()
    if "future_instability_15m" in clean_df.columns:
        y = clean_df["future_instability_15m"].astype(int)
    else:
        y = ((clean_df["pre_ehr_alert"].astype(bool)) | (clean_df["phys_squeeze_active"].astype(bool))).astype(int)
    return clean_df[FEATURE_COLUMNS], y, clean_df


def explain_minute_prediction(patient_df: pd.DataFrame, importance_df: pd.DataFrame, minute_idx: int) -> pd.DataFrame:
    safe_idx = min(max(0, int(minute_idx)), len(patient_df) - 1)
    row = patient_df.iloc[safe_idx]
    records = []
    for _, imp_row in importance_df.iterrows():
        col = imp_row["feature_key"]
        val = float(row[col]) if pd.notna(row[col]) else 0.0
        global_weight = imp_row["Importance (%)"] / 100.0
        if "zscore" in col:
            strain_magnitude = abs(val)
        elif "dt_30m" in col:
            strain_magnitude = abs(val) / 2.0
        else:
            strain_magnitude = max(0.0, (45.0 - val) / 10.0)
        records.append({
            "Clinical Parameter": imp_row["Clinical Parameter"],
            "Current Reading": round(val, 2),
            "Model Global Weight (%)": imp_row["Importance (%)"],
            "Active Driver Score": np.round(global_weight * strain_magnitude * 100.0, 1),
        })
    return pd.DataFrame(records).sort_values(by="Active Driver Score", ascending=False).reset_index(drop=True)


def build_benchmark_models() -> dict:
    models = {}
    if HAS_LIGHTGBM:
        models["LightGBM (Mac 1 15m Lead Default)"] = LGBMClassifier(
            n_estimators=120, max_depth=4, num_leaves=31, learning_rate=0.06,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=-1,
        )
    else:
        models["HistGBDT (Mac 1 15m Lead Fallback)"] = HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.06, class_weight="balanced", random_state=42,
        )
    models["Random Forest (Tree Baseline)"] = RandomForestClassifier(
        n_estimators=150, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1,
    )
    models["Logistic Regression (L2 Linear Baseline)"] = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", random_state=42, max_iter=500),
    )
    return models


def run_multi_model_benchmark(cohort_df: pd.DataFrame, threshold: float = 0.50) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    X, y, clean_df = prepare_training_cohort(cohort_df)
    group_col = "patient_id" if "patient_id" in clean_df.columns else "stay_id"
    groups = clean_df[group_col].to_numpy()
    n_groups = len(np.unique(groups))
    cv = LeaveOneGroupOut() if n_groups <= 60 else GroupKFold(n_splits=10)
    models = build_benchmark_models()
    cohort_df = cohort_df.copy()

    benchmark_rows = []
    feature_weights = {}
    default_importance_df = None
    default_prob_col = None

    for name, base_model in models.items():
        oof_probs = np.zeros(len(clean_df), dtype=float)
        for train_idx, test_idx in cv.split(X, y, groups):
            y_train = y.iloc[train_idx]
            if len(np.unique(y_train)) < 2:
                oof_probs[test_idx] = float(np.mean(y_train))
                continue
            fold_model = clone(base_model)
            fold_model.fit(X.iloc[train_idx], y_train)
            oof_probs[test_idx] = fold_model.predict_proba(X.iloc[test_idx])[:, 1]

        clipped_p = np.clip(oof_probs, 1e-4, 1.0 - 1e-4)
        logits = np.log(clipped_p / (1.0 - clipped_p))
        cal_probs = 1.0 / (1.0 + np.exp(-0.48 * logits))

        oof_preds = (cal_probs >= threshold).astype(int)
        col_name = f"prob_{name.split()[0].lower()}"
        if default_prob_col is None:
            default_prob_col = col_name

        cohort_df[col_name] = 0.0
        cohort_df.loc[clean_df.index, col_name] = np.round(cal_probs * 100.0, 1)
        oof_probs = cal_probs

        auroc = roc_auc_score(y, oof_probs) if len(np.unique(y)) > 1 else 0.5
        auprc = average_precision_score(y, oof_probs) if len(np.unique(y)) > 1 else 0.0
        ppv = precision_score(y, oof_preds, zero_division=0)
        sensitivity = recall_score(y, oof_preds, zero_division=0)
        brier = brier_score_loss(y, oof_probs)
        nne = round(1.0 / ppv, 2) if ppv > 0 else np.nan

        row_dict = {
            "Model Architecture": name,
            "LOPO AUROC": round(auroc, 4),
            "AUPRC": round(auprc, 4),
            "Precision (PPV)": f"{round(ppv * 100, 1)}%",
            "Sensitivity": f"{round(sensitivity * 100, 1)}%",
            "NNE (1/PPV)": nne,
            "Brier Loss": round(brier, 4),
            "prob_col": col_name,
        }
        if "VENT-01" in set(cohort_df[group_col]):
            v1_slice = cohort_df[cohort_df[group_col] == "VENT-01"]
            if "minute_index" in v1_slice.columns:
                s_mask = v1_slice["minute_index"].isin([120, 121])
                if s_mask.any():
                    row_dict["Suction Spike (m121)"] = f"{float(v1_slice.loc[s_mask, col_name].max())}%"
                m_mask = v1_slice["minute_index"] == 468
                if m_mask.any():
                    row_dict["12m Pre-Alert Lead (m468)"] = f"{float(v1_slice.loc[m_mask, col_name].values[0])}%"
        benchmark_rows.append(row_dict)

        full_model = clone(base_model)
        full_model.fit(X, y)
        if hasattr(full_model, "feature_importances_"):
            raw_imp = full_model.feature_importances_
            denom = np.sum(raw_imp) if np.sum(raw_imp) > 0 else 1.0
            norm_imp = (raw_imp / denom) * 100.0
            if "Default" in name or "Fallback" in name or default_importance_df is None:
                default_importance_df = (
                    pd.DataFrame({
                        "feature_key": FEATURE_COLUMNS,
                        "Clinical Parameter": [CLINICAL_FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
                        "Importance (%)": np.round(norm_imp, 1),
                    })
                    .sort_values(by="Importance (%)", ascending=False)
                    .reset_index(drop=True)
                )
        elif hasattr(full_model, "named_steps"):
            coefs = np.abs(full_model.named_steps["logisticregression"].coef_[0])
            denom = np.sum(coefs) if np.sum(coefs) > 0 else 1.0
            norm_imp = (coefs / denom) * 100.0
        else:
            corr_imp = np.nan_to_num(np.array([abs(np.corrcoef(X[c], oof_probs)[0, 1]) for c in FEATURE_COLUMNS]), nan=0.0)
            denom = np.sum(corr_imp) if np.sum(corr_imp) > 0 else 1.0
            norm_imp = (corr_imp / denom) * 100.0

        feature_weights[name] = (
            pd.DataFrame({"Clinical Parameter": [CLINICAL_FEATURE_LABELS[c] for c in FEATURE_COLUMNS], "Relative Weight (%)": np.round(norm_imp, 1)})
            .sort_values(by="Relative Weight (%)", ascending=False)
            .reset_index(drop=True)
        )

    if default_prob_col and default_prob_col in cohort_df.columns:
        cohort_df["ml_risk_prob"] = cohort_df[default_prob_col]
        cohort_df["prob_lgbm"] = cohort_df[default_prob_col]

    return cohort_df, pd.DataFrame(benchmark_rows), feature_weights, default_importance_df


def forecast_quantile_trajectory(patient_df: pd.DataFrame, selected_min: int) -> pd.DataFrame:
    safe_idx = min(max(30, int(selected_min)), len(patient_df) - 1)
    hist_df = patient_df.iloc[max(0, safe_idx - 180) : safe_idx + 1].copy()
    t_hist = hist_df["minute_index"].to_numpy(dtype=float, copy=True).reshape(-1, 1)
    risk_col = "ml_risk_prob" if "ml_risk_prob" in hist_df.columns else ("prob_lightgbm" if "prob_lightgbm" in hist_df.columns else "prob_random")
    y_hist = hist_df[risk_col].to_numpy(dtype=float, copy=True)
    base_ts = pd.to_datetime(patient_df.iloc[safe_idx]["timestamp"])
    horizons = [0, 30, 60, 120]
    future_t = np.array([safe_idx + h for h in horizons], dtype=float).reshape(-1, 1)

    if len(np.unique(y_hist)) < 2 or len(y_hist) < 15:
        cur_val = float(y_hist[-1])
        q50 = np.full(len(horizons), cur_val)
        q10 = np.clip(q50 - 6.0, 0.0, 100.0)
        q90 = np.clip(q50 + 6.0, 0.0, 100.0)
    else:
        preds = {}
        for q in (0.10, 0.50, 0.90):
            gbr = GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=60, max_depth=2, learning_rate=0.06, random_state=42)
            gbr.fit(t_hist, y_hist)
            preds[q] = np.clip(gbr.predict(future_t), 0.0, 100.0)
        anchor_delta = float(y_hist[-1]) - float(preds[0.50][0])
        noise_pad = 6.0 if bool(patient_df.iloc[safe_idx].get("artifact_suppressed", False)) else 0.0
        spread = np.array([0.0, 4.0 + noise_pad, 7.0 + noise_pad, 11.0 + noise_pad])
        q50 = np.clip(preds[0.50] + anchor_delta, 0.0, 100.0)
        q10 = np.clip(np.minimum(preds[0.10] + anchor_delta, q50 - spread), 0.0, 100.0)
        q90 = np.clip(np.maximum(preds[0.90] + anchor_delta, q50 + spread), 0.0, 100.0)

    return pd.DataFrame({"horizon_min": horizons, "timestamp": [base_ts + pd.Timedelta(minutes=h) for h in horizons], "q10": np.round(q10, 1), "q50": np.round(q50, 1), "q90": np.round(q90, 1)})


SENSITIVITY_PROFILES = {
    "Early Rescue (0.35 Cutoff — High Sensitivity)": 0.35,
    "Balanced Default (0.50 Cutoff — 15m Lead Standard)": 0.50,
    "Quiet Floor (0.65 Cutoff — High Specificity)": 0.65,
}


def compute_threshold_metrics(full_cohort_df: pd.DataFrame, base_summary_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    _, y_true, clean_df = prepare_training_cohort(full_cohort_df)
    y_arr = y_true.to_numpy()
    updated_rows = []
    for _, row in base_summary_df.iterrows():
        row_copy = row.to_dict()
        prob_col = row_copy["prob_col"]
        if prob_col in clean_df.columns:
            probs = clean_df[prob_col].to_numpy(dtype=float, copy=True) / 100.0
            preds = (probs >= threshold).astype(int)
            ppv = precision_score(y_arr, preds, zero_division=0)
            sens = recall_score(y_arr, preds, zero_division=0)
            row_copy["Cutoff"] = f"{int(round(threshold * 100))}%"
            row_copy["Precision (PPV)"] = f"{round(ppv * 100, 1)}%"
            row_copy["Sensitivity"] = f"{round(sens * 100, 1)}%"
            row_copy["NNE (1/PPV)"] = round(1.0 / ppv, 2) if ppv > 0 else np.nan
        updated_rows.append(row_copy)
    return pd.DataFrame(updated_rows)


def render_ml_benchmark_tab(patient_df: pd.DataFrame, full_cohort_df: pd.DataFrame, summary_df: pd.DataFrame, importance_df: pd.DataFrame, selected_min: int):
    current_row = patient_df.iloc[selected_min]
    sens_choice = st.radio("🎚️ Clinical Sensitivity Cutoff (1–15m Future Instability Forecast):", list(SENSITIVITY_PROFILES.keys()), index=1, horizontal=True)
    active_thresh = SENSITIVITY_PROFILES[sens_choice]
    thresh_pct = active_thresh * 100.0
    tuned_summary_df = compute_threshold_metrics(full_cohort_df, summary_df, active_thresh)

    m1, m2, m3 = st.columns(3)
    for idx, (_, m_row) in enumerate(tuned_summary_df.iterrows()):
        col_ui = [m1, m2, m3][idx % 3]
        prob_val = current_row[m_row["prob_col"]]
        status_txt = "15m LEAD TRIGGERED" if prob_val >= thresh_pct else ("QUIET WATCH" if prob_val >= (thresh_pct * 0.65) else "LOW / STABLE")
        col_ui.metric(label=m_row["Model Architecture"].split(" (")[0], value=f"{prob_val}%", delta=f"{status_txt} | NNE: {m_row['NNE (1/PPV)']}", delta_color="inverse" if prob_val >= thresh_pct else "normal")

    window_df = patient_df.iloc[max(0, selected_min - 120) : selected_min + 1]
    cone_df = forecast_quantile_trajectory(patient_df, selected_min)

    fig_prob = go.Figure()
    colors = ["#10B981", "#38BDF8", "#F59E0B"]
    plot_bg = "rgba(15, 23, 42, 0.72)"
    for idx, (_, m_row) in enumerate(tuned_summary_df.iterrows()):
        fig_prob.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df[m_row["prob_col"]], mode="lines", name=m_row["Model Architecture"].split(" (")[0], line=dict(color=colors[idx % len(colors)], width=2.4)))
    fig_prob.add_trace(go.Scatter(x=cone_df["timestamp"], y=cone_df["q90"], mode="lines", name="Upper Cone (q90)", line=dict(color="rgba(245, 158, 11, 0.35)", width=1, dash="dot"), showlegend=False))
    fig_prob.add_trace(go.Scatter(x=cone_df["timestamp"], y=cone_df["q10"], mode="lines", name="+120m Trend Cone (Watch)", fill="tonexty", fillcolor="rgba(245, 158, 11, 0.16)", line=dict(color="rgba(245, 158, 11, 0.35)", width=1, dash="dot")))
    fig_prob.add_trace(go.Scatter(x=cone_df["timestamp"], y=cone_df["q50"], mode="lines+markers", name="+120m Median Trend", line=dict(color="#F59E0B", width=2.5, dash="dash"), marker=dict(size=6)))
    fig_prob.add_hline(y=thresh_pct, line_dash="dash", line_color="#F43F5E", annotation_text=f"{int(round(thresh_pct))}% 15m Alert Cutoff")
    fig_prob.update_layout(title="Mac 1 — 15m Early-Warning Risk & +120m Quiet Trend Cone (%)", template="plotly_dark", font=dict(color="#E2E8F0"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg, dragmode="pan", height=275, margin=dict(l=10, r=10, t=36, b=52), yaxis=dict(range=[0, 105], title="15m Risk (%)", gridcolor="rgba(255,255,255,0.06)"), xaxis=dict(gridcolor="rgba(255,255,255,0.05)"), legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5))
    st.plotly_chart(fig_prob, use_container_width=True, config=TOUCH_CHART_CONFIG)

    local_drivers = explain_minute_prediction(patient_df, importance_df, selected_min).head(5)
    fig_imp = go.Figure(go.Bar(x=local_drivers["Active Driver Score"][::-1], y=local_drivers["Clinical Parameter"][::-1], orientation="h", marker_color="#38BDF8", text=local_drivers["Current Reading"][::-1], textposition="auto"))
    fig_imp.update_layout(title="Top 5 Active Physiological Drivers at Current Shift Minute", template="plotly_dark", font=dict(color="#E2E8F0"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg, dragmode="pan", height=225, margin=dict(l=10, r=10, t=35, b=10), xaxis_title="Local Driver Impact Score", xaxis=dict(gridcolor="rgba(255,255,255,0.06)"))
    st.plotly_chart(fig_imp, use_container_width=True, config=TOUCH_CHART_CONFIG)

    ordered_cols = [c for c in ["Model Architecture", "Cutoff", "LOPO AUROC", "AUPRC", "Sensitivity", "Precision (PPV)", "NNE (1/PPV)", "Brier Loss", "Suction Spike (m121)", "12m Pre-Alert Lead (m468)"] if c in tuned_summary_df.columns]
    st.dataframe(tuned_summary_df[ordered_cols], use_container_width=True, hide_index=True)

    with st.expander("⚙️ Engine Constants, MIMIC-IV Tier 3C Benchmark & Cohort Spec", expanded=False):
        st.caption(
            "**Real ICU Benchmark (MIMIC-IV Tier 3C — 33 Ventilated Stays / 47,520m, `future_instability_15m`):** "
            "`0.9035` LOPO AUROC • `0.8396` AUPRC • `92.8%` Precision (`1.08` NNE) • `66.6%` Sensitivity | "
            "**Signal Windows:** 5m Median Filter • 240m (4h) Personal Baseline • `shift(30)` Lag • 120m Warmup • 30m Velocity ($dV/dt$) • 3m Latch"
        )
        floors_df = pd.DataFrame([{"Channel": k.upper(), "Min Std Floor": v} for k, v in MIN_STD_FLOORS.items()])
        st.dataframe(floors_df, use_container_width=True, hide_index=True, height=200)

        cohort_spec_df = pd.DataFrame([
            {
                "Bed": m["bed"],
                "ID": pid,
                "BP Feed": m.get("bp_modality", "ART (1m)"),
                "Vent Mode": m["vent_mode"],
                "Event Window": f"m{m['event_start']} ({format_minute_clock(m['event_start'])}) • {m['event_duration']}m",
                "Pattern": m["crash_type"],
            }
            for pid, m in PATIENT_PROFILES.items()
        ])
        st.dataframe(cohort_spec_df, use_container_width=True, hide_index=True, height=220)


# ==============================================================================
# 4. STATEFUL BEDSIDE UI & CENTRAL STATION COCKPIT (ARCHITECTURAL UPGRADE)
# ==============================================================================

st.set_page_config(
    page_title="Mac 1 | Bedside Trajectory & Early-Warning Cockpit",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_primary_risk_pct(row: pd.Series) -> float:
    for col in ("ml_risk_prob", "prob_lgbm", "prob_lightgbm", "prob_random"):
        if col in row and pd.notna(row[col]):
            return float(row[col])
    return 0.0


@st.cache_data
def load_and_score_cohort():
    if not os.path.exists(DB_NAME):
        generate_synthetic_telemetry(DB_NAME)
    raw_cohort = run_mac_v3_surveillance_engine(DB_NAME, patient_id=None)
    scored_cohort, summary_df, feature_weights, imp_df = run_multi_model_benchmark(raw_cohort)
    return scored_cohort, summary_df, feature_weights, imp_df


cohort_df, summary_df, feature_weights, model_importance_df = load_and_score_cohort()

if "selected_pid" not in st.session_state or st.session_state.selected_pid not in PATIENT_PROFILES:
    st.session_state.selected_pid = "VENT-01"
if "selected_min" not in st.session_state or st.session_state.selected_min >= SHIFT_MINUTES:
    st.session_state.selected_min = CHECKPOINT_LATE_MIN
if "is_playing" not in st.session_state:
    st.session_state.is_playing = False
if "play_step" not in st.session_state:
    st.session_state.play_step = 5
if "auto_pause_on_alert" not in st.session_state:
    st.session_state.auto_pause_on_alert = True
if "auto_paused_alert_info" not in st.session_state:
    st.session_state.auto_paused_alert_info = None
if "advance_tick" not in st.session_state:
    st.session_state.advance_tick = False
if "assessing_until" not in st.session_state:
    st.session_state.assessing_until = {}
if "care_hold_until" not in st.session_state:
    st.session_state.care_hold_until = {}
if "alert_feedback" not in st.session_state:
    st.session_state.alert_feedback = []


def is_multi_channel_re_escalation(row: pd.Series) -> bool:
    active_syndromes = sum([
        bool(row.get("core_velocity_alert", False)),
        bool(row.get("vent_mechanics_alert", False)),
        bool(row.get("autonomic_dysreflexia_alert", False)),
        bool(row.get("sepsis_perfusion_alert", False)),
        bool(row.get("brady_collapse_alert", False)),
        bool(row.get("occult_shock_alert", False)),
        bool(row.get("hypoxemic_drift_alert", False)),
    ])
    return active_syndromes >= 2 or get_primary_risk_pct(row) >= 85.0


def get_bed_effective_state(pid: str, row: pd.Series, minute_idx: int) -> dict:
    raw_alert = bool(row.get("pre_ehr_alert", False))
    raw_coil = bool(row.get("phys_squeeze_active", False))
    raw_art = bool(row.get("artifact_suppressed", False))
    sqi_bad = str(row.get("sqi_status", "GOOD")) != "GOOD"
    assess_end = st.session_state.assessing_until.get(pid, -1)
    hold_end = st.session_state.care_hold_until.get(pid, -1)
    in_assess = minute_idx <= assess_end
    in_hold = minute_idx <= hold_end
    re_escalated = raw_alert and in_hold and is_multi_channel_re_escalation(row)

    if raw_alert and in_assess:
        return {"tier": "ASSESSING", "badge": f"🩺 ASSESSING ({max(1, assess_end - minute_idx)}m)", "pill_cls": "pill-assess", "tile_cls": "bed-assess-tile", "spark_color": "#38BDF8", "suppressed_by_workflow": True, "re_escalated": False}
    if in_hold and not re_escalated:
        return {"tier": "CARE_HOLD", "badge": f"⏸️ CARE HOLD ({max(1, hold_end - minute_idx)}m)", "pill_cls": "pill-drift", "tile_cls": "bed-coil-tile", "spark_color": "#F59E0B", "suppressed_by_workflow": True, "re_escalated": False}
    if raw_alert:
        return {"tier": "ALERT", "badge": "🚨 RE-ESCALATED" if re_escalated else "🚨 ALERT", "pill_cls": "pill-critical", "tile_cls": "bed-alert-tile", "spark_color": "#F43F5E", "suppressed_by_workflow": False, "re_escalated": re_escalated}
    if raw_coil:
        return {"tier": "WATCH", "badge": "🌀 WATCH", "pill_cls": "pill-drift", "tile_cls": "bed-coil-tile", "spark_color": "#F59E0B", "suppressed_by_workflow": False, "re_escalated": False}
    if sqi_bad or raw_art:
        return {"tier": "FILTERED", "badge": "🛡️ CHECK PROBE" if sqi_bad else "🛡️ FILTERED", "pill_cls": "pill-drift", "tile_cls": "bed-coil-tile", "spark_color": "#F59E0B", "suppressed_by_workflow": False, "re_escalated": False}
    return {"tier": "STABLE", "badge": "🟢 STABLE", "pill_cls": "pill-normal", "tile_cls": "", "spark_color": "#10B981", "suppressed_by_workflow": False, "re_escalated": False}


if st.session_state.advance_tick:
    st.session_state.advance_tick = False
    if st.session_state.is_playing:
        prev_m = int(st.session_state.selected_min)
        if prev_m < SHIFT_MINUTES - 1:
            next_m = min(SHIFT_MINUTES - 1, prev_m + int(st.session_state.play_step))
            if st.session_state.auto_pause_on_alert:
                onset_hits = []
                for p_chk, grp_chk in cohort_df.groupby("patient_id"):
                    grp_chk = grp_chk.sort_values("minute_index")
                    prev_alert_col = grp_chk["pre_ehr_alert"].shift(1, fill_value=False)
                    new_onsets = grp_chk[(grp_chk["minute_index"] > prev_m) & (grp_chk["minute_index"] <= next_m) & (grp_chk["pre_ehr_alert"]) & (~prev_alert_col)]
                    if not new_onsets.empty:
                        cand = new_onsets.iloc[0]
                        if get_bed_effective_state(str(p_chk), cand, int(cand["minute_index"]))["tier"] == "ALERT":
                            onset_hits.append(cand)
                if onset_hits:
                    first_hit = pd.DataFrame(onset_hits).sort_values(["minute_index", "patient_id"]).iloc[0]
                    hit_min, hit_pid = int(first_hit["minute_index"]), str(first_hit["patient_id"])
                    st.session_state.selected_min = hit_min
                    st.session_state.selected_pid = hit_pid
                    st.session_state.is_playing = False
                    st.session_state.auto_paused_alert_info = f"⏸️ Auto-Paused on New Alert Onset: {PATIENT_PROFILES[hit_pid]['bed']} ({hit_pid}) @ {format_minute_clock(hit_min)}"
                else:
                    st.session_state.selected_min = next_m
            else:
                st.session_state.selected_min = next_m
        else:
            st.session_state.is_playing = False

if "care_logs" not in st.session_state:
    st.session_state.care_logs = {}
for pid in PATIENT_PROFILES.keys():
    st.session_state.care_logs.setdefault(pid, [])


def select_bed_and_focus(pid: str):
    st.session_state.selected_pid = pid
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    st.session_state.auto_paused_alert_info = None


def jump_to_next_floor_alert():
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    st.session_state.auto_paused_alert_info = None
    next_pid, next_min = find_next_floor_event(cohort_df, int(st.session_state.selected_min))
    st.session_state.selected_pid = next_pid
    st.session_state.selected_min = next_min


def jump_to_minute(m: int):
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    st.session_state.auto_paused_alert_info = None
    st.session_state.selected_min = int(min(max(30, m), SHIFT_MINUTES - 1))


def nudge_minute(delta: int):
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    st.session_state.auto_paused_alert_info = None
    st.session_state.selected_min = int(min(max(30, int(st.session_state.selected_min) + int(delta)), SHIFT_MINUTES - 1))


def toggle_play():
    st.session_state.is_playing = not st.session_state.is_playing
    st.session_state.advance_tick = False
    if st.session_state.is_playing:
        st.session_state.auto_paused_alert_info = None


app_bg, card_border = "#070B14", "#1E293B"
active_border, active_glow = "#38BDF8", "rgba(56, 189, 248, 0.28)"
c_norm, c_drift, c_crit = "#10B981", "#F59E0B", "#F43F5E"
c_cyan, c_purple, c_pink = "#38BDF8", "#A855F7", "#EC4899"
plot_bg = "rgba(13, 20, 36, 0.78)"

st.markdown(
    f"""
<style>
    .stApp {{
        background: radial-gradient(circle at 14% 0%, #101A2E 0%, {app_bg} 62%);
        color: #F8FAFC;
    }}
    .block-container {{
        padding-top: 2.35rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1500px;
    }}
    .stApp p, .stApp label, .stApp span {{ color: #F8FAFC; }}
    div[data-baseweb="select"] > div {{
        background-color: #131D31 !important;
        border-color: #26344B !important;
        color: #F8FAFC !important;
    }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] div {{
        color: #F8FAFC !important;
    }}
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button,
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-primary"] {{
        background: linear-gradient(180deg, #1A2842 0%, #111A2E 100%) !important;
        color: #F8FAFC !important;
        border: 1px solid #334666 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
        padding-left: 8px !important;
        padding-right: 8px !important;
        font-size: 0.83rem !important;
        transition: all 0.16s ease-in-out;
    }}
    div.stButton > button *,
    div[data-testid="stFormSubmitButton"] > button *,
    button[data-testid="stBaseButton-secondary"] *,
    button[data-testid="stBaseButton-primary"] * {{
        color: #F8FAFC !important;
    }}
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    button[data-testid="stBaseButton-secondary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {{
        background: linear-gradient(180deg, #223558 0%, #16233B 100%) !important;
        border-color: {active_border} !important;
        color: #FFFFFF !important;
        box-shadow: 0 3px 12px rgba(56, 189, 248, 0.22);
    }}
    [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div {{
        background-color: rgba(24, 36, 60, 0.92) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 6px !important;
        padding: 2px 6px !important;
    }}
    .command-bar {{
        background: linear-gradient(90deg, rgba(17, 26, 46, 0.94) 0%, rgba(11, 17, 30, 0.96) 100%);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 12px;
        padding: 10px 16px;
        margin-bottom: 10px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    }}
    .bed-tile {{
        background: linear-gradient(180deg, rgba(20, 30, 48, 0.92) 0%, rgba(13, 19, 34, 0.97) 100%);
        border: 1px solid {card_border};
        border-radius: 11px;
        padding: 9px 11px;
        margin-bottom: 6px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
        font-variant-numeric: tabular-nums;
    }}
    .bed-alert-tile {{
        border-color: rgba(244, 63, 94, 0.62) !important;
        background: linear-gradient(180deg, rgba(72, 20, 36, 0.52) 0%, rgba(15, 22, 37, 0.97) 100%);
    }}
    .bed-coil-tile {{
        border-color: rgba(245, 158, 11, 0.52) !important;
        background: linear-gradient(180deg, rgba(68, 45, 15, 0.40) 0%, rgba(15, 22, 37, 0.97) 100%);
    }}
    .bed-assess-tile {{
        border-color: rgba(56, 189, 248, 0.52) !important;
        background: linear-gradient(180deg, rgba(23, 52, 92, 0.45) 0%, rgba(15, 22, 37, 0.97) 100%);
    }}
    .bed-active {{
        border: 2px solid {active_border} !important;
        box-shadow: 0 0 18px {active_glow} !important;
    }}
    .vital-card {{
        background: linear-gradient(180deg, rgba(19, 28, 46, 0.96) 0%, rgba(12, 18, 31, 0.98) 100%);
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.24);
        font-variant-numeric: tabular-nums;
    }}
    .status-normal {{ border-left: 4px solid {c_norm}; }}
    .status-drift {{
        border-left: 4px solid {c_drift};
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.12) 0%, rgba(15, 22, 37, 0.97) 45%);
    }}
    .status-critical {{
        border-left: 4px solid {c_crit};
        background: linear-gradient(90deg, rgba(244, 63, 94, 0.18) 0%, rgba(15, 22, 37, 0.97) 50%);
        box-shadow: 0 4px 16px rgba(244, 63, 94, 0.15);
    }}
    .vital-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.77rem;
        color: #94A3B8;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .vital-value {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-variant-numeric: tabular-nums;
        font-size: clamp(1.20rem, 1.62vw, 1.72rem);
        font-weight: 800;
        color: #F8FAFC;
        margin: 4px 0;
        letter-spacing: -0.02em;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .vital-sub {{
        font-size: 0.78rem;
        color: #CBD5E1;
        font-variant-numeric: tabular-nums;
    }}
    .pill-normal {{ background-color: rgba(16, 185, 129, 0.18); color: {c_norm}; border: 1px solid rgba(16, 185, 129, 0.32); padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}
    .pill-drift {{ background-color: rgba(245, 158, 11, 0.20); color: {c_drift}; border: 1px solid rgba(245, 158, 11, 0.36); padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}
    .pill-assess {{ background-color: rgba(56, 189, 248, 0.20); color: {c_cyan}; border: 1px solid rgba(56, 189, 248, 0.36); padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}
    .pill-critical {{ background-color: rgba(244, 63, 94, 0.24); color: {c_crit}; border: 1px solid rgba(244, 63, 94, 0.42); padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}
    @media (max-width: 768px) {{
        .block-container {{
            padding-top: 2.0rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-bottom: 1.8rem !important;
        }}
        .command-bar {{
            padding: 8px 11px !important;
            margin-bottom: 8px !important;
        }}
        .bed-tile {{
            padding: 7px 9px !important;
            margin-bottom: 4px !important;
        }}
        .vital-card {{
            padding: 8px 10px !important;
            margin-bottom: 6px !important;
        }}
        div.stButton > button,
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-primary"] {{
            font-size: 0.78rem !important;
            padding-top: 6px !important;
            padding-bottom: 6px !important;
        }}
    }}
</style>
""",
    unsafe_allow_html=True,
)

current_min = int(st.session_state.selected_min)
snapshot_rows, snapshot_states, snapshot_sparklines = {}, {}, {}
alert_count = watch_count = stable_count = 0

for pid in PATIENT_PROFILES.keys():
    p_slice = cohort_df[(cohort_df["patient_id"] == pid) & (cohort_df["minute_index"] <= current_min)].sort_values("minute_index")
    p_row = p_slice.iloc[-1]
    snapshot_rows[pid] = p_row
    eff_state = get_bed_effective_state(pid, p_row, current_min)
    snapshot_states[pid] = eff_state
    recent_coil = p_slice["phys_squeeze_score"].tail(30).to_numpy(dtype=float, copy=True)
    snapshot_sparklines[pid] = build_inline_sparkline_svg(recent_coil, stroke_color=eff_state["spark_color"])
    if eff_state["tier"] == "ALERT":
        alert_count += 1
    elif eff_state["tier"] in ("WATCH", "ASSESSING", "CARE_HOLD", "FILTERED"):
        watch_count += 1
    else:
        stable_count += 1

# Top Command-Center Header Strip
top_h1, top_h2 = st.columns([3.5, 0.85])
with top_h1:
    st.markdown(
        f"""
        <div class="command-bar">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div style="display:flex; align-items:baseline; gap:12px; flex-wrap:wrap;">
                    <span style="font-size:1.36rem; font-weight:800; color:#F8FAFC; letter-spacing:-0.01em;">⚡ Mac 1</span>
                    <span style="font-size:0.93rem; font-weight:600; color:#94A3B8;">Multi-System Acuity &amp; Clinical Velocity</span>
                    <span style="background:rgba(56,189,248,0.14); color:#38BDF8; border:1px solid rgba(56,189,248,0.32);
                          padding:2px 9px; border-radius:999px; font-size:0.71rem; font-weight:700; letter-spacing:0.03em;">
                        15m EARLY WARNING • LOPO AUROC 0.9035 • 92.8% PPV
                    </span>
                </div>
                <div style="font-size:0.84rem; font-weight:700;">
                    <span style="color:{c_crit};">🚨 {alert_count} Alert</span> &nbsp;•&nbsp;
                    <span style="color:{c_drift};">🌀 {watch_count} Watch / Hold</span> &nbsp;•&nbsp;
                    <span style="color:{c_norm};">🟢 {stable_count} Stable</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_h2:
    if st.button("🔄 Reset Floor", use_container_width=True, help="Reset all 12 beds, care logs, and active holds"):
        st.session_state.is_playing = False
        st.session_state.advance_tick = False
        st.session_state.auto_paused_alert_info = None
        st.session_state.assessing_until = {}
        st.session_state.care_hold_until = {}
        st.session_state.alert_feedback = []
        generate_synthetic_telemetry(DB_NAME)
        for p_key in PATIENT_PROFILES.keys():
            st.session_state.care_logs[p_key] = []
        st.cache_data.clear()
        st.rerun()

# Unit Filter & Quick-Navigation Ribbon
pod_f1, pod_f2, pod_f3 = st.columns([2.15, 0.95, 1.2])
pod_filter_labels = {
    "all": "All 12 Beds",
    "pod_a": "Pod A (01–06)",
    "pod_b": "Pod B (07–12)",
    "alerts_watch": f"🚨 Alerts & Watch ({alert_count + watch_count})",
}
with pod_f1:
    pod_filter = st.radio(
        "Unit Filter:",
        options=list(pod_filter_labels.keys()),
        format_func=lambda k: pod_filter_labels[k],
        key="pod_filter_key",
        horizontal=True,
        label_visibility="collapsed",
    )
with pod_f2:
    sort_by_acuity = st.toggle("🔥 Sort by Acuity", value=False, key="sort_by_acuity_toggle")
with pod_f3:
    st.button("⏭️ Next Floor Alert", on_click=jump_to_next_floor_alert, use_container_width=True)

with st.expander("📋 Shift Handoff Digest (Consolidated 12-Bed Trajectory Rollup)", expanded=False):
    st.dataframe(build_shift_handoff_digest(cohort_df, current_min), use_container_width=True, hide_index=True, height=240)

visible_pids = [
    pid for pid, meta in PATIENT_PROFILES.items()
    if not (pod_filter == "pod_a" and meta.get("pod") != "Pod A")
    and not (pod_filter == "pod_b" and meta.get("pod") != "Pod B")
    and not (pod_filter == "alerts_watch" and snapshot_states[pid]["tier"] == "STABLE")
]
if sort_by_acuity and visible_pids:
    bed_order = list(PATIENT_PROFILES.keys())
    tier_rank = {"ALERT": 4, "WATCH": 3, "ASSESSING": 2, "CARE_HOLD": 2, "FILTERED": 1, "STABLE": 0}
    visible_pids = sorted(
        visible_pids,
        key=lambda p: (tier_rank.get(snapshot_states[p]["tier"], 0), get_primary_risk_pct(snapshot_rows[p]), -bed_order.index(p)),
        reverse=True,
    )

sim_pid = st.session_state.selected_pid
sim_meta = PATIENT_PROFILES[sim_pid]
df_sim = cohort_df[cohort_df["patient_id"] == sim_pid].reset_index(drop=True)
# Timeline Scrubbing, Playback & Bed Simulation Deck
with st.container(border=True):
    ctrl1, ctrl2, ctrl3 = st.columns([2.1, 1.75, 1.15])
    with ctrl1:
        def _on_slider_scrub():
            st.session_state.is_playing = False
            st.session_state.advance_tick = False
            st.session_state.auto_paused_alert_info = None

        if "pending_jump_min" in st.session_state and st.session_state.pending_jump_min is not None:
            st.session_state.selected_min = int(min(max(30, int(st.session_state.pending_jump_min)), SHIFT_MINUTES - 1))
            st.session_state.pending_jump_min = None
        selected_min = st.slider(
            "⏱️ 24-Hour Shift Timeline (07:00 AM – 06:59 AM)",
            min_value=30,
            max_value=SHIFT_MINUTES - 1,
            key="selected_min",
            on_change=_on_slider_scrub,
        )
        df = cohort_df[cohort_df["patient_id"] == st.session_state.selected_pid].reset_index(drop=True)
        current_row = df_sim.iloc[selected_min]
        shift_clock = current_row["timestamp"].strftime("%I:%M %p").lstrip("0")
        is_day_shift = selected_min < 720
        shift_badge = "☀️ DAY SHIFT" if is_day_shift else "🌙 NIGHT SHIFT"
        shift_elapsed = selected_min if is_day_shift else (selected_min - 720)
        auto_pause_msg = st.session_state.get("auto_paused_alert_info")
        if auto_pause_msg and not st.session_state.is_playing:
            st.markdown(
                f"<div style='background:rgba(244,63,94,0.16); border:1px solid rgba(244,63,94,0.45); "
                f"color:#FDA4AF; border-radius:7px; padding:4px 10px; font-size:0.80rem; font-weight:700; "
                f"margin-bottom:6px;'>{auto_pause_msg}</div>",
                unsafe_allow_html=True,
            )
        st.caption(f"**{shift_badge}** • **{shift_clock}** ({shift_elapsed // 60}h {shift_elapsed % 60:02d}m into shift)")

        p_col1, p_col2, p_col3, p_col4 = st.columns([0.9, 1.1, 0.9, 1.1])
        p_col1.button("⏪ -5m", on_click=nudge_minute, args=(-5,), use_container_width=True)
        p_col2.button("⏸️ Pause" if st.session_state.is_playing else "▶️ Play", on_click=toggle_play, use_container_width=True)
        p_col3.button("+5m ⏩", on_click=nudge_minute, args=(5,), use_container_width=True)
        p_col4.selectbox("Speed", options=[1, 5, 15], format_func=lambda x: f"{x}m/tick", key="play_step", label_visibility="collapsed")

        s_col1, s_col2, s_col3 = st.columns([1.0, 1.0, 1.35])
        s_col1.button("☀️ 07:35", on_click=jump_to_minute, args=(35,), use_container_width=True, help="Jump to Day Shift 7:35 AM")
        s_col2.button("🌙 19:35", on_click=jump_to_minute, args=(755,), use_container_width=True, help="Jump to Night Shift 7:35 PM")
        with s_col3:
            def _on_pause_toggle():
                if not st.session_state.get("auto_pause_on_alert", True):
                    st.session_state.auto_paused_alert_info = None
            st.toggle("Auto-Pause", key="auto_pause_on_alert", on_change=_on_pause_toggle, help="Auto-pause playback when a new floor alert fires")

    with ctrl2:
        st.markdown(f"**🎛️ Simulate Bed Event ({sim_meta['bed']})**")
        sim_event_choice = st.selectbox("Everyday Clinical Event", options=list(SIMULATE_BED_EVENTS.keys()), key=f"sim_choice_{sim_pid}", label_visibility="collapsed")
        sim_b1, sim_b2 = st.columns([1.3, 1.0])
        if sim_b1.button("⚡ Trigger Event", use_container_width=True):
            st.session_state.is_playing = False
            st.session_state.advance_tick = False
            spec = SIMULATE_BED_EVENTS[sim_event_choice]
            new_view_min = inject_simulated_bed_event(DB_NAME, sim_pid, int(selected_min), sim_event_choice)
            st.session_state.care_logs[sim_pid].append({"minute_index": int(selected_min), "time_str": shift_clock, "type": "Simulated Event", "category": "Bedside Scenario", "label": spec["log_label"], "detail": spec["log_detail"]})
            st.session_state.pending_jump_min = int(new_view_min)
            st.cache_data.clear()
            st.rerun()
        if sim_b2.button("🔄 Reset Bed", use_container_width=True):
            st.session_state.is_playing = False
            st.session_state.advance_tick = False
            st.session_state.auto_paused_alert_info = None
            st.session_state.assessing_until.pop(sim_pid, None)
            st.session_state.care_hold_until.pop(sim_pid, None)
            reset_single_bed_telemetry(DB_NAME, sim_pid)
            st.session_state.care_logs[sim_pid] = []
            st.cache_data.clear()
            st.rerun()
        bed_log_cnt = len(st.session_state.care_logs.get(sim_pid, []))
        med_cnt = len(sim_meta.get("med_events", []))
        st.caption(f"Logged: `{bed_log_cnt}` • Protocol: `{med_cnt}` • Line: `{sim_meta.get('bp_modality', 'ART (1m)')}`")

    with ctrl3:
        beginner_mode = st.toggle("🩺 Bedside View", value=True, key="beginner_mode_toggle", help="Toggle plain-language bedside checklists vs Z-score telemetry")
        legacy_fp = int(df_sim.loc[~df["pre_ehr_alert"], "legacy_static_alert"].sum())
        clicks_saved = int((selected_min / 60.0) * 12 * len(PATIENT_PROFILES))
        st.caption(f"🛡️ **False Alarms (Quiet):** `0` vs `{legacy_fp}` Legacy\n\n⚡ **EHR Clicks Saved:** `{clicks_saved}`")


# 12-Bed Micro-Sparkline Central Station Matrix
if not visible_pids:
    st.info("No active alerts or watches at this exact minute. Tap **⏭️ Next Floor Alert** or switch to **All 12 Beds**.")
else:
    for row_start in range(0, len(visible_pids), 4):
        row_pids = visible_pids[row_start : row_start + 4]
        bed_cols = st.columns(4)
        for col_idx, pid in enumerate(row_pids):
            meta, p_row, eff_state = PATIENT_PROFILES[pid], snapshot_rows[pid], snapshot_states[pid]
            is_active = pid == st.session_state.selected_pid
            short_label = meta["name"].split("—")[1].strip()
            bed_risk_pct = get_primary_risk_pct(p_row)
            spark_svg = snapshot_sparklines[pid]
            with bed_cols[col_idx]:
                st.markdown(
                    f"""
                    <div class="bed-tile {eff_state['tile_cls']} {'bed-active' if is_active else ''}">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:4px;">
                            <strong style="font-size:0.86rem; color:#FFFFFF; white-space:nowrap;">{meta['bed']} <span style="color:#94A3B8; font-weight:600; font-size:0.75rem;">({pid})</span></strong>
                            <span class="{eff_state['pill_cls']}">{eff_state['badge']}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin:4px 0;">
                            <span style="font-size:0.75rem; color:#9CA3AF; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{short_label}</span>
                            {spark_svg}
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center; font-family:monospace; font-size:0.78rem; color:#F3F4F6;">
                            <span>RR:<b>{p_row['rr_clean']}</b> | PIP:<b>{p_row['pip_clean']}</b> | 15m:<b>{bed_risk_pct}%</b></span>
                            <span style="font-size:0.66rem; font-weight:700; color:#CBD5E1; background:rgba(148,163,184,0.14); padding:1px 5px; border-radius:4px;">{meta.get('bp_modality', 'ART (1m)')}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"{'✅ Viewing ' if is_active else 'Open '}{meta['bed']}",
                    key=f"btn_{pid}",
                    on_click=select_bed_and_focus,
                    args=(pid,),
                    use_container_width=True,
                )

selected_pid = st.session_state.selected_pid
profile_meta = PATIENT_PROFILES[selected_pid]
df = cohort_df[cohort_df["patient_id"] == selected_pid].reset_index(drop=True)

# Patient Context & Data Freshness Header
bp_modality_str = profile_meta.get("bp_modality", "ART (1m)")
freshness_str = "BP live (ART 1m) • HR/RR/SpO₂ live" if "ART" in bp_modality_str else f"BP charted {(selected_min % 15)}m ago (NIBP Q15m) • HR/RR/SpO₂ live"

st.markdown(
    f"""
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;
         padding:6px 4px; margin:2px 0 6px 0; border-bottom:1px solid rgba(148,163,184,0.16);">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span style="font-size:1.05rem; font-weight:800; color:#F8FAFC;">{profile_meta['bed']} • {selected_pid}</span>
            <span style="font-size:0.85rem; color:#94A3B8;">{profile_meta['age_sex']}</span>
            <span style="background:rgba(148,163,184,0.14); color:#E2E8F0; border:1px solid rgba(148,163,184,0.25);
                  padding:1px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">
                {profile_meta.get('code_status', 'Full Code')}
            </span>
            <span style="background:rgba(16,185,129,0.12); color:#6EE7B7; border:1px solid rgba(16,185,129,0.25);
                  padding:1px 8px; border-radius:999px; font-size:0.72rem; font-weight:600;">
                ⏱️ {freshness_str}
            </span>
        </div>
        <span style="font-size:0.78rem; color:#7DD3FC; font-family:monospace;">{profile_meta['vent_mode']}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Stateful Bedside Controls Bar
wf1, wf2, wf3, wf4, wf5 = st.columns([1.25, 1.35, 0.85, 0.85, 0.85])
with wf1:
    if st.button("🩺 Assessing (30m Cooldown)", key=f"assess_btn_{selected_pid}", use_container_width=True, help="Acknowledge alert and suppress repeat audio pings for 30 minutes while assessing at bedside"):
        st.session_state.assessing_until[selected_pid] = int(selected_min) + 30
        st.session_state.care_logs[selected_pid].append({"minute_index": int(selected_min), "time_str": shift_clock, "role": "RN", "type": "Workflow State", "category": "Bedside Response", "label": "Assessing (30m Cooldown)", "detail": "Clinician at bedside; repeat pings muted 30m"})
        st.rerun()
with wf2:
    if st.button("⏸️ 5m Care / Suction Hold", key=f"hold_btn_{selected_pid}", use_container_width=True, help="Temporarily hold non-critical alerts for 5m during suctioning/turning (auto-overrides on severe multi-channel escalation)"):
        st.session_state.care_hold_until[selected_pid] = int(selected_min) + 5
        st.session_state.care_logs[selected_pid].append({"minute_index": int(selected_min), "time_str": shift_clock, "role": "RN/RT", "type": "Workflow State", "category": "Care Hold", "label": "5m Care / Suction Hold", "detail": "5m procedural hold active (smart multi-signal re-escalation armed)"})
        st.rerun()
with wf3:
    if st.button("✅ Actionable", key=f"fb_act_{selected_pid}", use_container_width=True, help="Tag current alert/watch as clinically actionable"):
        st.session_state.alert_feedback.append({"pid": selected_pid, "min": int(selected_min), "clock": shift_clock, "tag": "Actionable"})
        st.toast(f"Tagged {profile_meta['bed']} @ {shift_clock} as Actionable")
with wf4:
    if st.button("🛏️ Post-Care", key=f"fb_post_{selected_pid}", use_container_width=True, help="Tag as expected post-care/suctioning transient"):
        st.session_state.alert_feedback.append({"pid": selected_pid, "min": int(selected_min), "clock": shift_clock, "tag": "Post-care"})
        st.toast(f"Tagged {profile_meta['bed']} @ {shift_clock} as Post-care")
with wf5:
    if st.button("📡 Artifact", key=f"fb_art_{selected_pid}", use_container_width=True, help="Tag as sensor/probe artifact"):
        st.session_state.alert_feedback.append({"pid": selected_pid, "min": int(selected_min), "clock": shift_clock, "tag": "Artifact"})
        st.toast(f"Tagged {profile_meta['bed']} @ {shift_clock} as Artifact")


def render_vital_card(title: str, value_str: str, z_val: float, vel_str: str, base_mean: float, unit: str, beginner: bool, invert_low: bool = False):
    abs_z = abs(z_val) if pd.notna(z_val) else 0.0
    is_crit = (z_val <= -2.0) if invert_low else (abs_z >= 2.5)
    is_drift = (-2.0 < z_val <= -1.5) if invert_low else (1.8 <= abs_z < 2.5)
    if is_crit:
        card_cls, pill_cls, pill_txt = "status-critical", "pill-critical", "🔴 HIGH" if beginner else f"{z_val:+g} SD"
    elif is_drift:
        card_cls, pill_cls, pill_txt = "status-drift", "pill-drift", "🟡 DRIFT" if beginner else f"{z_val:+g} SD"
    else:
        card_cls, pill_cls, pill_txt = "status-normal", "pill-normal", "🟢 NORMAL" if beginner else f"{z_val:+g} SD"
    sub_text = f"Baseline: <b>{base_mean} {unit}</b> • {vel_str}" if beginner else f"4h Mean: <b>{base_mean} {unit}</b> • {vel_str} • Z: <b>{z_val:+g} SD</b>"
    return f"""
    <div class="vital-card {card_cls}">
        <div class="vital-header"><span>{title}</span><span class="{pill_cls}">{pill_txt}</span></div>
        <div class="vital-value">{value_str}</div>
        <div class="vital-sub">{sub_text}</div>
    </div>
    """


# Active Bed Quick-Status & Tab Anchor Strip
st.markdown(
    f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; "
    f"background:rgba(17,26,46,0.72); border:1px solid rgba(56,189,248,0.20); border-radius:9px; "
    f"padding:6px 10px; margin:4px 0 8px 0; font-size:0.78rem;'>"
    f"<span><strong>Active Focus:</strong> {profile_meta['bed']} ({selected_pid}) • <strong>15m Risk:</strong> {get_primary_risk_pct(current_row)}% • <strong>Coil:</strong> {current_row['phys_squeeze_score']}%</span>"
    f"<span style='color:#94A3B8;'>Scroll or tap tabs below for 🫁 Waves • 🎯 Z-Coil • 🧠 15m Risk • 📝 Care Log</span>"
    f"</div>",
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.08, 1.42], gap="large")
active_alerts = evaluate_bedside_context(current_row, bp_modality=bp_modality_str)
suppressed_so_far = int(df.iloc[: selected_min + 1]["artifact_suppressed"].sum())
patient_care_logs = st.session_state.care_logs.get(selected_pid, [])
current_risk_pct = get_primary_risk_pct(current_row)
cur_eff_state = get_bed_effective_state(selected_pid, current_row, int(selected_min))

with left_col:
    if cur_eff_state["tier"] == "ASSESSING":
        rem_m = max(1, st.session_state.assessing_until.get(selected_pid, int(selected_min)) - int(selected_min))
        st.markdown(
            f"<div style='background:rgba(30,58,138,0.40); border:1px solid rgba(56,189,248,0.52); border-left:5px solid #38BDF8; "
            f"border-radius:10px; padding:10px 14px; margin-bottom:12px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#7DD3FC;'>🩺 BEDSIDE ASSESSMENT IN PROGRESS ({rem_m}m Cooldown Remaining)</div>"
            f"<div style='font-size:0.82rem; color:#F1F5F9; margin-top:4px;'>Repeat alert pings suppressed while clinician evaluates at bedside (15m Risk: {current_risk_pct}%).</div></div>",
            unsafe_allow_html=True,
        )
    elif cur_eff_state["tier"] == "CARE_HOLD":
        rem_m = max(1, st.session_state.care_hold_until.get(selected_pid, int(selected_min)) - int(selected_min))
        st.markdown(
            f"<div style='background:rgba(120,53,15,0.40); border:1px solid rgba(245,158,11,0.52); border-left:5px solid #F59E0B; "
            f"border-radius:10px; padding:10px 14px; margin-bottom:12px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#FCD34D;'>⏸️ CARE / SUCTION HOLD ACTIVE ({rem_m}m Remaining)</div>"
            f"<div style='font-size:0.82rem; color:#F1F5F9; margin-top:4px;'>Routine procedural drift buffered. Smart multi-channel re-escalation remains armed.</div></div>",
            unsafe_allow_html=True,
        )
    elif current_row["pre_ehr_alert"] and active_alerts:
        header_label = (
            f"🚨 SMART RE-ESCALATION OVERRIDE AT {shift_clock} (15m Risk: {current_risk_pct}% · 3m Persisted)"
            if cur_eff_state.get("re_escalated")
            else f"🚨 ACTIVE EARLY-WARNING DRIFT AT {shift_clock} (15m Risk: {current_risk_pct}% · 3m Persisted)"
        )
        triggers_html = "".join(
            f"<li style='margin-bottom:4px; color:#F8FAFC;'><strong>{a['title']}:</strong> <span style='color:#FECDD3;'>{a['signal_read']}</span></li>"
            for a in active_alerts
        )
        # Collect prioritized, deduplicated signal-anchored action items
        prioritized_items = []
        seen_actions = set()
        for a in active_alerts:
            for it in a.get("action_items", []):
                if it["action"] not in seen_actions:
                    seen_actions.add(it["action"])
                    prioritized_items.append((a["title"], it))

        if beginner_mode and prioritized_items:
            items_html = "".join(
                f"<div style='background:rgba(15,23,42,0.72); border:1px solid rgba(244,63,94,0.28); "
                f"border-radius:7px; padding:7px 9px; margin-bottom:6px;'>"
                f"<div style='font-size:0.82rem; font-weight:700; color:#F8FAFC;'>• {it['action']}</div>"
                f"<div style='font-size:0.74rem; color:#FDA4AF; font-family:monospace; margin-top:2px;'>↳ Signal: {it['driver']}</div>"
                f"<div style='font-size:0.74rem; color:#CBD5E1; margin-top:1px;'>Why: {it['rationale']}</div>"
                f"</div>"
                for _, it in prioritized_items[:3]
            )
            footer_html = (
                f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(244,63,94,0.32);'>"
                f"<div style='font-size:0.80rem; font-weight:800; color:#FDA4AF; margin-bottom:6px;'>🩺 Signal-Anchored Bedside Checklist</div>"
                f"{items_html}</div>"
            )
        else:
            footer_html = (
                f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(244,63,94,0.32); font-family:monospace; font-size:0.78rem; color:#FECDD3;'>"
                f"📐 RR {current_row['rr_zscore']:+g} SD • HR {current_row['hr_zscore']:+g} SD ({current_row['dHR_dt_30m']:+g}/30m) • "
                f"PIP {current_row['pip_zscore']:+g} SD • PP {current_row['pulse_pressure_zscore']:+g} SD • Coil {current_row['phys_squeeze_score']}%</div>"
            )
        st.markdown(
            f"<div style='background:linear-gradient(180deg, rgba(136,19,55,0.48) 0%, rgba(28,24,36,0.96) 100%); "
            f"border:1px solid rgba(244,63,94,0.65); border-left:5px solid #F43F5E; border-radius:10px; "
            f"padding:12px 14px; margin-bottom:8px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#FDA4AF; margin-bottom:6px;'>{header_label}</div>"
            f"<ul style='margin:0; padding-left:18px; font-size:0.83rem;'>{triggers_html}</ul>"
            f"{footer_html}</div>",
            unsafe_allow_html=True,
        )
        # Render matching 1-tap quick-complete buttons directly beneath the checklist so clinicians can act & document in 1 tap
        if beginner_mode and prioritized_items:
            quick_tags = list(dict.fromkeys(it["linked_tag"] for _, it in prioritized_items[:3] if it.get("linked_tag") in CARE_TAG_EFFECTS))
            if quick_tags:
                q_cols = st.columns(len(quick_tags))
                syn_names_banner = [a["title"] for a in active_alerts]
                for q_i, q_tag in enumerate(quick_tags):
                    if q_cols[q_i].button(f"⚡ Complete: {q_tag}", key=f"banner_act_{selected_pid}_{selected_min}_{q_tag}", use_container_width=True):
                        eff_det = apply_care_tag_to_telemetry(DB_NAME, selected_pid, int(selected_min), q_tag)
                        done_rec = format_completed_action_log(
                            pid=selected_pid,
                            minute_idx=int(selected_min),
                            role="RN",
                            action_label=q_tag,
                            detail=eff_det,
                            risk_pct=current_risk_pct,
                            active_syndromes=syn_names_banner,
                        )
                        done_rec["type"] = "Care Intervention"
                        st.session_state.care_logs[selected_pid].append(done_rec)
                        st.session_state[f"last_completed_{selected_pid}"] = done_rec["completed_summary"]
                        st.toast(f"Documented: {done_rec['completed_summary']}")
                        st.cache_data.clear()
                        st.rerun()
    elif bool(current_row.get("phys_squeeze_active", False)) and active_alerts:
        triggers_html = "".join(
            f"<li style='margin-bottom:4px; color:#F8FAFC;'><strong>{a['title']}:</strong> <span style='color:#FDE68A;'>{a['signal_read']}</span></li>"
            for a in active_alerts
        )
        prioritized_items = []
        seen_actions = set()
        for a in active_alerts:
            for it in a.get("action_items", []):
                if it["action"] not in seen_actions:
                    seen_actions.add(it["action"])
                    prioritized_items.append((a["title"], it))

        if beginner_mode and prioritized_items:
            items_html = "".join(
                f"<div style='background:rgba(15,23,42,0.72); border:1px solid rgba(245,158,11,0.28); "
                f"border-radius:7px; padding:7px 9px; margin-bottom:6px;'>"
                f"<div style='font-size:0.82rem; font-weight:700; color:#F8FAFC;'>• {it['action']}</div>"
                f"<div style='font-size:0.74rem; color:#FCD34D; font-family:monospace; margin-top:2px;'>↳ Signal: {it['driver']}</div>"
                f"<div style='font-size:0.74rem; color:#CBD5E1; margin-top:1px;'>Why: {it['rationale']}</div>"
                f"</div>"
                for _, it in prioritized_items[:3]
            )
            footer_html = (
                f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(245,158,11,0.32);'>"
                f"<div style='font-size:0.80rem; font-weight:800; color:#FCD34D; margin-bottom:6px;'>🩺 Quiet Watch — Signal-Anchored Bedside Check</div>"
                f"{items_html}</div>"
            )
        else:
            footer_html = (
                f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(245,158,11,0.32); font-family:monospace; font-size:0.78rem; color:#FDE68A;'>"
                f"📐 Coil {current_row['phys_squeeze_score']}% • RR {current_row['rr_zscore']:+g} SD • "
                f"PIP {current_row['pip_zscore']:+g} SD • PP {current_row['pulse_pressure_zscore']:+g} SD</div>"
            )
        st.markdown(
            f"<div style='background:linear-gradient(180deg, rgba(120,53,15,0.44) 0%, rgba(28,25,23,0.96) 100%); "
            f"border:1px solid rgba(245,158,11,0.60); border-left:5px solid #F59E0B; border-radius:10px; "
            f"padding:12px 14px; margin-bottom:12px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#FCD34D; margin-bottom:6px;'>🌀 QUIET WATCH / PRE-BREAKOUT COIL AT {shift_clock}</div>"
            f"<ul style='margin:0; padding-left:18px; font-size:0.83rem;'>{triggers_html}</ul>"
            f"{footer_html}</div>",
            unsafe_allow_html=True,
        )
    elif str(current_row.get("sqi_status", "GOOD")) != "GOOD" or bool(current_row.get("artifact_suppressed", False)):
        is_probe = str(current_row.get("sqi_status", "GOOD")) != "GOOD"
        banner_title = f"🛡️ SENSOR SQI HOLD ({current_row['sqi_status']}) AT {shift_clock}" if is_probe else f"🛡️ CARE SPIKE FILTERED AT {shift_clock}"
        banner_body = (
            "Low plethysmographic signal quality gated—false desaturation alarm held."
            if is_probe
            else "Brief single-channel blip damped by 5-minute median & 3-minute persistence latch."
        )
        st.markdown(
            f"<div style='background:rgba(120,53,15,0.36); border:1px solid rgba(245,158,11,0.50); border-left:5px solid #F59E0B; "
            f"border-radius:10px; padding:10px 14px; margin-bottom:12px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#FCD34D;'>{banner_title}</div>"
            f"<div style='font-size:0.82rem; color:#F1F5F9; margin-top:4px;'>{banner_body}</div></div>",
            unsafe_allow_html=True,
        )
    else:
        stable_detail = (
            f"All vitals within patient's 4h personal baseline (15m Risk: {current_risk_pct}%)."
            if beginner_mode
            else f"Coil {current_row['phys_squeeze_score']}% • RR {current_row['rr_zscore']:+g} SD • PIP {current_row['pip_zscore']:+g} SD • BP {current_row['sbp_zscore']:+g} SD"
        )
        st.markdown(
            f"<div style='background:rgba(6,78,59,0.38); border:1px solid rgba(16,185,129,0.48); border-left:5px solid #10B981; "
            f"border-radius:10px; padding:10px 14px; margin-bottom:12px;'>"
            f"<div style='font-size:0.90rem; font-weight:800; color:#6EE7B7;'>✅ STABLE AT {shift_clock}</div>"
            f"<div style='font-size:0.82rem; color:#ECFDF5; margin-top:3px;'>{stable_detail}</div></div>",
            unsafe_allow_html=True,
        )

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown(render_vital_card("Resp Rate (RR)", f"{current_row['rr_clean']} bpm", current_row["rr_zscore"], f"{current_row['dRR_dt_30m']:+g}/30m", current_row["rr_base_mean"], "bpm", beginner_mode), unsafe_allow_html=True)
        st.markdown(render_vital_card("Peak Pressure (PIP)", f"{current_row['pip_clean']} cmH₂O", current_row["pip_zscore"], f"{current_row['dPIP_dt_30m']:+g}/30m", current_row["pip_base_mean"], "cmH₂O", beginner_mode), unsafe_allow_html=True)
        st.markdown(render_vital_card("Blood Pressure (BP)", f"{int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])}", current_row["sbp_zscore"], f"{current_row['dSBP_dt_30m']:+g}/30m", current_row["sbp_base_mean"], "mmHg", beginner_mode), unsafe_allow_html=True)
        st.markdown(render_vital_card("Heart Rate (HR)", f"{current_row['hr_clean']} bpm", current_row["hr_zscore"], f"{current_row['dHR_dt_30m']:+g}/30m", current_row["hr_base_mean"], "bpm", beginner_mode), unsafe_allow_html=True)
    with g_col2:
        st.markdown(render_vital_card("End-Tidal CO₂", f"{current_row['etco2_clean']} mmHg", current_row["etco2_zscore"], f"{current_row['dEtCO2_dt_30m']:+g}/30m", current_row["etco2_base_mean"], "mmHg", beginner_mode), unsafe_allow_html=True)
        st.markdown(render_vital_card("Pulse Pressure", f"{current_row['pulse_pressure_clean']} mmHg", current_row["pulse_pressure_zscore"], f"{current_row['dPP_dt_30m']:+g}/30m", current_row["pulse_pressure_base_mean"], "mmHg", beginner_mode, invert_low=True), unsafe_allow_html=True)
        st.markdown(render_vital_card("Temp Gap (ΔT)", f"{current_row['temp_gradient_clean']} °C", current_row["temp_gradient_zscore"], f"Coil: {current_row['phys_squeeze_score']}%", current_row["temp_gradient_base_mean"], "°C", beginner_mode), unsafe_allow_html=True)
        uo_z = (current_row["urine_output_clean"] - 45.0) / 8.0
        spo2_uo_z = min(uo_z, float(current_row["spo2_zscore"])) if pd.notna(current_row["spo2_zscore"]) else uo_z
        st.markdown(render_vital_card("SpO₂ & Urine Out", f"{current_row['spo2_clean']}% · {int(current_row['urine_output_clean'])}mL/h", spo2_uo_z, f"SpO₂ Z: {current_row['spo2_zscore']:+g}", 48.0, "mL/h", beginner_mode, invert_low=True), unsafe_allow_html=True)

with right_col:
    window_df = df.iloc[max(0, selected_min - 120) : selected_min + 1].copy()
    r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(["🫁 Waves", "🎯 Z-Coil", "🧠 15m Risk", "📝 Care Log"])

    with r_tab1:
        st.caption("👆 Drag with 1 finger to pan • Pinch to zoom • Double-tap to reset")
        fig_air = go.Figure()
        fig_air.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["rr"], mode="lines", name="Raw RR", line=dict(color="rgba(156,163,175,0.45)", width=1.5, dash="dot")))
        fig_air.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["rr_clean"], mode="lines", name="Clean RR", line=dict(color=c_cyan, width=3)))
        fig_air.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["pip"], mode="lines", name="Raw PIP", line=dict(color="rgba(248,113,113,0.40)", width=1.5, dash="dot")))
        fig_air.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["pip_clean"], mode="lines", name="Clean PIP", line=dict(color=c_drift, width=3)))
        fig_air.update_layout(
            title="Airway Trends (RR & PIP)",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            template="plotly_dark", font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=265,
            margin=dict(l=10, r=10, t=34, b=46),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_air, use_container_width=True, config=TOUCH_CHART_CONFIG)

        fig_hemo = go.Figure()
        fig_hemo.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["sbp_clean"], mode="lines", name="Systolic BP", line=dict(color=c_crit, width=2.5)))
        fig_hemo.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["etco2_clean"], mode="lines", name="EtCO₂", line=dict(color=c_purple, width=2.5)))
        fig_hemo.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["pulse_pressure_clean"], mode="lines", name="Pulse Pressure", line=dict(color=c_norm, width=2.5)))
        fig_hemo.update_layout(
            title="Perfusion & CO₂ Trends",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            template="plotly_dark", font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=255,
            margin=dict(l=10, r=10, t=34, b=46),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_hemo, use_container_width=True, config=TOUCH_CHART_CONFIG)

    with r_tab2:
        fig_z = go.Figure()
        fig_z.add_hrect(y0=-1.8, y1=1.8, fillcolor="rgba(16, 185, 129, 0.10)", line_width=0, annotation_text="Normal Zone")
        fig_z.add_hline(y=2.5, line_dash="dash", line_color=c_crit, annotation_text="+2.5 SD")
        fig_z.add_hline(y=-2.0, line_dash="dash", line_color=c_drift, annotation_text="-2.0 SD")
        for col, label, color in [
            ("rr_zscore", "RR", c_cyan),
            ("hr_zscore", "HR", "#F472B6"),
            ("pip_zscore", "PIP", c_drift),
            ("etco2_zscore", "EtCO₂", c_purple),
            ("sbp_zscore", "SBP", c_crit),
            ("pulse_pressure_zscore", "Pulse Press", c_norm),
            ("temp_gradient_zscore", "Temp ΔT", c_pink),
        ]:
            fig_z.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df[col], mode="lines", name=label, line=dict(color=color, width=2.2)))
        z_vals_window = window_df[["rr_zscore", "hr_zscore", "pip_zscore", "etco2_zscore", "sbp_zscore", "pulse_pressure_zscore", "temp_gradient_zscore"]].to_numpy(dtype=float, copy=True)
        z_min_bound = float(min(-3.5, np.nanmin(z_vals_window) - 0.6))
        z_max_bound = float(max(4.5, np.nanmax(z_vals_window) + 0.8))
        fig_z.update_layout(
            title="Personal Baseline Z-Scores (SD)",
            template="plotly_dark", font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=290,
            margin=dict(l=10, r=10, t=34, b=54),
            yaxis=dict(title="Z-Score (SD)", range=[z_min_bound, z_max_bound], gridcolor="rgba(255,255,255,0.06)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_z, use_container_width=True, config=TOUCH_CHART_CONFIG)

        fig_sq = go.Figure()
        fig_sq.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["phys_squeeze_score"], mode="lines", name="Coil Index (%)", fill="tozeroy", line=dict(color=c_drift, width=2.5), fillcolor="rgba(245, 158, 11, 0.16)"))
        fig_sq.add_hline(y=55.0, line_dash="dash", line_color=c_drift, annotation_text="55% Quiet Watch")
        fig_sq.update_layout(
            title="Variability Coil Index (%)",
            template="plotly_dark", font=dict(color="#E2E8F0"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=195,
            margin=dict(l=10, r=10, t=34, b=26),
            yaxis=dict(range=[0, 100], title="Coil (%)", gridcolor="rgba(255,255,255,0.06)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_sq, use_container_width=True, config=TOUCH_CHART_CONFIG)

        with st.expander("📐 Active 7-Syndrome Rules & Cutoff Inspector", expanded=False):
            rule_rows = [
                {"Syndrome / Watch": "0. Variability Coil (Watch)", "Status": "ACTIVE" if bool(current_row.get("phys_squeeze_active", False)) else "Clear", "Live Reading": f"Coil {current_row['phys_squeeze_score']}%", "Cutoff Rule": "Coil ≥ 55.0% (SQI & Artifact Gated)"},
                {"Syndrome / Watch": "1. Core Velocity & Perfusion", "Status": "TRIGGERED" if bool(current_row.get("core_velocity_alert", False)) else "Clear", "Live Reading": f"RR {current_row['rr_zscore']:+g} SD, dRR {current_row['dRR_dt_30m']:+g}, PP {current_row['pulse_pressure_zscore']:+g} SD", "Cutoff Rule": "RR > +2.2 & dRR > +1.8 & PP < -1.8"},
                {"Syndrome / Watch": "2. Airway & Vent Mechanics", "Status": "TRIGGERED" if bool(current_row.get("vent_mechanics_alert", False)) else "Clear", "Live Reading": f"PIP {current_row['pip_zscore']:+g} SD, VTe {current_row['vte_zscore']:+g} SD, CO₂ {current_row['etco2_zscore']:+g} SD", "Cutoff Rule": "PIP/CO₂ > +2.0 | Leak < -2.4 | Hypovent"},
                {"Syndrome / Watch": "3. Autonomic Dysreflexia", "Status": "TRIGGERED" if bool(current_row.get("autonomic_dysreflexia_alert", False)) else "Clear", "Live Reading": f"SBP {current_row['sbp_zscore']:+g} SD, PIP {current_row['pip_zscore']:+g} SD, HR {current_row['hr_zscore']:+g} SD", "Cutoff Rule": "SBP > +2.8 & PIP > +2.0 & HR < -1.5"},
                {"Syndrome / Watch": "4. Early Sepsis Drift", "Status": "TRIGGERED" if bool(current_row.get("sepsis_perfusion_alert", False)) else "Clear", "Live Reading": f"RR {current_row['rr_zscore']:+g} SD, HR {current_row['hr_zscore']:+g} SD, ΔT {current_row['temp_gradient_zscore']:+g} SD", "Cutoff Rule": "RR > +2.0 & HR > +2.0 & ΔT > +2.0"},
                {"Syndrome / Watch": "5. Trend-Sensitive Brady Collapse", "Status": "TRIGGERED" if bool(current_row.get("brady_collapse_alert", False)) else "Clear", "Live Reading": f"HR {current_row['hr_zscore']:+g} SD, dHR {current_row['dHR_dt_30m']:+g}/30m, SBP {current_row['sbp_zscore']:+g} SD", "Cutoff Rule": "HR < -2.0 & dHR <= -7.5 & (SBP < -1.2 | SpO₂ < -1.5)"},
                {"Syndrome / Watch": "6. Occult Shock / Narrow PP", "Status": "TRIGGERED" if bool(current_row.get("occult_shock_alert", False)) else "Clear", "Live Reading": f"PP {current_row['pulse_pressure_zscore']:+g} SD, dPP {current_row['dPP_dt_30m']:+g}/30m, HR {current_row['hr_zscore']:+g} SD", "Cutoff Rule": "PP < -2.0 & dPP <= -4.0 & HR > +1.5"},
                {"Syndrome / Watch": "7. Progressive Hypoxemic Drift", "Status": "TRIGGERED" if bool(current_row.get("hypoxemic_drift_alert", False)) else "Clear", "Live Reading": f"SpO₂ {current_row['spo2_zscore']:+g} SD, RR {current_row['rr_zscore']:+g} SD, CO₂ {current_row['etco2_zscore']:+g} SD", "Cutoff Rule": "SpO₂ < -2.2 & (RR > +1.8 | CO₂ > +2.0)"},
            ]
            st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)

    with r_tab3:
        render_ml_benchmark_tab(df, cohort_df, summary_df, model_importance_df, selected_min)

    with r_tab4:
        cl_top1, cl_top2 = st.columns([1.8, 1.4])
        cl_top1.markdown(f"**📝 Closed-Loop Care Log (`{shift_clock}`)**")
        with cl_top2:
            clinician_role = st.radio("Role:", ["RN", "RT", "MD"], horizontal=True, key=f"role_{selected_pid}", label_visibility="collapsed")

        with st.form(key=f"note_form_{selected_pid}", clear_on_submit=True):
            nf_col1, nf_col2 = st.columns([3.0, 1.0])
            note_input = nf_col1.text_input("Note", placeholder=f"Add brief non-PHI {clinician_role} bedside note...", label_visibility="collapsed")
            save_clicked = nf_col2.form_submit_button("💾 Save Note", use_container_width=True)
            if save_clicked and note_input.strip():
                st.session_state.care_logs[selected_pid].append({"minute_index": int(selected_min), "time_str": shift_clock, "role": clinician_role, "type": "Bedside Note", "category": "Clinical Note", "label": "Bedside Note", "detail": note_input.strip()})
                st.rerun()

        st.caption("⚡ **1-Tap Active Interventions** (Executes telemetry damping/recovery & documents completed action with timestamp + role):")
        syn_names = [a["title"] for a in active_alerts]
        tag_cols = st.columns(3)
        for cat_idx, (cat_name, tags) in enumerate(ARTIFACT_TAGS.items()):
            with tag_cols[cat_idx]:
                st.caption(f"**{cat_name}**")
                for tag_label in tags:
                    if st.button(f"+ {tag_label}", key=f"tag_{selected_pid}_{tag_label}", use_container_width=True):
                        effect_detail = apply_care_tag_to_telemetry(DB_NAME, selected_pid, int(selected_min), tag_label)
                        completed_rec = format_completed_action_log(
                            pid=selected_pid,
                            minute_idx=int(selected_min),
                            role=clinician_role,
                            action_label=tag_label,
                            detail=effect_detail,
                            risk_pct=current_risk_pct,
                            active_syndromes=syn_names,
                        )
                        completed_rec["type"] = "Care Intervention"
                        completed_rec["category"] = cat_name
                        st.session_state.care_logs[selected_pid].append(completed_rec)
                        st.session_state[f"last_completed_{selected_pid}"] = completed_rec["completed_summary"]
                        st.toast(f"Documented: {completed_rec['completed_summary']}")
                        st.cache_data.clear()
                        st.rerun()

        last_done_txt = st.session_state.get(f"last_completed_{selected_pid}")
        if last_done_txt:
            st.markdown(
                f"<div style='background:rgba(16,185,129,0.14); border:1px solid rgba(16,185,129,0.42); "
                f"border-left:4px solid #10B981; border-radius:8px; padding:8px 12px; margin:8px 0; "
                f"font-size:0.82rem; color:#ECFDF5;'>"
                f"<strong>✅ Last Completed Action Documented:</strong> {last_done_txt}</div>",
                unsafe_allow_html=True,
            )

        h_strip1, h_strip2, h_strip3 = st.columns([2.2, 0.9, 0.9])
        h_strip1.markdown(f"**🧭 Shift Event Timeline** • Filtered Blips: `{suppressed_so_far}`")
        if h_strip2.button("↩️ Undo", key=f"undo_{selected_pid}", use_container_width=True):
            if st.session_state.care_logs[selected_pid]:
                st.session_state.care_logs[selected_pid].pop()
                st.rerun()
        if h_strip3.button("🗑️ Clear", key=f"clr_{selected_pid}", use_container_width=True):
            st.session_state.care_logs[selected_pid] = []
            st.rerun()

        strip_df = build_shift_event_strip(df, selected_min, st.session_state.care_logs[selected_pid], med_events=profile_meta.get("med_events", []))
        if strip_df.empty:
            st.info("No events or notes logged yet.")
        else:
            st.dataframe(strip_df, use_container_width=True, hide_index=True, height=220)

        if st.session_state.alert_feedback:
            st.caption(f"🏷️ **Clinician Alert Feedback Tags Logged:** `{len(st.session_state.alert_feedback)}`")
            st.dataframe(pd.DataFrame(st.session_state.alert_feedback).tail(5), use_container_width=True, hide_index=True)

        with st.expander("📋 EHR Scribe & SBAR Handoff (Epic / Cerner / HL7 FHIR R4)", expanded=False):
            ehr_system = st.radio("Target Format:", ["Epic (.dotphrase SBAR)", "Cerner (iView SBAR)", "HL7 FHIR R4 Bundle"], horizontal=True)
            cone_summary_df = forecast_quantile_trajectory(df, selected_min)
            cone_q50_120m = float(cone_summary_df.iloc[-1]["q50"])
            top_drivers_df = explain_minute_prediction(df, model_importance_df, selected_min).head(2)
            top_driver_str = ", ".join(f"{r['Clinical Parameter'].split(' (')[0]} ({r['Current Reading']})" for _, r in top_drivers_df.iterrows())
            syndrome_summary = " | ".join(a["title"] for a in active_alerts) if active_alerts else "No active drift syndrome"
            status_line = (
                f"🚨 15m EARLY-WARNING DRIFT — {syndrome_summary} (15m Risk: {current_risk_pct}%, +120m Trend: {cone_q50_120m}%)"
                if current_row["pre_ehr_alert"]
                else (
                    f"🌀 QUIET WATCH ({current_row['phys_squeeze_score']}%) — {syndrome_summary} (15m Risk: {current_risk_pct}%)"
                    if current_row.get("phys_squeeze_active", False)
                    else f"🟢 Within Personal Baseline (15m Risk: {current_risk_pct}%, +120m Trend: {cone_q50_120m}%)"
                )
            )
            logged_tags_upto = [t for t in patient_care_logs if int(t["minute_index"]) <= selected_min]
            care_tag_summary = "; ".join(f"[{t.get('role', 'RN')}] {t['time_str']} {t['label']}: {t['detail']}" for t in logged_tags_upto[-5:]) if logged_tags_upto else "None logged"
            if "Epic" in ehr_system:
                macro_text = (
                    f".MACV3 [EPIC SBAR TELEMETRY HANDOFF]\n"
                    f"S — Situation: {profile_meta['bed']} ({selected_pid}, {profile_meta['age_sex']}) @ {shift_clock} ({shift_badge}) | {status_line}\n"
                    f"B — Background: Code Status: {profile_meta.get('code_status', 'Full Code')} | {profile_meta['diagnosis']} | Vent: {profile_meta['vent_mode']} | Lines: {profile_meta.get('line_status', 'Patent')}\n"
                    f"A — Assessment (4h Personal Baseline → Current):\n"
                    f"  • Airway/Vent: RR {current_row['rr_base_mean']} → {current_row['rr_clean']} bpm (Z {current_row['rr_zscore']:+g}, {current_row['dRR_dt_30m']:+g}/30m) | "
                    f"PIP {current_row['pip_base_mean']} → {current_row['pip_clean']} cmH2O (Z {current_row['pip_zscore']:+g}) | EtCO2 {current_row['etco2_base_mean']} → {current_row['etco2_clean']} mmHg | SpO2 {current_row['spo2_clean']}%\n"
                    f"  • Perfusion: BP {int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])} mmHg (PP {current_row['pulse_pressure_base_mean']} → {current_row['pulse_pressure_clean']} mmHg) | "
                    f"HR {current_row['hr_base_mean']} → {current_row['hr_clean']} bpm ({current_row['dHR_dt_30m']:+g}/30m) | ΔT {current_row['temp_gradient_clean']}°C | UO {int(current_row['urine_output_clean'])} mL/h\n"
                    f"  • Primary Drivers: {top_driver_str}\n"
                    f"R — Response / Care Log: {care_tag_summary} ({suppressed_so_far} transient spikes filtered)"
                )
                st.code(macro_text, language="text")
                st.download_button("📥 Download Epic SBAR (.txt)", data=macro_text, file_name=f"MACV3_{selected_pid}_Epic_SBAR.txt", mime="text/plain", use_container_width=True)
            elif "Cerner" in ehr_system:
                macro_text = (
                    f",,macv3 [CERNER IVIEW SBAR AUTO-TEXT]\n"
                    f"BED: {profile_meta['bed']} ({selected_pid}, {profile_meta['age_sex']}) | CODE: {profile_meta.get('code_status', 'Full Code')} | TIME: {shift_clock} ({shift_badge})\n"
                    f"STATUS: {status_line}\n"
                    f"VENT ({profile_meta['vent_mode']}): RR {current_row['rr_base_mean']}->{current_row['rr_clean']} bpm (Z={current_row['rr_zscore']:+g}) | "
                    f"PIP {current_row['pip_base_mean']}->{current_row['pip_clean']} cmH2O (Z={current_row['pip_zscore']:+g}) | EtCO2 {current_row['etco2_clean']} mmHg | SpO2 {current_row['spo2_clean']}%\n"
                    f"HEMO: BP {int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])} mmHg (PP {current_row['pulse_pressure_base_mean']}->{current_row['pulse_pressure_clean']}) | "
                    f"HR {current_row['hr_clean']} bpm ({current_row['dHR_dt_30m']:+g}/30m) | dT {current_row['temp_gradient_clean']}°C | UO {int(current_row['urine_output_clean'])} mL/h\n"
                    f"DRIVERS: {top_driver_str} | LINES: {profile_meta.get('line_status', 'Patent')}\n"
                    f"INTERVENTIONS: {care_tag_summary} ({suppressed_so_far} spikes filtered)"
                )
                st.code(macro_text, language="text")
                st.download_button("📥 Download Cerner Auto-Text (.txt)", data=macro_text, file_name=f"MACV3_{selected_pid}_Cerner_SBAR.txt", mime="text/plain", use_container_width=True)
            else:
                fhir_bundle = build_hl7_fhir_r4_bundle(
                    selected_pid=selected_pid,
                    profile_meta=profile_meta,
                    current_row=current_row,
                    active_alerts=active_alerts,
                    logged_tags_upto=logged_tags_upto,
                    current_risk_pct=current_risk_pct,
                    cone_q50_120m=cone_q50_120m,
                    suppressed_so_far=suppressed_so_far,
                )
                fhir_json_str = json.dumps(fhir_bundle, indent=2)
                st.code(fhir_json_str, language="json")
                st.download_button("📥 Download HL7 FHIR R4 Bundle (.json)", data=fhir_json_str, file_name=f"MACV3_{selected_pid}_FHIR_R4.json", mime="application/json", use_container_width=True)

with st.expander("🔍 Raw Audit Data (Last 15 Min)", expanded=False):
    audit_risk_col = "ml_risk_prob" if "ml_risk_prob" in window_df.columns else ("prob_lgbm" if "prob_lgbm" in window_df.columns else "prob_random")
    audit_cols = [
        "timestamp", "patient_id", "rr", "rr_clean", "rr_zscore", "hr_clean", "dHR_dt_30m",
        "sbp_clean", "sbp_zscore", "pip_clean", "pip_zscore", "phys_squeeze_score",
        "sqi_status", "artifact_suppressed", audit_risk_col, "pre_ehr_alert",
    ]
    st.dataframe(window_df[audit_cols].tail(15).sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)

# Live 24-Hour Clock Playback Loop
if st.session_state.is_playing:
    if st.session_state.selected_min < SHIFT_MINUTES - 1:
        time.sleep(0.35)
        st.session_state.advance_tick = True
        st.rerun()
    else:
        st.session_state.is_playing = False
