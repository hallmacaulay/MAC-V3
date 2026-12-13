# ⚡ MAC-V3 — Multi-System Acuity & Clinical Velocity

> **Patient-Calibrated Bedside Telemetry Surveillance & 15-Minute Early-Warning Cockpit**  
> Built from frontline high-acuity complex care & tracheostomy/ventilator nursing experience to catch multi-system physiological drift early while eliminating routine bedside alarm fatigue.

---

## 🎯 Why MAC-V3 Exists (The Bedside Problem)

On high-acuity complex care and ventilator units, conventional patient monitors rely on **static, population-wide thresholds** (e.g., `RR > 20`, `SpO₂ < 92%`, `SBP < 100`, `HR < 60`). In daily clinical practice, that creates two dangerous failure modes:

1. **Chronic Alarm Fatigue:** Routine nursing and respiratory therapy care—inline suctioning, patient turns, Foley checks, or a slipped pulse-ox probe—triggers constant transient nuisance alarms, conditioning staff to tune out beeps.
2. **"Boiling Frog" Decompensation:** Subtle, coordinated multi-system drift (rising airway resistance + narrowing pulse pressure + creeping respiratory velocity) often unfolds **10 to 15+ minutes before** any single vital sign crosses a static crisis line. Meanwhile, patients with atypical baselines (e.g., chronic hypercapnic COPD or high-cervical spinal cord injury) either trigger endless false alarms or mask early deterioration.

**MAC-V3** solves both by calibrating against each patient's own rolling physiological baseline, filtering out transient sensor/care noise, and forecasting **1-to-15 minute acute instability** with clinician-in-the-loop workflow controls.

---

## 🏗️ System Architecture & Signal Pipeline

1. **Signal-Quality Gating (SQI) & Median Denoising:**
   * Applies a **5-minute rolling median filter** across continuous channels (`RR`, `HR`, `SpO₂`, `SBP`, `DBP`, `EtCO₂`, `PIP`, `VTe`, core-peripheral `ΔT`) to suppress 1–2 minute suctioning, coughing, and repositioning spikes.
   * Gates out low-perfusion pulse oximetry drops (`CHECK PROBE`) before risk scoring.
2. **Patient-Calibrated Personal Baselines & Cold-Start Warmup:**
   * Computes a **4-hour (240-minute) lagged personal baseline** (`shift(30)`) with clinically safe minimum standard-deviation floors and a **120-minute cold-start warmup blend** so new admissions or shift handoffs remain stable without divide-by-zero noise.
3. **30-Minute Physiological Velocity ($dV/dt$) & Variability Coil Index:**
   * Tracks 30-minute rate-of-change derivatives (`dRR/dt`, `dHR/dt`, `dPIP/dt`, `dEtCO₂/dt`, `dPP/dt`, `dSBP/dt`) alongside a multi-channel **Variability Coil Index (0–100%)** that highlights coordinated sub-threshold strain (`🌀 Watch`) before a full alert fires.
4. **7-Syndrome Early-Warning Detector Suite + 3-Minute Persistence Latch:**
   * Requires coordinated multi-vital abnormalities sustained over a **3-minute persistence window** across seven clinical patterns:
     1. **Core Velocity & Perfusion Strain** (tachypneic acceleration + narrowing pulse pressure)
     2. **Airway & Ventilator Mechanics Drift** (rising `PIP` + `EtCO₂` retention, cuff/circuit leak, or silent hypoventilation)
     3. **Autonomic Dysreflexia** (acute `SBP` surge + `PIP` rise + reflex bradycardia)
     4. **Early Sepsis / Vasodilatory Drift** (tachypnea + tachycardia + core-peripheral `ΔT` widening)
     5. **Trend-Sensitive Bradycardic Collapse** (rapid downward `dHR/dt` velocity + hypotension/hypoxemia)
     6. **Occult Shock / Narrowing Pulse Pressure** (`dPP/dt` compression + compensatory tachycardia)
     7. **Progressive Gas-Exchange / Hypoxemic Drift** (`SpO₂` drop + compensatory respiratory drive)
5. **15-Minute Future Instability Forecasting (`LightGBM`):**
   * Trains out-of-patient cross-validated gradient-boosted decision trees (`LeaveOneGroupOut` / `GroupKFold`) to predict `future_instability_15m`, paired with **+120-minute quantile trend cones (`q10 / q50 / q90`)** and per-minute physiological driver attribution.

---

## 📊 Validation & Benchmark Performance

Evaluated using strict **patient-grouped out-of-sample validation** (zero patient overlap between train and test folds) on real ICU ventilated stays (**MIMIC-IV Tier 3C — 33 stays / 47,520 patient-minutes**) as well as the 12-bed complex-care simulation cohort:

| Benchmark Metric | MIMIC-IV ICU Cohort *(33 Stays / 47,520m)* | What It Means at the Bedside |
| :--- | :---: | :--- |
| **LOPO AUROC** *(1–15m Lead Target)* | **`0.9035`** | Strong separation between impending 15-minute drift and calm minutes across unseen patients |
| **Precision-Recall AUC (AUPRC)** | **`0.8396`** | High reliability under real-world class imbalance where acute events are rare |
| **Positive Predictive Value (PPV)** | **`92.8%`** | ~9.3 out of 10 triggered alert minutes correspond to true impending instability |
| **Number Needed to Evaluate (NNE)** | **`1.08`** | Minimal wasted bedside checks per true clinical catch |
| **Sensitivity (15m Lead Window)** | **`66.6%`** | Captures two-thirds of acute deterioration minutes up to 15 minutes ahead |

---

## 🖥️ Bedside Cockpit Features (`app.py`)

* **12-Bed Micro-Sparkline Central Station Matrix:** Displays Pod A (`01–06`) and Pod B (`07–12`) with embedded 30-minute SVG coil sparklines, arterial (`ART 1m`) vs. cuff (`NIBP Q15m`) data-freshness indicators, and acuity sorting.
* **3-Tier Status Hierarchy (`🚨 Alert` / `🌀 Watch` / `🟢 Stable`):** Replaces cluttered multi-alarm popups with consolidated syndrome cards and plain-language bedside action checklists (**Bedside View** vs. **Z-Score Telemetry View**).
* **Stateful Alarm-Fatigue Controls:**
  * **🩺 Assessing (30m Cooldown):** Mutes repeat audio/auto-pause pings for 30 minutes once a nurse or RT is at the bedside evaluating.
  * **⏸️ 5m Care / Suction Hold + Smart Re-Escalation:** Buffers expected procedural drift during suctioning or turning while automatically breaking through (`🚨 RE-ESCALATED`) if $\ge 2$ syndromes fire concurrently or 15-minute risk surges $\ge 85\%$.
  * **🏷️ Ground-Truth Feedback Tags:** One-tap `Actionable`, `Post-Care`, and `Artifact` logging for quality-improvement audits.
* **Shift Handoff Digest & Multi-Format EHR Scribe:** Generates a consolidated 12-bed shift trajectory rollup plus one-click SBAR exports for **Epic (`.MACV3`)**, **Cerner (`,,macv3`)**, and **HL7 FHIR R4 Bundles (`.json`)**.

---

## 🚀 Quick Start

### 1. Run Locally or in GitHub Codespaces
```bash
git clone https://github.com/hallmacaulay/MAC-V3.git
cd MAC-V3
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run Episode-Level Alarm-Fatigue & Subgroup Validation (`validate_mac_v3.py`)
```bash
python validate_mac_v3.py --export-csv
```
Outputs minute-level discrimination metrics alongside **episode-level audible alarms silenced (%)**, **false alerts per 12h shift**, **median early-warning lead time**, and **ART vs. NIBP subgroup audits**.

---

## 📁 Repository Structure

```text
├── app.py                  # Complete MAC-V3 surveillance engine, ML pipeline & Streamlit bedside cockpit
├── validate_mac_v3.py      # Phase 1 & Phase 2 episode-level alarm-silencing & subgroup validation harness
├── requirements.txt        # Python dependencies (streamlit, pandas, numpy, plotly, scikit-learn, lightgbm)
└── .devcontainer/          # One-click GitHub Codespaces environment configuration
```

---

## ⚠️ Clinical Disclaimer

*MAC-V3 is an engineering and clinical informatics research prototype built for retrospective validation, simulation, and quality-improvement evaluation. It is not a cleared Software as a Medical Device (SaMD) and is not intended for standalone clinical diagnosis or direct patient care without institutional governance and human bedside judgment.*
