# Stillroom — Empty Room Energy Detection (PS3)

Occupancy prediction and defensible energy-waste investigation on the ROBOD campus dataset (PS3). Built with FastAPI, dual SQLite databases, React + TypeScript + Vite, and strictly causal gap-safe ML pipelines.

## 1. Project Overview
Stillroom predicts 5-minute room occupancy across five campus rooms, detects avoidable electrical consumption (`lighting_energy`, `ceiling_fan_energy`, `plug_load_energy`) while separating HVAC thermal cooling (`chilled_water_energy`), explains predictions with room-median perturbations and independent environmental TreeSHAP, and enforces explicit safety states so advisory alerts never trigger unsafe automatic shutdowns.

## 2. Architecture
- **ML & Feature Pipeline (`energy/features.py`, `energy/features_v2.py`):**
  - Strictly causal (`past-only-v1`), drops `occupant_count`, handles multi-week gaps and room boundaries via 5-minute segment resets, replaces cumulative `rainfall_raw` with `rainfall_delta_5m`, and computes gap-safe `01:00–04:55` observed-night baselines unlocked at `06:00`.
  - **Primary Model (`Single-RF-v2` + Global Platt Calibration):** `RandomForestClassifier` (75 features, `0.932057` 3-fold chronological pooled OOF Macro-F1, `0.925684` Dec 9 Macro-F1, nested Platt ECE `0.0398 -> 0.0200`).
  - **Independent Environmental Witness (`M_env-CatBoost`):** Circuit-free & illuminance-free (`0.901350` pooled OOF Macro-F1, raw ECE `0.0491`) for `FORGOTTEN_LIGHT_CONTRADICTION` detection.
  - **Rejected Research Experiments (kept in ledger only):** Two-stage stacking (`0.923936`) and HMM smoothing (`0.919481`–`0.924933`, which smeared crisp class entry/exit boundaries).
- **Policy & Safety Engine (`energy/policy.py`):** Per-room empty nighttime standby baselines (`>= 24` slots), `1.5×` standby threshold, vacancy/load persistence, and 4 safety statuses (`ADVISORY_ELIGIBLE`, `SUPPRESSED_TRANSITION`, `SUPPRESSED_PARTIAL_CIRCUIT`, `HVAC_DIAGNOSTIC_ONLY`). Advisory only — no automatic switching.
- **Backend (`energy/api.py`):** FastAPI serving frozen read-only replay SQLite (`?mode=ro`), writable operational SQLite (`artifacts/ops.sqlite`) for incident acknowledgements, live explainability (`/api/explain/{record_id}`), policy simulation (`/api/simulations`), and CSV work-order export (`/api/incidents/export.csv`).
- **Frontend (`frontend/src/main.tsx`):** React 19 + TypeScript + custom gap-aware SVG timeline charts (`Building Overview`, `Room Investigation`, `Policy Comparison`, `Model Health`).

## 3. Prerequisites
- Python 3.11+ (tested on Python 3.14)
- Node.js 18+ and npm (only needed if rebuilding `frontend/dist/`)

## 4. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Or run `.\scripts\setup.ps1` on Windows / `./scripts/setup.sh` on Linux/macOS.)*

## 5. Frontend Setup (Optional — pre-built `frontend/dist/` is included)
```powershell
npm ci --prefix frontend --include=dev
npm run build --prefix frontend
```

## 6. Environment Variables
No secrets or API keys are required. See `.env.example` for optional runtime overrides:
- `STILLROOM_MODE`: `candidate` (default, serves `Single-RF-v2 + Platt`) or `baseline` (serves `B1-current`).
- `PORT`: Server port (default `8000`).

## 7. How to Start the Application
```powershell
python -m uvicorn energy.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
- **Offline Recovery:** Open `artifacts/candidates/checkpoint1/recovery_candidate.html` (or `artifacts/recovery.html`) directly in any browser without a server.

## 8. How to Run Tests
```powershell
python -B -m pytest -q -p no:cacheprovider
python -m energy.build --validate
npm run build --prefix frontend
```

## 9. Important Model & Database Artifacts
- `submission.csv` — Baseline `B1-current` competition submission (`12,960` rows).
- `artifacts/candidates/checkpoint1/submission_candidate.csv` — Candidate `Single-RF-v2 + Platt` competition submission (`12,960` rows).
- `artifacts/candidates/checkpoint1/candidate_bundle.joblib` & `candidate_submission_bundle.joblib` — Serialized replay and full-train submission bundles.
- `artifacts/candidates/checkpoint1/candidate_replay.sqlite` & `artifacts/replay.sqlite` — Frozen read-only evaluation databases (`2021-12-10`, `1,440` rows).
- `artifacts/ops.sqlite` — Writable SQLite database storing facility-manager incident acknowledgements.
- `artifacts/experiment_ledger.json`, `drift_report.json`, `calibration_report.json`, `hmm_results.json` — Model Health research telemetry.

## 10. Known Limitations
- Only `2021-12-09` and `2021-12-10` contain labelled December data across all five rooms (`Rooms 1–3` have zero November rows).
- Cost (`S$0.3003/kWh`, SP Group Q4 2025 incl. 9% GST) and carbon (`0.404 kg CO2e/kWh`, EMA 2025) are illustrative Singapore estimates of potentially avoidable electricity, never measured post-intervention savings.
- `Stillroom` is strictly advisory and does not execute physical relay switching.
