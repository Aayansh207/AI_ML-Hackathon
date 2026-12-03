# Stillroom — Architecture & Live Hackathon Walkthrough

## 1. End-to-End Architecture

```
Dataset/train.csv (39,168 rows, occupant_count dropped on load) + Dataset/test.csv (12,960 rows)
   ├──▶ energy/features.py        (baseline causal schema: past-only-v1)
   ├──▶ energy/features_v2.py     (candidate causal schema: rainfall_delta_5m, physical,
   │                               gap-safe 01:00–05:00 night baselines @ 06:00, compact temporal)
   ├──▶ scripts/run_phase3_experiments.py  --> artifacts/experiment_ledger.json (26 runs)
   ├──▶ scripts/calibrate_and_smooth.py    --> artifacts/calibration_report.json, hmm_results.json
   ├──▶ scripts/build_candidate_artifacts.py
   │       ├── candidate_bundle.joblib (Single-RF-v2 + Global Platt + M_env-CatBoost)
   │       ├── candidate_replay.sqlite (read-only held-out Dec 10 replay)
   │       ├── candidate_explainability.json (Permutation + M_env native TreeSHAP)
   │       ├── submission_candidate.csv (12,960 validated rows)
   │       └── recovery_candidate.html (zero-server offline fallback)
   ├──▶ energy/policy.py          (30m vacancy, 95% empty score, 10m load, FORGOTTEN_LIGHT_CONTRADICTION,
   │                               safety_status, partial-circuit suppression, EMA SGD/CO2e helpers)
   ├──▶ energy/api.py             (FastAPI: read-only replay SQLite + writable artifacts/ops.sqlite)
   └──▶ frontend/src/main.tsx     (React 19 + TypeScript + SVG multi-track dashboard)
```

## 2. Live 4-Minute Hackathon Demo Script

1. **Building Overview (`http://127.0.0.1:8000`):**
   - Point out the `HELD-OUT REPLAY` badge (honest historical replay of 10 Dec 2021, not fake live sensors).
   - Move the replay clock slider to **`05:30` SGT** (early morning before classes): notice **Room 5** shows `FORGOTTEN_LIGHT_CONTRADICTION` / `ADVISORY_ELIGIBLE` with sustained lighting energy above standby and both `Single-RF-v2` and `M_env-CatBoost` confirming vacancy.
   - Show the **Start here** ranked queue and **Export work orders CSV** (`/api/incidents/export.csv`).
2. **Room Investigation (`Room 5` & `Room 1`):**
   - Click into Room 5 to show the three synchronized SVG tracks:
     - *Circuit load vs standby* (shaded amber excess above standby).
     - *Occupancy evidence* (`P_full` calibrated vs dashed `P_env` independent environmental probability; toggle `Show held-out ground truth` to compare).
     - *Indoor CO₂*.
   - Inspect the right-hand cursor card: `safety_status` (`ADVISORY_ELIGIBLE`), **Sensor & circuit health** (`Sensors OK · 3/3 (complete)`), **HVAC diagnostics · thermal excluded** (`AHU fan` kWh electrical vs `Chilled water` kWh-th thermal; switch to Room 1 to see `FCU fan` instead), and **Why this prediction?** (showing `Single-RF-v2` sensitivity drivers + separate `M_env` native TreeSHAP log-odds).
   - Select an incident chip below, choose `Verified waste`, add a note, and click **Save** (persists to separate writable `artifacts/ops.sqlite`, keeping `replay.sqlite` read-only).
3. **Policy Comparison (`Policy comparison` tab):**
   - Adjust **Persistent vacancy** (`0 -> 30 min`), **Minimum P(empty)** (`50% -> 95%`), **Standby multiplier** (`1.5x`), and **Singapore Tariff** (`S$0.3003/kWh`).
   - Show the **Pareto trade-off**: naive first-empty triggers dozens of noisy alerts with occupied-room disruptions, whereas the 30-min/95% policy eliminates occupied-room disruptions on Dec 10 while reporting estimated S$ and kg CO₂e (EMA 2025 `0.404 kg CO2e/kWh`).
4. **Model & Evidence (`Model & evidence` tab):**
   - Walk through the **Experiment ledger** (`B0-RF 0.8772` → `B1-current 0.9187` → `Single-RF-v2 0.9321` pooled OOF Macro-F1; worst-room improved from `0.8477` to `0.8788`), **Platt calibration** (`ECE 0.0398 -> 0.0200`), **Distribution shift mitigation** (`rainfall_raw KS 0.597 -> rainfall_delta_5m 0.021`), **Global feature importance**, and why **HMM smoothing** was rejected after empirical evaluation.

## 3. Likely Judge Questions & Evidence-Backed Answers
- **"Why didn't you replace the classifier with the two-stage model or HMM?"**
  - Chronological CV proved `TwoStage-*` degraded on Dec 9 (`0.8806–0.9042` vs `0.9257`) due to inner-OOF `M_env` December drift, and HMM double-smoothed transitions already captured by `features_v2` (`381 -> 443` transition errors). Keeping `Single-RF-v2` primary + `M_env` parallel for contradiction detection achieves both peak Macro-F1 (`0.9321` pooled OOF) and non-circular waste detection.
- **"Is `submission.csv` affected if the server uses candidate artifacts?"**
  - Production `artifacts/model.joblib` and `submission.csv` remain preserved until explicit promotion; candidate submission `artifacts/candidates/checkpoint1/submission_candidate.csv` is generated and validated independently (`12,960` rows, zero leaks).
