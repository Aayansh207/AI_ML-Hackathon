from contextlib import closing
from functools import lru_cache
import csv
import io
import json
import os
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from energy.features import ROOT, fingerprint, load, predict
from energy.features_v2 import features_v2
from energy.policy import (
    DEFAULT_EMISSION_FACTOR,
    DEFAULT_TARIFF_SGD,
    Settings,
    cost_and_carbon,
    replay,
    summary,
)

ART = ROOT / 'artifacts'
CAND_DIR = ART / 'candidates' / 'checkpoint1'
OPS_DB = ART / 'ops.sqlite'

FULL_V2_KW = dict(
    include_physical=True,
    include_night=True,
    include_temporal=True,
    include_circuits=True,
    include_illuminance=True,
    drop_rainfall_raw=True,
)
ENV_V2_KW = dict(
    include_physical=True,
    include_night=True,
    include_temporal=True,
    include_circuits=False,
    include_illuminance=False,
    drop_rainfall_raw=True,
)

app = FastAPI(title='Stillroom — Empty Room Energy Detection', version='2.0.0')


def _use_candidate() -> bool:
    return (
        os.getenv('STILLROOM_MODE', 'candidate') != 'baseline'
        and (CAND_DIR / 'candidate_replay.sqlite').exists()
        and (CAND_DIR / 'candidate_bundle.joblib').exists()
    )


def _db_path() -> Path:
    return (CAND_DIR / 'candidate_replay.sqlite') if _use_candidate() else (ART / 'replay.sqlite')


def _ensure_ops_db():
    OPS_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(OPS_DB)) as db:
        db.execute(
            '''CREATE TABLE IF NOT EXISTS acknowledgements (
                incident_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                notes TEXT,
                updated_at TEXT NOT NULL
            )'''
        )
        db.commit()


def _get_acks() -> dict[str, dict]:
    if not OPS_DB.exists():
        return {}
    _ensure_ops_db()
    with closing(sqlite3.connect(OPS_DB)) as db:
        rows = db.execute('SELECT incident_id, status, notes, updated_at FROM acknowledgements').fetchall()
    return {
        r[0]: {'incident_id': r[0], 'status': r[1], 'notes': r[2] or '', 'updated_at': r[3]}
        for r in rows
    }


@lru_cache
def metadata():
    p = (CAND_DIR / 'candidate_model.json') if _use_candidate() else (ART / 'model.json')
    return json.loads(p.read_text())


@lru_cache
def baselines():
    p = (CAND_DIR / 'candidate_standby.json') if _use_candidate() else (ART / 'standby.json')
    return json.loads(p.read_text())


@lru_cache
def readings():
    with closing(sqlite3.connect(f'file:{_db_path()}?mode=ro', uri=True)) as db:
        data = [json.loads(x[0]) for x in db.execute('SELECT payload FROM readings ORDER BY room_id,timestamp')]
    d = pd.DataFrame(data)
    d['timestamp'] = pd.to_datetime(d.timestamp)
    return d


def room_check(room):
    if room not in set(readings().room_id):
        raise HTTPException(404, 'Unknown room ID')


def time_value(value):
    try:
        t = pd.Timestamp(value)
        if t.tzinfo is None:
            raise ValueError('Timezone required')
        return t.tz_convert('Asia/Singapore')
    except Exception:
        raise HTTPException(422, 'Use an ISO 8601 timestamp with timezone')


def bounds(start, end):
    a = time_value(start)
    b = time_value(end)
    if a >= b:
        raise HTTPException(422, 'start must precede end')
    if (b - a) > pd.Timedelta(days=7):
        raise HTTPException(422, 'Replay range cannot exceed 7 days')
    if b < readings().timestamp.min() or a > readings().timestamp.max():
        raise HTTPException(422, 'Range outside frozen replay')
    return a, b


@lru_cache
def default_replay():
    return replay(readings(), baselines(), Settings(**metadata()['policy']))


def clean(value):
    return json.loads(json.dumps(value, default=str, allow_nan=False))


@app.get('/health')
@app.get('/api/health')
def health():
    try:
        r = readings()
        _ensure_ops_db()
        return {
            'ready': len(r) > 0,
            'replay_available': len(r) > 0,
            'replay_rows': len(r),
            'replay_sqlite_readonly': True,
            'ops_sqlite_writable': OPS_DB.exists(),
            'mode': 'candidate' if _use_candidate() else 'baseline',
            'model_version': metadata()['version'],
            'selected_model': metadata().get('selected_model', 'B1-current'),
            'timestamp_coverage': [r.timestamp.min().isoformat(), r.timestamp.max().isoformat()],
            'source': 'frozen read-only replay SQLite + separate writable ops SQLite; no training at startup',
        }
    except Exception as e:
        raise HTTPException(503, str(e))


@app.get('/api/model')
def get_model():
    return metadata()


@app.get('/api/evaluation')
def evaluation():
    p = ART / 'evaluation.json'
    return json.loads(p.read_text()) if p.exists() else {'bootstrap': metadata()['metrics']}


def _read_json_if(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


@app.get('/api/model/health')
def model_health():
    r = readings()
    p_env_disagree = None
    if 'p_env' in r.columns:
        valid_env = r['p_env'].notna() & r['probability'].notna()
        sub = r.loc[valid_env]
        env_empty_full_occ = int(((sub['p_env'] < 0.05) & (sub['prediction'] == 1)).sum())
        env_occ_full_empty = int(((sub['p_env'] >= 0.5) & (sub['prediction'] == 0)).sum())
        p_env_disagree = {
            'evaluated_rows': int(len(sub)),
            'env_empty_but_primary_occupied': env_empty_full_occ,
            'env_occupied_but_primary_empty': env_occ_full_empty,
            'overall_binary_agreement': float(((sub['p_env'] >= 0.5).astype(int) == sub['prediction']).mean()) if len(sub) else None,
        }
    ledger = _read_json_if(ART / 'experiment_ledger.json')
    drift = _read_json_if(ART / 'drift_report.json')
    cal = _read_json_if(ART / 'calibration_report.json')
    hmm = _read_json_if(ART / 'hmm_results.json')
    return {
        'model_version': metadata()['version'],
        'selected_model': metadata().get('selected_model'),
        'env_model': metadata().get('env_model'),
        'heldout_metrics': metadata().get('metrics'),
        'p_env_vs_primary_disagreement': p_env_disagree,
        'experiment_ledger': ledger,
        'drift_report': drift,
        'calibration_report': cal,
        'hmm_results': hmm,
    }


@lru_cache
def inference_bundle():
    p = (CAND_DIR / 'candidate_bundle.joblib') if _use_candidate() else (ART / 'model.joblib')
    return joblib.load(p)


@lru_cache
def dataset_train():
    return load('train')


def room_history_at(room_id: int, t: pd.Timestamp):
    d = dataset_train()
    return d[(d.room_id == room_id) & (d.timestamp <= t)]


@lru_cache
def explainability_data():
    p = (CAND_DIR / 'candidate_explainability.json') if _use_candidate() else (ART / 'explainability.json')
    return json.loads(p.read_text()) if p.exists() else {}


@app.get('/api/explain')
def get_explain():
    data = explainability_data()
    if not data:
        raise HTTPException(404, 'Explainability data not generated')
    return {k: v for k, v in data.items() if k != 'room_reference_medians'}


@app.get('/api/explain/{record_id}')
def explain_record(record_id: str):
    source = readings()
    match = source[source.id == record_id]
    if match.empty:
        raise HTTPException(404, 'Unknown replay source ID')
    rec_row = match.iloc[0]
    room_id = int(rec_row.room_id)
    t = rec_row.timestamp
    data = explainability_data()
    medians = data.get('room_reference_medians', {}).get(str(room_id), {})
    bundle = inference_bundle()
    history = room_history_at(room_id, t)
    positions = [i for i, k in enumerate(history.id) if k == record_id]
    if not positions:
        raise HTTPException(404, 'Source row unavailable')
    pos = positions[0]

    env_explanation = None
    night_comparison = {}

    if _use_candidate():
        cols = bundle['primary_columns']
        x_hist = features_v2(history, **FULL_V2_KW)[cols]
        x_row = x_hist.iloc[[pos]]
        p_raw = float(bundle['primary_model'].predict_proba(x_row)[0, 1])
        logit_raw = float(np.log(np.clip(p_raw, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(p_raw, 1e-5, 1.0 - 1e-5))))
        base_prob = float(bundle['platt_calibrator'].predict_proba([[logit_raw]])[0, 1])

        perturbed = pd.concat([x_row] * len(cols), ignore_index=True)
        for idx, c in enumerate(cols):
            if c in medians and medians[c] is not None:
                perturbed.iloc[idx, idx] = medians[c]
        alt_raw = bundle['primary_model'].predict_proba(perturbed)[:, 1]
        alt_logits = np.log(np.clip(alt_raw, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(alt_raw, 1e-5, 1e-5)))
        alt_probs = bundle['platt_calibrator'].predict_proba(alt_logits.reshape(-1, 1))[:, 1]

        # Separate M_env-CatBoost native TreeSHAP explanation
        from catboost import Pool
        env_cols = bundle['env_columns']
        x_env_row = features_v2(history, **ENV_V2_KW)[env_cols].iloc[[pos]]
        p_env = float(bundle['env_model'].predict_proba(x_env_row)[0, 1])
        shap_arr = np.asarray(bundle['env_model'].get_feature_importance(Pool(x_env_row), type='ShapValues'))[0]
        env_drivers = sorted(
            [
                {
                    'feature': c,
                    'observed': None if pd.isna(x_env_row.iloc[0][c]) else float(x_env_row.iloc[0][c]),
                    'shap_log_odds': float(shap_arr[j]),
                    'direction': 'occupied' if shap_arr[j] > 0 else 'empty',
                }
                for j, c in enumerate(env_cols)
                if abs(shap_arr[j]) >= 1e-3
            ],
            key=lambda r: abs(r['shap_log_odds']),
            reverse=True,
        )[:6]
        env_explanation = {
            'model': 'M_env-CatBoost (no circuits/illuminance)',
            'p_env': p_env,
            'bias_log_odds': float(shap_arr[-1]),
            'method': 'Native CatBoost TreeSHAP (log-odds space; separate from primary model)',
            'top_drivers': env_drivers,
        }

        for k in ('co2_above_night', 'sound_above_night', 'wifi_above_night', 'lighting_energy_above_night', 'night_baseline_count', 'night_baseline_age_days'):
            if k in x_row.columns:
                val = x_row.iloc[0][k]
                night_comparison[k] = None if pd.isna(val) else float(val)
    else:
        cols = bundle['columns']
        x_row = features(history, bundle['temporal'], bundle.get('ablate', False))[cols].iloc[[pos]]
        base_prob = float(bundle['model'].predict_proba(x_row)[0, 1])
        p_raw = base_prob
        perturbed = pd.concat([x_row] * len(cols), ignore_index=True)
        for idx, c in enumerate(cols):
            if c in medians and medians[c] is not None:
                perturbed.iloc[idx, idx] = medians[c]
        alt_probs = bundle['model'].predict_proba(perturbed)[:, 1]

    drivers = []
    for c, alt in zip(cols, alt_probs):
        obs = x_row.iloc[0][c]
        ref = medians.get(c)
        delta = base_prob - float(alt)
        if abs(delta) >= 1e-4:
            drivers.append(
                {
                    'feature': c,
                    'observed': None if pd.isna(obs) else float(obs),
                    'room_median': ref,
                    'delta_occupied_prob': delta,
                    'direction': 'occupied' if delta > 0 else 'empty',
                }
            )
    drivers.sort(key=lambda r: abs(r['delta_occupied_prob']), reverse=True)

    rows_replayed, _ = default_replay()
    replayed_row = next((r for r in rows_replayed if r['id'] == record_id), {})
    pred_label = int(base_prob >= metadata().get('threshold', 0.5))
    top_names = ', '.join(d['feature'].replace('_', ' ') for d in drivers[:3]) or 'baseline priors'
    plain_english = (
        f"Room {room_id} is classified as {'Occupied' if pred_label else 'Empty'} "
        f"(calibrated P(occupied)={base_prob:.1%}). Top primary sensitivity drivers: {top_names}. "
        + (
            f"Independent environmental model estimates P_env(occupied)={env_explanation['p_env']:.1%}. "
            if env_explanation
            else ''
        )
        + (
            f"Policy status: {replayed_row.get('safety_status', 'UNKNOWN')} "
            f"({replayed_row.get('suppression_reason') or 'advisory inspection eligible'})."
        )
    )

    return {
        'id': record_id,
        'room_id': room_id,
        'timestamp': t.isoformat(),
        'probability': base_prob,
        'probability_raw': p_raw,
        'prediction': pred_label,
        'method': 'Single-feature room-median perturbation on trained primary pipeline; reflects model sensitivity, not causation.',
        'global_importance': data.get('global_importance', [])[:8],
        'top_drivers': drivers[:8],
        'primary_drivers': drivers[:8],
        'environmental_explanation': env_explanation,
        'nighttime_baseline_comparison': night_comparison,
        'plain_english': plain_english,
        'advisory_checklist': {
            'sensors_ok': replayed_row.get('sensors_ok'),
            'circuits_metered': replayed_row.get('circuits_metered'),
            'coverage_status': replayed_row.get('coverage_status'),
            'vacancy_minutes': replayed_row.get('vacancy_minutes'),
            'safety_status': replayed_row.get('safety_status'),
            'forgotten_light_contradiction': replayed_row.get('forgotten_light_contradiction'),
        },
    }


@app.get('/api/predictions/{record_id}')
def recheck_prediction(record_id: str):
    # Optional inspectable inference proof. Charts continue to use frozen history.
    source = readings()
    match = source[source.id == record_id]
    if match.empty:
        raise HTTPException(404, 'Unknown replay source ID')
    if fingerprint() != metadata()['dataset_fingerprint']:
        raise HTTPException(409, 'Dataset fingerprint changed; rebuild artifacts')
    t = match.iloc[0].timestamp
    room_id = int(match.iloc[0].room_id)
    history = room_history_at(room_id, t)
    positions = [i for i, k in enumerate(history.id) if k == record_id]
    if not positions:
        raise HTTPException(404, 'Source row unavailable')
    i = positions[0]
    bundle = inference_bundle()
    if _use_candidate():
        x_hist = features_v2(history, **FULL_V2_KW)[bundle['primary_columns']]
        p_raw = float(bundle['primary_model'].predict_proba(x_hist.iloc[[i]])[0, 1])
        logit_raw = float(np.log(np.clip(p_raw, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(p_raw, 1e-5, 1.0 - 1e-5))))
        prob = float(bundle['platt_calibrator'].predict_proba([[logit_raw]])[0, 1])
        pred = int(prob >= bundle.get('threshold', 0.5))
    else:
        p, labels = predict(bundle, history)
        prob = float(p[i])
        pred = int(labels[i])
    return {
        'id': record_id,
        'timestamp': t.isoformat(),
        'probability': prob,
        'prediction': pred,
        'model_version': metadata()['version'],
        'feature_schema': metadata()['feature_schema'],
        'matches_frozen_probability': abs(prob - float(match.iloc[0].probability)) < 1e-12,
        'training': False,
    }


@app.get('/api/cases')
def cases():
    p = ART / 'demo-cases.json'
    return json.loads(p.read_text()) if p.exists() else {}


@app.get('/api/overview')
def overview(at: str | None = None):
    clock = time_value(at) if at else readings().timestamp.max()
    if clock < readings().timestamp.min() or clock > readings().timestamp.max() + pd.Timedelta(minutes=5):
        raise HTTPException(422, 'Time outside frozen replay')
    rows, incidents = default_replay()
    acks = _get_acks()
    past = [r for r in rows if pd.Timestamp(r['timestamp']) <= clock]
    rooms = []
    for room in sorted(readings().room_id.unique()):
        subset = [r for r in past if r['room_id'] == room]
        if not subset:
            rooms.append({'room_id': int(room), 'fresh': False, 'status': 'no data'})
            continue
        r = dict(subset[-1])
        age = (clock - pd.Timestamp(r['timestamp'])).total_seconds() / 60
        r['age_minutes'] = age
        r['fresh'] = age <= 5
        if not r['fresh']:
            r.update({'action': False, 'incident_id': None, 'suppression_reason': 'stale readings'})
        rooms.append(r)
    # Clip incidents and totals to clock; never expose future accumulated energy.
    active = []
    for i in incidents:
        if any(r['incident_id'] == i['id'] and r['fresh'] and r['action'] for r in rooms):
            clone = dict(i)
            covered = [r for r in past if r['incident_id'] == i['id']]
            clone['excess_kwh'] = sum(r['excess_kwh'] or 0 for r in covered)
            clone['end'] = covered[-1]['timestamp']
            clone['acknowledgement'] = acks.get(i['id'])
            active.append(clone)
    active.sort(key=lambda i: i['excess_kwh'], reverse=True)
    est_excess = sum(r['excess_kwh'] or 0 for r in past if r['action'])
    cc = cost_and_carbon(est_excess)
    return {
        'at': clock.isoformat(),
        'rooms': rooms,
        'open_incidents': active,
        'acknowledgements': acks,
        'totals': {
            'recorded_kwh': sum(r['load_kwh'] or 0 for r in past if r['interval_valid'] and r['load_kwh'] is not None),
            'estimated_excess_kwh': est_excess,
            'estimated_cost_sgd': cc['estimated_cost_sgd'],
            'estimated_co2_kg': cc['estimated_co2_kg'],
            'official_predicted_waste_kwh': sum(r['official_waste_kwh'] for r in past),
            'contradiction_incidents': sum(1 for i in active if i.get('forgotten_light_contradiction')),
            'measured_savings_kwh': None,
        },
        'units': {'load_kwh': 'kWh / five-minute interval', 'probability': 'P(occupied)'},
        'cost_carbon_sources': cc['sources'],
        'model_version': metadata()['version'],
    }


@app.get('/api/rooms/{room}/timeline')
def timeline(room: int, start: str, end: str):
    room_check(room)
    a, b = bounds(start, end)
    rows, inc = default_replay()
    acks = _get_acks()
    chosen = [r for r in rows if r['room_id'] == room and a <= pd.Timestamp(r['timestamp']) < b]
    room_inc = []
    for i in inc:
        if i['room_id'] == room and pd.Timestamp(i['start']) < b and pd.Timestamp(i['end']) >= a:
            room_inc.append({**i, 'acknowledgement': acks.get(i['id'])})
    return {
        'room_id': room,
        'rows': chosen,
        'incidents': room_inc,
        'standby': baselines()[str(room)],
        'model_version': metadata()['version'],
        'units': {
            'energy': 'kWh / five-minute interval',
            'derived_power': 'kW = interval kWh × 12',
            'indoor_co2': 'ppm',
            'sound_pressure_level': 'dB(A)',
            'wifi_connected_devices': 'count',
            'fcu_fan_energy': 'kWh / 5-min (electrical; Rooms 1–2)',
            'ahu_fan_energy': 'kWh / 5-min (electrical; Rooms 3–5)',
            'chilled_water_energy': 'kWh-thermal / 5-min (cooling; excluded from electrical savings)',
        },
    }


# Static incident routes MUST precede /api/incidents/{incident_id}
@app.get('/api/incidents/acknowledgements')
def list_acknowledgements():
    return {'acknowledgements': _get_acks()}


@app.get('/api/incidents/export.csv')
def export_incidents_csv(
    tariff_sgd: float = DEFAULT_TARIFF_SGD,
    emission_factor: float = DEFAULT_EMISSION_FACTOR,
):
    _, inc = default_replay()
    acks = _get_acks()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            'incident_id',
            'room_id',
            'start',
            'end',
            'incident_type',
            'safety_status',
            'excess_kwh',
            'estimated_cost_sgd',
            'estimated_co2_kg',
            'lighting_excess_kwh',
            'ceiling_fan_excess_kwh',
            'plug_load_excess_kwh',
            'occupied_intervals',
            'ack_status',
            'ack_notes',
            'ack_updated_at',
            'recommendation',
        ]
    )
    for i in inc:
        cc = cost_and_carbon(i['excess_kwh'], tariff_sgd, emission_factor)
        ack = acks.get(i['id'], {})
        comp = i.get('components', {})
        writer.writerow(
            [
                i['id'],
                i['room_id'],
                i['start'],
                i['end'],
                i.get('incident_type', 'PERSISTENT_VACANT_LOAD'),
                i.get('safety_status', 'ADVISORY_ELIGIBLE'),
                round(i['excess_kwh'], 6),
                round(cc['estimated_cost_sgd'], 4),
                round(cc['estimated_co2_kg'], 4),
                round(comp.get('lighting_energy', {}).get('excess_kwh', 0.0), 6),
                round(comp.get('ceiling_fan_energy', {}).get('excess_kwh', 0.0), 6),
                round(comp.get('plug_load_energy', {}).get('excess_kwh', 0.0), 6),
                i.get('occupied_intervals', 0),
                ack.get('status', 'unacknowledged'),
                ack.get('notes', ''),
                ack.get('updated_at', ''),
                'Advisory inspection only; thermal chilled water excluded; no automatic switching.',
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename="stillroom_incidents_workorders.csv"'},
    )


class AcknowledgeRequest(BaseModel):
    status: str
    notes: str = ''


@app.post('/api/incidents/{incident_id}/acknowledge')
def acknowledge_incident(incident_id: str, req: AcknowledgeRequest):
    allowed = {'verified_waste', 'false_alarm', 'scheduled_maintenance'}
    if req.status not in allowed:
        raise HTTPException(422, f'status must be one of {sorted(allowed)}')
    _, inc = default_replay()
    if not any(i['id'] == incident_id for i in inc):
        raise HTTPException(404, 'Unknown incident')
    _ensure_ops_db()
    updated_at = pd.Timestamp.now(tz='Asia/Singapore').isoformat()
    with closing(sqlite3.connect(OPS_DB)) as db:
        db.execute(
            'INSERT INTO acknowledgements (incident_id, status, notes, updated_at) VALUES (?,?,?,?) '
            'ON CONFLICT(incident_id) DO UPDATE SET status=excluded.status, notes=excluded.notes, updated_at=excluded.updated_at',
            (incident_id, req.status, req.notes.strip(), updated_at),
        )
        db.commit()
    return {'incident_id': incident_id, 'status': req.status, 'notes': req.notes.strip(), 'updated_at': updated_at}


@app.get('/api/incidents/{incident_id}')
def incident(incident_id: str):
    rows, inc = default_replay()
    item = next((i for i in inc if i['id'] == incident_id), None)
    if item is None:
        raise HTTPException(404, 'Unknown incident')
    acks = _get_acks()
    cc = cost_and_carbon(item['excess_kwh'])
    return {
        **item,
        'acknowledgement': acks.get(incident_id),
        'estimated_cost_sgd': cc['estimated_cost_sgd'],
        'estimated_co2_kg': cc['estimated_co2_kg'],
        'cost_carbon_sources': cc['sources'],
        'evidence': [r for r in rows if r['incident_id'] == incident_id],
        'calculation': f"For valid five-minute slots, each circuit contributes E−standby only when E>{item['policy'].get('standby_multiplier', 1.5):g}×standby. Sum those circuit contributions after vacancy and load persistence (or FORGOTTEN_LIGHT_CONTRADICTION). Thermal chilled water is excluded.",
        'recommendation': 'Inspect the metered lighting, ceiling-fan and plug-load circuits; no automatic switching.',
        'model_version': metadata()['version'],
        'measured_savings_kwh': None,
    }


class Simulation(BaseModel):
    room_id: int | None = None
    start: str
    end: str
    vacancy_minutes: int = 15
    confidence: float = Field(0.9, ge=0.5, le=0.999)
    load_minutes: int = 10
    standby_multiplier: float = Field(1.5, ge=1.0, le=5.0)
    tariff_sgd: float = Field(DEFAULT_TARIFF_SGD, ge=0.0, le=2.0)
    emission_factor: float = Field(DEFAULT_EMISSION_FACTOR, ge=0.0, le=2.0)
    env_prob_threshold: float = Field(0.05, ge=0.01, le=0.5)


@app.post('/api/simulations')
def simulate(req: Simulation):
    if req.room_id is not None:
        room_check(req.room_id)
    a, b = bounds(req.start, req.end)
    try:
        settings = Settings(
            vacancy_minutes=req.vacancy_minutes,
            confidence=req.confidence,
            load_minutes=req.load_minutes,
            standby_multiplier=req.standby_multiplier,
            env_vacancy_minutes=30,
            env_prob_threshold=req.env_prob_threshold,
        )
    except ValueError as e:
        raise HTTPException(422, str(e))
    d = readings()
    if req.room_id is not None:
        d = d[d.room_id == req.room_id]

    def compute(s):
        rows, inc = replay(d[d.timestamp < b], baselines(), s)
        rows = [r for r in rows if pd.Timestamp(r['timestamp']) >= a]
        clipped = []
        for i in inc:
            covered = [r for r in rows if r['incident_id'] == i['id']]
            if covered:
                clipped.append(
                    {
                        **i,
                        'excess_kwh': sum(r['excess_kwh'] or 0 for r in covered),
                        'intervals': len(covered),
                        'occupied_intervals': sum(r.get('actual') == 1 for r in covered),
                    }
                )
        return summary(rows, clipped, tariff_sgd=req.tariff_sgd, emission_factor=req.emission_factor)

    current = compute(Settings(**metadata()['policy']))
    proposed = compute(settings)
    naive = compute(Settings(0, 0.5, 0, standby_multiplier=req.standby_multiplier))
    return {
        'current': current,
        'proposed': proposed,
        'naive': naive,
        'changes': {
            k: proposed[k] - current[k]
            for k in ['incidents', 'estimated_excess_kwh', 'estimated_cost_sgd', 'estimated_co2_kg', 'occupied_action_intervals']
        },
        'settings': req.model_dump(),
        'model_version': metadata()['version'],
        'units': 'kWh / SGD / kg CO2e; advisory historical simulation only; ground-truth disruption available only in historical evaluation',
    }


# Serve locally bundled frontend. API comes first to preserve explicit API errors.
DIST = ROOT / 'frontend' / 'dist'
if DIST.exists():
    app.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')

    @app.get('/')
    def index():
        return FileResponse(DIST / 'index.html')

    @app.get('/recovery.json')
    def recovery():
        p = (CAND_DIR / 'candidate_replay.json') if _use_candidate() else (ART / 'replay.json')
        return FileResponse(p)
