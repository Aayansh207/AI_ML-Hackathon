import React, { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Building2,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Download,
  ExternalLink,
  FlaskConical,
  Info,
  Layers,
  Leaf,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Zap,
} from 'lucide-react';
import './style.css';

type HvacInfo = {
  fcu_fan_energy: number | null;
  ahu_fan_energy: number | null;
  chilled_water_energy: number | null;
};

type Row = {
  id: string;
  room_id: number;
  room_type: string;
  timestamp: string;
  probability: number;
  probability_raw?: number;
  p_env?: number | null;
  prediction: number;
  actual: number | null;
  indoor_co2: number | null;
  sound_pressure_level: number | null;
  wifi_connected_devices: number | null;
  lighting_energy: number | null;
  ceiling_fan_energy: number | null;
  plug_load_energy: number | null;
  load_kwh: number | null;
  standby_kwh: number | null;
  excess_kwh: number | null;
  action: boolean;
  suppression_reason: string | null;
  safety_status?: string;
  forgotten_light_contradiction?: boolean;
  incident_type?: string | null;
  incident_id: string | null;
  interval_valid: boolean;
  fresh?: boolean;
  vacancy_minutes: number;
  model_version?: string;
  circuits_metered?: number;
  coverage_status?: 'complete' | 'partial' | 'missing';
  sensors_ok?: boolean;
  hvac?: HvacInfo;
};

type Ack = {
  incident_id: string;
  status: string;
  notes: string;
  updated_at: string;
};

type Incident = {
  id: string;
  room_id: number;
  start: string;
  end: string;
  evidence_start: string;
  excess_kwh: number;
  observed_kwh: number;
  baseline_kwh: number;
  estimated_cost_sgd?: number;
  estimated_co2_kg?: number;
  occupied_intervals: number;
  intervals: number;
  reason: string;
  end_reason: string;
  incident_type?: string;
  safety_status?: string;
  forgotten_light_contradiction?: boolean;
  acknowledgement?: Ack | null;
  components: Record<string, { observed_kwh: number; baseline_kwh: number; excess_kwh: number }>;
  calculation?: string;
};

type Model = {
  version: string;
  deployment_version: string;
  selected_model?: string;
  env_model?: string;
  evaluation_start: string;
  evaluation_end: string;
  metrics: any;
  baseline_metrics?: any;
  experiments?: Record<string, number>;
  fold_range?: Record<string, number[]>;
  dataset_fingerprint: string;
  policy: {
    vacancy_minutes: number;
    confidence: number;
    load_minutes: number;
    standby_multiplier?: number;
    env_prob_threshold?: number;
  };
  available_dates: string[];
  threshold: number;
  benchmark?: any;
};

type Overview = {
  at: string;
  rooms: Row[];
  open_incidents: Incident[];
  acknowledgements?: Record<string, Ack>;
  totals: {
    recorded_kwh: number;
    estimated_excess_kwh: number;
    estimated_cost_sgd?: number;
    estimated_co2_kg?: number;
    official_predicted_waste_kwh: number;
    contradiction_incidents?: number;
  };
  model_version: string;
};

type ExplainGlobal = {
  method: string;
  caveat: string;
  global_importance: { feature: string; group: string; importance_mean: number; importance_std: number }[];
  env_global_shap?: { feature: string; mean_abs_shap: number }[];
};

type ExplainLocal = {
  id: string;
  probability: number;
  probability_raw?: number;
  prediction: number;
  method: string;
  plain_english?: string;
  top_drivers: {
    feature: string;
    observed: number | null;
    room_median: number | null;
    delta_occupied_prob: number;
    direction: 'occupied' | 'empty';
  }[];
  environmental_explanation?: {
    model: string;
    p_env: number;
    method: string;
    top_drivers: { feature: string; observed: number | null; shap_log_odds: number; direction: 'occupied' | 'empty' }[];
  } | null;
  nighttime_baseline_comparison?: Record<string, number | null>;
  advisory_checklist?: {
    sensors_ok?: boolean;
    circuits_metered?: number;
    coverage_status?: string;
    vacancy_minutes?: number;
    safety_status?: string;
    forgotten_light_contradiction?: boolean;
  };
};

const fmt = (v: number | null | undefined, n = 2) =>
  v == null ? '—' : v.toLocaleString('en-US', { maximumFractionDigits: n, minimumFractionDigits: n });

const time = (s: string) =>
  new Date(s).toLocaleTimeString('en-GB', { timeZone: 'Asia/Singapore', hour: '2-digit', minute: '2-digit' });

const slotOf = (s: string) => {
  const [h, m] = time(s).split(':').map(Number);
  return h * 12 + Math.floor(m / 5);
};

const dateLabel = (s: string) =>
  new Date(s + 'T00:00:00+08:00').toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    timeZone: 'Asia/Singapore',
  });

async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(
    path,
    body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined
  );
  if (!r.ok) {
    const e = await r.json().catch(() => ({ detail: r.statusText }));
    throw Error(e.detail || 'API unavailable');
  }
  return r.json();
}

function Metric({ label, value, unit, note }: { label: string; value: string; unit?: string; note: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <div>
        {value}
        <small>{unit}</small>
      </div>
      <p>{note}</p>
    </div>
  );
}

function Status({ r }: { r: Row }) {
  return (
    <span className={'status ' + (!r.fresh ? 'muted' : r.action ? 'alert' : r.prediction ? 'busy' : 'vacant')}>
      {!r.fresh
        ? '◷ Stale'
        : r.forgotten_light_contradiction
        ? '⚠ Light contradiction'
        : r.action
        ? '↗ Inspect'
        : r.prediction
        ? '● Occupied'
        : '○ Empty'}
    </span>
  );
}

function Plot({
  rows,
  cursor,
  onSelect,
  truth,
  kind,
  title,
  unit,
}: {
  rows: Row[];
  cursor: number;
  onSelect: (i: number) => void;
  truth: boolean;
  kind: 'power' | 'occupancy' | 'co2';
  title: string;
  unit: string;
}) {
  const W = 1000,
    H = kind === 'occupancy' ? 110 : 150,
    L = 54,
    R = 14,
    T = 15,
    B = 27,
    iw = W - L - R,
    ih = H - T - B;
  const val = (r: Row) =>
    kind === 'power' ? (r.load_kwh == null ? null : r.load_kwh * 12) : kind === 'co2' ? r.indoor_co2 : r.probability;
  const max = kind === 'occupancy' ? 1 : Math.max(kind === 'co2' ? 500 : 0.5, ...rows.map((r) => val(r) || 0)) * 1.12;
  const x = (slot: number) => L + (slot / 287) * iw;
  const y = (v: number) => T + ih - (v / max) * ih;

  function path(fn: (r: Row) => number | null) {
    let p = '',
      prev = -2;
    rows.forEach((r) => {
      const s = slotOf(r.timestamp),
        v = fn(r);
      if (v == null || !r.interval_valid) {
        prev = -2;
        return;
      }
      const cmd = s === prev + 1 ? 'L' : 'M';
      p += cmd + x(s).toFixed(2) + ',' + y(v).toFixed(2);
      prev = s;
    });
    return p;
  }

  return (
    <div className="plot">
      <div className="plot-heading">
        <b>{title}</b>
        <span>{unit}</span>
        <div className="legend">
          <i className={kind === 'power' ? 'ink' : 'mint'} />
          {kind === 'power' ? 'Observed' : kind === 'co2' ? 'CO₂' : 'P_full (calibrated)'}
          {kind === 'power' && (
            <>
              <i className="dashed" />
              Standby
            </>
          )}
          {kind === 'occupancy' && (
            <>
              <i className="envline" />
              P_env
            </>
          )}
          {kind === 'occupancy' && truth && (
            <>
              <i className="truth" />
              Actual
            </>
          )}
          <i className="amber" />
          Action interval
        </div>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={title + ' timeline. Use replay slider to inspect a timestamp.'}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          onSelect(Math.max(0, Math.min(287, Math.round((((e.clientX - rect.left) / rect.width) * W - L) / iw * 287))));
        }}
      >
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} y1={y(f * max)} x2={W - R} y2={y(f * max)} stroke="#e5e9e3" />
            <text x={L - 9} y={y(f * max) + 4} textAnchor="end">
              {fmt(f * max, kind === 'co2' ? 0 : 1)}
            </text>
          </g>
        ))}
        {rows.map((r) => {
          const s = slotOf(r.timestamp);
          return r.action ? (
            <rect key={r.id} x={x(s)} y={T} width={Math.max(3, iw / 288)} height={ih} fill="#f6bd5640" />
          ) : !r.interval_valid ? (
            <line key={r.id} x1={x(s)} x2={x(s)} y1={T} y2={T + ih} stroke="#9eaaa5" strokeDasharray="2 3" />
          ) : null;
        })}
        {kind === 'power' &&
          rows.map((r) => {
            if (!r.action || r.load_kwh == null || r.standby_kwh == null || r.load_kwh <= r.standby_kwh) return null;
            const s = slotOf(r.timestamp),
              yTop = y(r.load_kwh * 12),
              yBase = y(r.standby_kwh * 12);
            return (
              <rect
                key={'ex-' + r.id}
                x={x(s)}
                y={yTop}
                width={Math.max(3, iw / 288)}
                height={Math.max(1, yBase - yTop)}
                fill="#b77b3644"
              />
            );
          })}
        <path d={path(val)} fill="none" stroke={kind === 'power' ? '#243f3a' : '#168374'} strokeWidth={2} />
        {kind === 'power' && (
          <path d={path((r) => (r.standby_kwh == null ? null : r.standby_kwh * 12))} fill="none" stroke="#8c9a93" strokeWidth={1.5} strokeDasharray="5 4" />
        )}
        {kind === 'occupancy' && (
          <path d={path((r) => (r.p_env == null ? null : r.p_env))} fill="none" stroke="#4f6d8a" strokeWidth={1.5} strokeDasharray="3 3" />
        )}
        {kind === 'occupancy' && truth && (
          <path d={path((r) => r.actual)} fill="none" stroke="#a66a47" strokeWidth={1.5} strokeDasharray="4 3" />
        )}
        {[0, 6, 12, 18, 23].map((h) => (
          <text key={h} x={x(h * 12)} y={H - 4} textAnchor="middle">
            {String(h).padStart(2, '0')}:00
          </text>
        ))}
        <line x1={x(cursor)} x2={x(cursor)} y1={T} y2={T + ih} stroke="#b77b36" strokeWidth={1.5} />
      </svg>
    </div>
  );
}

function App() {
  const [view, setView] = useState<'overview' | 'room' | 'policy' | 'model'>('overview');
  const [model, setModel] = useState<Model>();
  const [day, setDay] = useState('');
  const [index, setIndex] = useState(144);
  const [room, setRoom] = useState(1);
  const [overview, setOverview] = useState<Overview>();
  const [rows, setRows] = useState<Row[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selected, setSelected] = useState<Incident>();
  const [truth, setTruth] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  // Policy simulator state
  const [vacancy, setVacancy] = useState(30);
  const [confidence, setConfidence] = useState(0.95);
  const [standbyMult, setStandbyMult] = useState(1.5);
  const [tariffSgd, setTariffSgd] = useState(0.3003);
  const [emissionFactor, setEmissionFactor] = useState(0.404);
  const [simulation, setSimulation] = useState<any>();
  const [simLoading, setSimLoading] = useState(false);

  const [cases, setCases] = useState<any>();
  const [refresh, setRefresh] = useState(0);
  const [explainGlobal, setExplainGlobal] = useState<ExplainGlobal>();
  const [explainLocal, setExplainLocal] = useState<ExplainLocal>();
  const [modelHealth, setModelHealth] = useState<any>();

  // Incident acknowledgement state
  const [ackStatus, setAckStatus] = useState<'verified_waste' | 'false_alarm' | 'scheduled_maintenance'>('verified_waste');
  const [ackNotes, setAckNotes] = useState('');
  const [ackSavedMsg, setAckSavedMsg] = useState('');

  const at = day ? `${day}T${String(Math.floor(index / 12)).padStart(2, '0')}:${String((index % 12) * 5).padStart(2, '0')}:00+08:00` : '';
  const start = day + 'T00:00:00+08:00',
    end = day + 'T23:59:59+08:00';
  const snapshot = overview?.at.startsWith(day + 'T') ? overview : undefined;
  const canAdvance = view !== 'overview' || (snapshot != null && new Date(snapshot.at).getTime() === new Date(at).getTime());
  const needsSnapshot = view === 'overview' || view === 'room';

  const reload = () => {
    setError('');
    setRefresh((n) => n + 1);
    api<Model>('/api/model')
      .then((m) => {
        setModel(m);
        setDay(m.available_dates[0]);
        setVacancy(m.policy.vacancy_minutes);
        setConfidence(m.policy.confidence);
        if (m.policy.standby_multiplier) setStandbyMult(m.policy.standby_multiplier);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
    api<any>('/api/cases')
      .then((c) => {
        setCases(c);
        if (c.incident) {
          setRoom(c.incident.room_id);
          const t = time(c.incident.start).split(':');
          setIndex(Math.min(287, +t[0] * 12 + +t[1] / 5 + 2));
        }
      })
      .catch(() => {});
    api<ExplainGlobal>('/api/explain').then(setExplainGlobal).catch(() => {});
    api<any>('/api/model/health').then(setModelHealth).catch(() => {});
  };

  useEffect(reload, []);

  useEffect(() => {
    if (!day || !needsSnapshot) return;
    let valid = true;
    api<Overview>('/api/overview?at=' + encodeURIComponent(at))
      .then((x) => {
        if (valid) setOverview(x);
      })
      .catch((e) => {
        if (!valid) return;
        setPlaying(false);
        setError(e.message);
      });
    return () => {
      valid = false;
    };
  }, [at, day, needsSnapshot, refresh]);

  useEffect(() => {
    if (!day) return;
    let valid = true;
    setLoading(true);
    api<{ rows: Row[]; incidents: Incident[] }>(
      `/api/rooms/${room}/timeline?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`
    )
      .then((d) => {
        if (valid) {
          setRows(d.rows);
          setIncidents(d.incidents);
        }
      })
      .catch((e) => setError(e.message))
      .finally(() => {
        if (valid) setLoading(false);
      });
    return () => {
      valid = false;
    };
  }, [room, day, refresh]);

  useEffect(() => {
    if (!playing) return;
    if (index >= 287) {
      setPlaying(false);
      return;
    }
    if (!canAdvance) return;
    const timer = setTimeout(() => setIndex((i) => Math.min(287, i + 1)), 250);
    return () => clearTimeout(timer);
  }, [playing, index, canAdvance]);

  useEffect(() => {
    if (view !== 'policy' || !day || !model) return;
    let valid = true;
    setSimLoading(true);
    const timer = setTimeout(
      () =>
        api<any>('/api/simulations', {
          room_id: room,
          start,
          end,
          vacancy_minutes: vacancy,
          confidence,
          load_minutes: model.policy.load_minutes,
          standby_multiplier: standbyMult,
          tariff_sgd: tariffSgd,
          emission_factor: emissionFactor,
        })
          .then((x) => {
            if (valid) setSimulation(x);
          })
          .catch((e) => setError(e.message))
          .finally(() => {
            if (valid) setSimLoading(false);
          }),
      180
    );
    return () => {
      valid = false;
      clearTimeout(timer);
    };
  }, [view, room, day, vacancy, confidence, standbyMult, tariffSgd, emissionFactor, model, refresh]);

  const openIncident = useCallback((id: string) => {
    setAckSavedMsg('');
    api<Incident>('/api/incidents/' + encodeURIComponent(id))
      .then((x) => {
        setSelected(x);
        setRoom(x.room_id);
        setView('room');
        if (x.acknowledgement) {
          setAckStatus(x.acknowledgement.status as any);
          setAckNotes(x.acknowledgement.notes || '');
        } else {
          setAckStatus('verified_waste');
          setAckNotes('');
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const submitAck = async () => {
    if (!selected) return;
    try {
      const res = await api<Ack>(`/api/incidents/${encodeURIComponent(selected.id)}/acknowledge`, {
        status: ackStatus,
        notes: ackNotes,
      });
      setSelected({ ...selected, acknowledgement: res });
      setAckSavedMsg('Saved to ops.sqlite');
      setRefresh((n) => n + 1);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const row = rows.find((r) => r.room_id === room && r.timestamp.slice(0, 10) === day && slotOf(r.timestamp) === index);
  const currentRoom = snapshot?.rooms.find((r) => r.room_id === room);

  useEffect(() => {
    if (view !== 'room' || !row || playing) {
      setExplainLocal(undefined);
      return;
    }
    let valid = true;
    const timer = setTimeout(
      () =>
        api<ExplainLocal>('/api/explain/' + encodeURIComponent(row.id))
          .then((x) => {
            if (valid) setExplainLocal(x);
          })
          .catch(() => {
            if (valid) setExplainLocal(undefined);
          }),
      120
    );
    return () => {
      valid = false;
      clearTimeout(timer);
    };
  }, [view, row?.id, playing]);

  const goCase = (kind: 'incident' | 'miss') => {
    const c = kind === 'incident' ? cases?.incident : cases?.miss?.[0];
    if (!c) return;
    setRoom(c.room_id);
    const s = kind === 'incident' ? c.start : c.timestamp;
    setDay(s.slice(0, 10));
    const local = new Date(s);
    const parts = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Asia/Singapore',
      hour: '2-digit',
      minute: '2-digit',
    })
      .format(local)
      .split(':');
    setIndex(+parts[0] * 12 + +parts[1] / 5);
    setTruth(kind === 'miss');
    setView('room');
    if (kind === 'incident') openIncident(c.id);
  };

  const ledgerExperiments = modelHealth?.experiment_ledger?.experiments || [];
  const calModels = modelHealth?.calibration_report?.models || {};
  const hmmMethods = modelHealth?.hmm_results?.methods || {};
  const driftReport = modelHealth?.drift_report;

  return (
    <div className="app">
      <aside>
        <a className="brand" href="/" aria-label="Stillroom home">
          <span>
            <Layers size={22} />
          </span>
          stillroom<span className="brand-dot">.</span>
        </a>
        <div className="workspace">
          <span className="square">
            <Building2 size={18} />
          </span>
          <div>
            SDE4 Building<small>ROBOD · Singapore</small>
          </div>
          <span className="live-dot" />
        </div>
        <div className="nav-caption">INVESTIGATION WORKSPACE</div>
        <nav>
          {(
            [
              ['overview', 'Building overview', Building2],
              ['room', 'Room investigation', Activity],
              ['policy', 'Policy comparison', SlidersHorizontal],
              ['model', 'Model & evidence', FlaskConical],
            ] as const
          ).map(([key, label, Icon]) => (
            <button key={key} className={view === key ? 'active' : ''} onClick={() => setView(key)}>
              <Icon size={18} />
              {label}
              {view === key && <span className="nav-point" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="advisory">
            <ShieldCheck size={20} />
            <b>Evidence before action</b>
            <p>Historical replay. Recommendations are advisory; savings are estimated, not measured.</p>
          </div>
          <span className="connection">
            <i />
            Local artifacts · no cloud required
          </span>
          <small>EMPTY ROOM ENERGY DETECTION</small>
        </div>
      </aside>

      <main>
        <header>
          <div className="breadcrumb">
            Workspace <ChevronRight size={13} />{' '}
            <b>
              {view === 'overview'
                ? 'Building overview'
                : view === 'room'
                ? 'Room investigation'
                : view === 'policy'
                ? 'Policy comparison'
                : 'Model & evidence'}
            </b>
          </div>
          <span className="pill">
            <span className="live-dot" />
            HELD-OUT REPLAY
          </span>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">
              {view === 'overview'
                ? 'LESS WASTE. MORE EVIDENCE.'
                : view === 'room'
                ? 'FOLLOW THE SIGNAL'
                : view === 'policy'
                ? 'TEST BEFORE YOU ACT'
                : 'REPRODUCIBLE BY DESIGN'}
            </div>
            <h1>
              {view === 'overview'
                ? 'An empty room shouldn’t cost energy.'
                : view === 'room'
                ? `Inside Room ${room}.`
                : view === 'policy'
                ? 'A safer rule. A visible trade-off.'
                : 'Every prediction has a paper trail.'}
            </h1>
            <p>
              {view === 'overview'
                ? 'Find the rooms worth a closer look. Inspect the evidence before taking action.'
                : view === 'room'
                ? 'Primary vs environmental evidence, metered circuits and HVAC diagnostics — aligned in time.'
                : view === 'policy'
                ? 'Replay the same held-out day. Vary vacancy, confidence, multiplier and Singapore tariff.'
                : 'Chronological validation, Platt calibration, drift analysis and non-causal explanations.'}
            </p>
          </div>
          <div className="day-select">
            <Clock3 size={16} />
            <select aria-label="Replay date" value={day} onChange={(e) => setDay(e.target.value)}>
              {model?.available_dates.map((d) => (
                <option key={d} value={d}>
                  {dateLabel(d)}
                </option>
              ))}
            </select>
            <small>SGT · UTC+08</small>
          </div>
        </section>

        {error && (
          <div className="error" role="alert">
            <AlertTriangle size={19} />
            <div>
              <b>Couldn’t load replay</b>
              <p>{error}. Start the local server, then retry.</p>
            </div>
            <button onClick={reload}>Retry</button>
          </div>
        )}
        {!model && !error && (
          <div className="empty" role="status">
            Loading frozen model and sensor readings…
          </div>
        )}

        {model && (
          <>
            <div className="replay">
              <button className="play" aria-label={playing ? 'Pause replay' : 'Play replay'} onClick={() => setPlaying(!playing)}>
                {playing ? <Pause size={17} /> : <Play size={17} />}
              </button>
              <div className="clock">
                <b>{time(at)}</b>
                <span>Singapore time</span>
              </div>
              <button className="icon-button" aria-label="Previous five minutes" onClick={() => setIndex(Math.max(0, index - 1))}>
                <ChevronLeft size={18} />
              </button>
              <div className="slider">
                <input
                  aria-label="Replay time in five-minute intervals"
                  type="range"
                  min="0"
                  max="287"
                  value={index}
                  onChange={(e) => {
                    setIndex(+e.target.value);
                    setPlaying(false);
                  }}
                />
                <div>
                  <span>00:00</span>
                  <span>06:00</span>
                  <span>12:00</span>
                  <span>18:00</span>
                  <span>23:55</span>
                </div>
              </div>
              <button className="icon-button" aria-label="Next five minutes" onClick={() => setIndex(Math.min(287, index + 1))}>
                <ChevronRight size={18} />
              </button>
              <span className="replay-note">
                One clock.
                <br />
                Every room.
              </span>
            </div>

            {view === 'overview' && (
              <>
                <div className="metrics">
                  <Metric
                    label="Estimated avoidable excess · so far"
                    value={fmt(snapshot?.totals.estimated_excess_kwh)}
                    unit="kWh"
                    note={`≈ S$${fmt(snapshot?.totals.estimated_cost_sgd, 2)} · ${fmt(snapshot?.totals.estimated_co2_kg, 2)} kg CO₂e (illustrative)`}
                  />
                  <Metric
                    label="Rooms to inspect now"
                    value={String(snapshot?.open_incidents.length ?? 0).padStart(2, '0')}
                    unit="/ 5"
                    note={
                      snapshot?.totals.contradiction_incidents
                        ? `${snapshot.totals.contradiction_incidents} forgotten-light contradiction(s)`
                        : 'Confident vacancy + sustained load'
                    }
                  />
                  <Metric
                    label="Recorded circuit consumption"
                    value={fmt(snapshot?.totals.recorded_kwh)}
                    unit="kWh"
                    note="Lighting + ceiling fans + plugs, day to clock"
                  />
                </div>

                <div className="section-title">
                  <div>
                    <h2>Five rooms. One clear priority.</h2>
                    <p>
                      {snapshot ? `Replay state at ${time(snapshot.at)}` : 'Replay state'} · predictions from frozen held-out replay ({model.selected_model || model.version})
                    </p>
                  </div>
                  <span className="subtle">5-minute sensor cadence</span>
                </div>

                {!snapshot && (
                  <div className="empty" role="status">
                    Loading room states at the replay clock…
                  </div>
                )}

                <div className="room-grid">
                  {snapshot?.rooms.map((r) => (
                    <button
                      key={r.room_id}
                      className={'room-card ' + (r.action ? 'needs-action' : '')}
                      onClick={() => {
                        setRoom(r.room_id);
                        setView('room');
                      }}
                    >
                      <div className="room-top">
                        <span className="room-icon">
                          <Building2 size={21} />
                        </span>
                        <Status r={r} />
                      </div>
                      <h3>Room {r.room_id}</h3>
                      <p>
                        {r.room_type || 'No readings'} · P(empty) {fmt((1 - r.probability) * 100, 0)}%
                      </p>
                      <div className="card-load">
                        <b>{fmt(r.load_kwh == null ? null : r.load_kwh * 12)}</b>
                        <span>kW equivalent*</span>
                      </div>
                      <div className="card-foot">
                        <span>
                          {r.fresh ? (
                            <>
                              <Check size={13} /> {r.sensors_ok === false ? 'Sensor missing' : `${r.circuits_metered ?? 3}/3 circuits`}
                            </>
                          ) : (
                            <>
                              <Clock3 size={13} /> Check freshness
                            </>
                          )}
                        </span>
                        <ArrowRight size={17} />
                      </div>
                    </button>
                  ))}
                </div>

                <div className="bottom-grid">
                  <section className="panel priority">
                    <div className="section-title compact">
                      <div>
                        <h2>Start here</h2>
                        <p>Open incidents ranked by estimated excess to this clock</p>
                      </div>
                      <span className="count">{snapshot?.open_incidents.length || 0}</span>
                    </div>
                    {snapshot?.open_incidents.length ? (
                      snapshot.open_incidents.map((i, n) => (
                        <button className="incident-row" key={i.id} onClick={() => openIncident(i.id)}>
                          <span className="rank">{String(n + 1).padStart(2, '0')}</span>
                          <div>
                            <b>
                              Room {i.room_id} · {i.forgotten_light_contradiction ? 'FORGOTTEN_LIGHT_CONTRADICTION' : 'vacant with load'}
                            </b>
                            <p>
                              {time(i.start)}–{time(i.end)} · {i.safety_status || 'ADVISORY_ELIGIBLE'}
                            </p>
                          </div>
                          <strong>
                            {fmt(i.excess_kwh)} <small>kWh</small>
                          </strong>
                          <ArrowRight size={17} />
                        </button>
                      ))
                    ) : (
                      <div className="empty">
                        <ShieldCheck size={26} />
                        <h3>No inspection suggested at this time.</h3>
                        <p>Move the replay clock or open an evaluated case.</p>
                      </div>
                    )}
                    <div className="action-row">
                      <button className="text-button" disabled={!cases?.incident} onClick={() => goCase('incident')}>
                        Open evaluated incident <ArrowRight size={15} />
                      </button>
                      <a className="text-button" href="/api/incidents/export.csv">
                        <Download size={14} /> Export work orders CSV
                      </a>
                    </div>
                  </section>

                  <section className="principle">
                    <Leaf size={27} />
                    <h2>
                      Empty doesn’t always
                      <br />
                      mean switch it off.
                    </h2>
                    <p>
                      We wait for persistent vacancy, cross-check independent environmental evidence (M_env) for forgotten lighting, and withhold action on partial coverage.
                    </p>
                    <button onClick={() => setView('policy')}>
                      Explore the policy <ArrowRight size={16} />
                    </button>
                  </section>
                </div>

                <p className="footnote">
                  * Interval electrical energy × 12 gives average-equivalent kW. Chilled-water thermal energy and HVAC fans are excluded from these three-circuit totals. Cost/CO₂ use SP Group Q4 2025 (S$0.3003/kWh) and EMA 2025 GEF (0.404 kg CO₂e/kWh); estimates are not measured savings.
                </p>
              </>
            )}

            {view === 'room' && (
              <>
                <div className="room-toolbar">
                  <div className="room-tabs" role="group" aria-label="Select room">
                    {[1, 2, 3, 4, 5].map((r) => (
                      <button className={r === room ? 'selected' : ''} key={r} onClick={() => setRoom(r)}>
                        Room {r}
                      </button>
                    ))}
                  </div>
                  <label className="toggle">
                    <input type="checkbox" checked={truth} onChange={(e) => setTruth(e.target.checked)} /> Show held-out ground truth
                  </label>
                </div>

                <div className="investigation-grid">
                  <section className="panel timeline-panel">
                    <div className="section-title compact">
                      <div>
                        <h2>{currentRoom?.room_type || 'Sensor investigation'}</h2>
                        <p>{dateLabel(day)} · three synchronized tracks · click a timeline to inspect</p>
                      </div>
                      {currentRoom && <Status r={currentRoom} />}
                    </div>
                    {loading ? (
                      <div className="empty">Loading room timeline…</div>
                    ) : !rows.length ? (
                      <div className="empty">No readings in this period. Select another replay date.</div>
                    ) : (
                      <>
                        <Plot rows={rows} cursor={index} onSelect={setIndex} truth={truth} kind="power" title="Circuit load vs standby" unit="kW equivalent" />
                        <Plot rows={rows} cursor={index} onSelect={setIndex} truth={truth} kind="occupancy" title="Occupancy evidence (Primary vs M_env)" unit="probability 0–1" />
                        <Plot rows={rows} cursor={index} onSelect={setIndex} truth={truth} kind="co2" title="Indoor CO₂" unit="ppm" />
                      </>
                    )}
                    <div className="chart-note">
                      <Info size={14} /> Amber bands: advisory action. Dotted vertical lines: first reading or gap. Dashed blue: independent M_env probability.
                    </div>
                  </section>

                  <section className="panel evidence">
                    <span className="eyebrow">AT THE REPLAY CURSOR</span>
                    <h2>{time(at)}</h2>
                    {row && (
                      <>
                        <div className="decision">
                          {row.action ? <Zap size={19} /> : <ShieldCheck size={19} />}
                          <div>
                            <b>
                              {row.safety_status || (row.action ? 'ADVISORY_ELIGIBLE' : 'SUPPRESSED')}
                            </b>
                            <p>{row.action ? 'Advisory inspection suggested — no auto-shutdown.' : row.suppression_reason}</p>
                          </div>
                        </div>

                        <dl>
                          <div>
                            <dt>Primary (Single-RF-v2)</dt>
                            <dd>{row.prediction ? 'Occupied' : 'Empty'} ({fmt((1 - row.probability) * 100, 1)}% empty)</dd>
                          </div>
                          {row.p_env != null && (
                            <div>
                              <dt>Environmental (M_env)</dt>
                              <dd>{fmt(row.p_env * 100, 1)}% occupied</dd>
                            </div>
                          )}
                          {truth && (
                            <div>
                              <dt>Actual occupancy</dt>
                              <dd>{row.actual == null ? 'Unlabeled' : row.actual ? 'Occupied' : 'Empty'}</dd>
                            </div>
                          )}
                          <div>
                            <dt>CO₂ / Wi-Fi / Sound</dt>
                            <dd>
                              {fmt(row.indoor_co2, 0)} ppm · {fmt(row.wifi_connected_devices, 0)} · {fmt(row.sound_pressure_level, 1)} dB
                            </dd>
                          </div>
                          <div>
                            <dt>Light / Fan / Plug</dt>
                            <dd>
                              {fmt(row.lighting_energy, 3)} / {fmt(row.ceiling_fan_energy, 3)} / {fmt(row.plug_load_energy, 3)} kWh
                            </dd>
                          </div>
                          <div>
                            <dt>Excess above standby</dt>
                            <dd>{fmt(row.excess_kwh, 4)} kWh</dd>
                          </div>
                          <div>
                            <dt>Sensor & circuit health</dt>
                            <dd>
                              {row.sensors_ok === false ? 'Missing sensor' : 'Sensors OK'} · {row.circuits_metered ?? 3}/3 ({row.coverage_status ?? 'complete'})
                            </dd>
                          </div>
                        </dl>

                        <div className="sub-panel">
                          <span className="eyebrow">HVAC DIAGNOSTICS · THERMAL EXCLUDED</span>
                          <dl>
                            <div>
                              <dt>{row.hvac?.fcu_fan_energy != null ? 'FCU fan (electrical)' : 'AHU fan (electrical)'}</dt>
                              <dd>{fmt(row.hvac?.fcu_fan_energy ?? row.hvac?.ahu_fan_energy, 4)} kWh</dd>
                            </div>
                            <div>
                              <dt>Chilled water (thermal)</dt>
                              <dd>{fmt(row.hvac?.chilled_water_energy, 4)} kWh-th</dd>
                            </div>
                          </dl>
                        </div>

                        <div className="sub-panel">
                          <span className="eyebrow">WHY THIS PREDICTION?</span>
                          {playing ? (
                            <p className="subtle">Pause replay to see the explanation for this reading.</p>
                          ) : explainLocal && explainLocal.id === row.id ? (
                            <>
                              {explainLocal.plain_english && <p className="subtle" style={{ marginTop: 6 }}>{explainLocal.plain_english}</p>}
                              <ul className="driver-list">
                                {explainLocal.top_drivers.slice(0, 4).map((d) => (
                                  <li key={d.feature}>
                                    <span>{d.feature.replaceAll('_', ' ')}</span>
                                    <b className={d.direction === 'occupied' ? 'pos' : 'neg'}>
                                      {d.delta_occupied_prob >= 0 ? '+' : ''}
                                      {fmt(d.delta_occupied_prob * 100, 1)}% {d.direction}
                                    </b>
                                  </li>
                                ))}
                              </ul>
                              {explainLocal.environmental_explanation && (
                                <div style={{ marginTop: 10 }}>
                                  <span className="eyebrow">M_ENV TREESHAP (LOG-ODDS)</span>
                                  <ul className="driver-list">
                                    {explainLocal.environmental_explanation.top_drivers.slice(0, 3).map((d) => (
                                      <li key={d.feature}>
                                        <span>{d.feature.replaceAll('_', ' ')}</span>
                                        <b className={d.direction === 'occupied' ? 'pos' : 'neg'}>
                                          {d.shap_log_odds >= 0 ? '+' : ''}
                                          {fmt(d.shap_log_odds, 2)}
                                        </b>
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                            </>
                          ) : (
                            <p className="subtle">Computing model sensitivity…</p>
                          )}
                        </div>

                        <div className="provenance">
                          <span>SOURCE ROW</span>
                          <code>{row.id}</code>
                          <span>FROZEN MODEL</span>
                          <code>{model.version}</code>
                        </div>

                        {row.incident_id && (
                          <button className="primary-button" onClick={() => openIncident(row.incident_id!)}>
                            Explain this incident <ArrowRight size={15} />
                          </button>
                        )}
                      </>
                    )}
                  </section>
                </div>

                <section className="panel incidents">
                  <div className="section-title compact">
                    <div>
                      <h2>Incident inspector & work orders</h2>
                      <p>{incidents.length} events across this held-out day · human acknowledgement stored in ops.sqlite</p>
                    </div>
                    <div className="action-row">
                      <a className="text-button" href="/api/incidents/export.csv">
                        <Download size={14} /> Export CSV
                      </a>
                      <button className="text-button" disabled={!cases?.miss?.length} onClick={() => goCase('miss')}>
                        Inspect a genuine model miss <ArrowRight size={15} />
                      </button>
                    </div>
                  </div>

                  <div className="incident-chips">
                    {incidents.map((i) => (
                      <button key={i.id} className={selected?.id === i.id ? 'selected' : ''} onClick={() => openIncident(i.id)}>
                        {time(i.start)}–{time(i.end)} <b>{fmt(i.excess_kwh)} kWh</b>
                        {i.forgotten_light_contradiction && <span className="small-tag">CONTRADICTION</span>}
                        {i.acknowledgement && <span className="small-tag">{i.acknowledgement.status}</span>}
                      </button>
                    ))}
                  </div>

                  {selected && selected.room_id === room ? (
                    <div className="incident-detail">
                      <div>
                        <span className="eyebrow">{selected.incident_type || 'WHY IT OPENED'} · {selected.safety_status || 'ADVISORY_ELIGIBLE'}</span>
                        <h3>Vacancy evidence began {time(selected.evidence_start)}.</h3>
                        <p>
                          Policy satisfied at {time(selected.start)}. {selected.reason}.
                        </p>
                        <p>
                          Closed: {selected.end_reason}. Occupied action intervals: <b>{selected.occupied_intervals}</b>.
                        </p>
                        <div className="ack-box">
                          <span className="eyebrow">FACILITY MANAGER ACKNOWLEDGEMENT</span>
                          <div className="ack-row">
                            <select value={ackStatus} onChange={(e) => setAckStatus(e.target.value as any)} aria-label="Acknowledgement status">
                              <option value="verified_waste">Verified waste</option>
                              <option value="false_alarm">False alarm</option>
                              <option value="scheduled_maintenance">Scheduled maintenance</option>
                            </select>
                            <input
                              type="text"
                              placeholder="Optional inspection note…"
                              value={ackNotes}
                              onChange={(e) => setAckNotes(e.target.value)}
                              aria-label="Acknowledgement note"
                            />
                            <button className="primary-button" style={{ width: 'auto', marginTop: 0 }} onClick={submitAck}>
                              Save
                            </button>
                          </div>
                          {ackSavedMsg && <p className="subtle">{ackSavedMsg}</p>}
                        </div>
                      </div>

                      <div>
                        <span className="eyebrow">THE ARITHMETIC</span>
                        <h3>
                          {fmt(selected.excess_kwh, 3)} kWh (≈ S${fmt(selected.estimated_cost_sgd, 2)} · {fmt(selected.estimated_co2_kg, 2)} kg CO₂e)
                        </h3>
                        <p>For {selected.intervals} valid slots, sum each circuit’s E − standby only when E &gt; {model.policy.standby_multiplier ?? 1.5} × standby.</p>
                        <table>
                          <thead>
                            <tr>
                              <th>Circuit</th>
                              <th>Observed</th>
                              <th>Excess kWh</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(selected.components).map(([c, v]) => (
                              <tr key={c}>
                                <td>{c.replace('_energy', '').replaceAll('_', ' ')}</td>
                                <td>{fmt(v.observed_kwh, 3)}</td>
                                <td>{fmt(v.excess_kwh, 3)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        <p>Estimated recoverable electricity only; thermal chilled water excluded; no actuation performed.</p>
                      </div>
                    </div>
                  ) : (
                    <div className="empty">
                      {incidents.length
                        ? 'Select an incident to trace its evidence, contradiction status, and record acknowledgement.'
                        : 'No incidents for this room under the selected policy. Suppression reasons are shown at the cursor.'}
                    </div>
                  )}
                </section>
              </>
            )}

            {view === 'policy' && (
              <>
                <div className="room-toolbar">
                  <div className="room-tabs">
                    {[1, 2, 3, 4, 5].map((r) => (
                      <button key={r} className={r === room ? 'selected' : ''} onClick={() => setRoom(r)}>
                        Room {r}
                      </button>
                    ))}
                  </div>
                  <span className="subtle">Full day · {dateLabel(day)} · same calibrated predictions</span>
                </div>

                <div className="policy-grid">
                  <section className="panel controls">
                    <SlidersHorizontal size={23} />
                    <h2>Design the decision.</h2>
                    <p>Classification stays fixed. Adjust policy thresholds and Singapore tariff assumptions.</p>

                    <label htmlFor="vacancy">
                      Persistent vacancy <strong>{vacancy} min</strong>
                    </label>
                    <select id="vacancy" value={vacancy} onChange={(e) => setVacancy(+e.target.value)}>
                      {[0, 5, 10, 15, 20, 30, 45, 60].map((n) => (
                        <option key={n} value={n}>
                          {n} minutes
                        </option>
                      ))}
                    </select>

                    <label htmlFor="confidence">
                      Minimum P(empty) <strong>{Math.round(confidence * 100)}%</strong>
                    </label>
                    <input
                      id="confidence"
                      type="range"
                      min="50"
                      max="99"
                      value={Math.round(confidence * 100)}
                      onChange={(e) => setConfidence(+e.target.value / 100)}
                    />

                    <label htmlFor="mult">
                      Standby multiplier <strong>{fmt(standbyMult, 1)}×</strong>
                    </label>
                    <input
                      id="mult"
                      type="range"
                      min="12"
                      max="25"
                      value={Math.round(standbyMult * 10)}
                      onChange={(e) => setStandbyMult(+e.target.value / 10)}
                    />

                    <label htmlFor="tariff">
                      Tariff (SGD / kWh) <strong>S${fmt(tariffSgd, 4)}</strong>
                    </label>
                    <input
                      id="tariff"
                      type="range"
                      min="15"
                      max="50"
                      step="1"
                      value={Math.round(tariffSgd * 100)}
                      onChange={(e) => setTariffSgd(+e.target.value / 100)}
                    />
                    <p className="hint">Default S$0.3003/kWh (SP Group Q4 2025 incl. 9% GST); 0.404 kg CO₂e/kWh (EMA 2025).</p>

                    <div className="policy-rule">
                      <ShieldCheck size={18} />
                      <p>Requires {model.policy.load_minutes} min sustained load, fresh sensors, and 3/3 circuit coverage.</p>
                    </div>
                    <button
                      className="reset"
                      onClick={() => {
                        setVacancy(model.policy.vacancy_minutes);
                        setConfidence(model.policy.confidence);
                        setStandbyMult(model.policy.standby_multiplier ?? 1.5);
                        setTariffSgd(0.3003);
                        setEmissionFactor(0.404);
                      }}
                    >
                      <RotateCcw size={15} /> Reset to validated defaults
                    </button>
                  </section>

                  <section className="panel compare">
                    <div className="section-title compact">
                      <div>
                        <h2>Room {room} · Pareto policy replay</h2>
                        <p>Potentially avoidable energy vs false-empty disruption risk</p>
                      </div>
                      <span className="pill">{simLoading ? 'REPLAYING…' : 'SIMULATED'}</span>
                    </div>

                    {simulation ? (
                      <>
                        <table className="comparison">
                          <thead>
                            <tr>
                              <th>Same held-out day</th>
                              <th>Validated</th>
                              <th>Proposed</th>
                              <th>First empty</th>
                            </tr>
                          </thead>
                          <tbody>
                            {[
                              ['Incidents', 'incidents', 0],
                              ['Potentially avoidable · kWh', 'estimated_excess_kwh', 2],
                              ['Estimated cost · SGD', 'estimated_cost_sgd', 2],
                              ['Estimated CO₂ · kg', 'estimated_co2_kg', 2],
                              ['Occupied action intervals (risk)', 'occupied_action_intervals', 0],
                            ].map(([label, key, n]) => (
                              <tr key={key}>
                                <td>{label}</td>
                                {['current', 'proposed', 'naive'].map((c) => (
                                  <td key={c}>{fmt(simulation[c][key], +n)}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>

                        <div className="change-grid">
                          <div>
                            <span>CHANGE IN ESTIMATED SAVINGS</span>
                            <b>
                              {simulation.changes.estimated_excess_kwh >= 0 ? '+' : ''}
                              {fmt(simulation.changes.estimated_excess_kwh)} <small>kWh (S${fmt(simulation.changes.estimated_cost_sgd, 2)})</small>
                            </b>
                          </div>
                          <div>
                            <span>CHANGE IN OCCUPIED ACTIONS</span>
                            <b>
                              {simulation.changes.occupied_action_intervals >= 0 ? '+' : ''}
                              {simulation.changes.occupied_action_intervals} <small>intervals</small>
                            </b>
                          </div>
                        </div>

                        <div className="info-note">
                          <Info size={19} />
                          <p>
                            Recorded electrical consumption: {fmt(simulation.current.recorded_kwh)} kWh. Fixed 08:00–18:00 weekday schedule counterfactual: {fmt(simulation.current.fixed_schedule_simulated_savings_kwh)} kWh outside hours ({simulation.current.fixed_schedule_occupied_intervals} occupied intervals exposed). Thermal chilled water excluded.
                          </p>
                        </div>
                        <p className="footnote">
                          Estimates are potentially avoidable electrical energy under simulation assumptions, not measured savings. Disruption counts require historical ground truth.
                        </p>
                      </>
                    ) : (
                      <div className="empty">Replaying frozen predictions…</div>
                    )}
                  </section>
                </div>
              </>
            )}

            {view === 'model' && (
              <>
                <div className="metrics">
                  <Metric label="Final held-out macro-F1 (calibrated)" value={fmt(model.metrics.macro_f1, 4)} note="10 Dec 2021 · five rooms · untouched during selection" />
                  <Metric
                    label="Best CV Pooled OOF Macro-F1"
                    value={fmt(model.experiments?.['Single-RF-v2'], 4)}
                    note="vs B1-current 0.9187 & B0-RF 0.8772 on 3 chronological folds"
                  />
                  <Metric
                    label="Occupied intervals called empty"
                    value={String(model.metrics.occupied_as_empty)}
                    note={`Of ${model.metrics.rows} held-out intervals across five rooms`}
                  />
                </div>

                <div className="bottom-grid">
                  <section className="panel">
                    <div className="section-title compact">
                      <div>
                        <h2>Experiment ledger (Chronological CV)</h2>
                        <p>Pooled OOF Macro-F1, Dec 9 latest fold, and worst-room generalization</p>
                      </div>
                    </div>
                    <table>
                      <thead>
                        <tr>
                          <th>Experiment</th>
                          <th>Pooled OOF</th>
                          <th>Dec 9</th>
                          <th>Worst room</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(ledgerExperiments.length
                          ? ledgerExperiments.filter((e: any) =>
                              [
                                'B0-RF',
                                'B1-current',
                                'B2-temporal',
                                'F5-compact-temporal',
                                'M_env-XGB',
                                'M_env-CatBoost',
                                'Single-LGBM-v2',
                                'Single-CatBoost-v2',
                                'Single-RF-v2',
                                'TwoStage-LGBM-weighted',
                              ].includes(e.experiment_id)
                            )
                          : []
                        ).map((e: any) => (
                          <tr key={e.experiment_id}>
                            <td>
                              {e.experiment_id}
                              {e.experiment_id === 'Single-RF-v2' && <span className="small-tag">SELECTED</span>}
                            </td>
                            <td>{fmt(e.cv.pooled_macro_f1, 4)}</td>
                            <td>{fmt(e.cv.december_macro_f1, 4)}</td>
                            <td>{fmt(e.cv.pooled_oof.worst_room_macro_f1, 4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="footnote">Public leaderboard RF: 0.8827 (undisclosed split; not directly comparable). Hidden test remains unscored.</p>
                  </section>

                  <section className="panel">
                    <h2>Per-room final day & calibration</h2>
                    <table>
                      <thead>
                        <tr>
                          <th>Room</th>
                          <th>Dec 10 Macro-F1</th>
                          <th>Occupied → empty</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(model.metrics.per_room).map(([r, m]: [string, any]) => (
                          <tr key={r}>
                            <td>Room {r}</td>
                            <td>{fmt(m.macro_f1, 4)}</td>
                            <td>{m.occupied_as_empty}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {calModels['Single-RF-v2'] && (
                      <div className="sub-panel">
                        <span className="eyebrow">NESTED PLATT CALIBRATION (FOLD 1+2)</span>
                        <p className="subtle" style={{ marginTop: 6 }}>
                          Single-RF-v2 ECE: raw {fmt(calModels['Single-RF-v2'].raw_uncalibrated.ece, 4)} → Global Platt{' '}
                          <b>{fmt(calModels['Single-RF-v2'].global_platt.ece, 4)}</b> (Brier {fmt(calModels['Single-RF-v2'].global_platt.brier, 4)}).
                        </p>
                      </div>
                    )}
                  </section>
                </div>

                <div className="bottom-grid">
                  <section className="panel">
                    <h2>Confusion matrix & drift summary</h2>
                    <p className="subtle">Held-out Dec 10: rows actual · columns predicted</p>
                    <table>
                      <thead>
                        <tr>
                          <th>Actual / predicted</th>
                          <th>Empty</th>
                          <th>Occupied</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>Empty</td>
                          {model.metrics.confusion_matrix[0].map((n: number, i: number) => (
                            <td key={i}>{n}</td>
                          ))}
                        </tr>
                        <tr>
                          <td>Occupied</td>
                          {model.metrics.confusion_matrix[1].map((n: number, i: number) => (
                            <td key={i}>{n}</td>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                    {driftReport && (
                      <div className="sub-panel">
                        <span className="eyebrow">DISTRIBUTION SHIFT MITIGATION (TRAIN → TEST)</span>
                        <p className="subtle" style={{ marginTop: 6 }}>
                          Cumulative <code>rainfall_raw</code> (KS {fmt(driftReport.before_after_transformations?.['rainfall_raw -> rainfall_delta_5m']?.before?.ks_stat, 3)}) replaced by <code>rainfall_delta_5m</code> (KS{' '}
                          <b>{fmt(driftReport.before_after_transformations?.['rainfall_raw -> rainfall_delta_5m']?.after?.ks_stat, 3)}</b>). Sound KS reduced{' '}
                          {fmt(driftReport.before_after_transformations?.['sound_pressure_level -> sound_above_night']?.before?.ks_stat, 3)} →{' '}
                          <b>{fmt(driftReport.before_after_transformations?.['sound_pressure_level -> sound_above_night']?.after?.ks_stat, 3)}</b>.
                        </p>
                      </div>
                    )}
                  </section>

                  <section className="panel">
                    <h2>HMM research findings (Diagnostic only)</h2>
                    <p className="subtle">Not deployed in production — causal features already capture short-term dynamics.</p>
                    <table>
                      <thead>
                        <tr>
                          <th>Method</th>
                          <th>Pooled F1</th>
                          <th>Transition errors</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(hmmMethods).map(([k, v]: [string, any]) => (
                          <tr key={k}>
                            <td>
                              {k.replaceAll('_', ' ')}
                              {!v.submission_eligible && <span className="small-tag">OFFLINE ONLY</span>}
                            </td>
                            <td>{fmt(v.pooled_macro_f1, 4)}</td>
                            <td>{v.pooled_metrics?.transition_diagnostics?.near_transition_errors}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </section>
                </div>

                {explainGlobal && (
                  <section className="panel" style={{ marginTop: 20 }}>
                    <div className="section-title compact">
                      <div>
                        <h2>Global feature importance</h2>
                        <p>Held-out macro-F1 drop under permutation · model sensitivity, not causal proof</p>
                      </div>
                    </div>
                    <div className="imp-list">
                      {explainGlobal.global_importance.slice(0, 8).map((f) => {
                        const maxImp = explainGlobal.global_importance[0]?.importance_mean || 1;
                        return (
                          <div className="imp-row" key={f.feature}>
                            <span>
                              {f.feature.replaceAll('_', ' ')} <small className="small-tag">{f.group}</small>
                            </span>
                            <div className="imp-bar">
                              <i style={{ width: `${Math.max(2, (f.importance_mean / maxImp) * 100)}%` }} />
                            </div>
                            <b>{fmt(f.importance_mean, 4)}</b>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                )}

                <section className="panel trace" style={{ marginTop: 20 }}>
                  <h2>Trace it. Reproduce it.</h2>
                  <p>
                    Replay uses frozen models trained strictly before Dec 10; candidate submission uses all permitted training labels. Check{' '}
                    <a href="/api/model/health" target="_blank" rel="noreferrer" style={{ display: 'inline' }}>
                      /api/model/health
                    </a>{' '}
                    for complete JSON evidence.
                  </p>
                  <p className="footnote">
                    Feature schema {model.selected_model || 'features-v2'} · artifact {model.version} · Data SHA256 {model.dataset_fingerprint.slice(0, 24)}…
                  </p>
                </section>
              </>
            )}

            <footer>
              <span>
                <Leaf size={14} /> Stillroom · observed data, considered action.
              </span>
              <span>ROBOD / NUS SDE4 · advisory research demo</span>
            </footer>
          </>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
