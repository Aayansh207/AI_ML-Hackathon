"""Phase 1 candidate causal feature engineering (preserving energy/features.py).

Implements:
- Physical & room-normalized features (with Room 1-2 vs 3-5 missingness respected)
- Causal 5-minute rainfall delta replacing cumulative rainfall_raw
- Gap-safe observed-night (01:00-05:00) baseline normalization with 06:00 current-day recalibration
- Compact gap-aware causal temporal features
- Cross-fitted per-room HVAC sound residual (strictly inside training folds)
- Non-circular lighting contradiction features
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from energy.features import TARGET, features as base_features

NIGHT_SENSORS = [
    'sound_pressure_level',
    'indoor_co2',
    'wifi_connected_devices',
    'voc',
    'plug_load_energy',
    'lighting_energy',
]
NIGHT_SHORT = {
    'sound_pressure_level': 'sound',
    'indoor_co2': 'co2',
    'wifi_connected_devices': 'wifi',
    'voc': 'voc',
    'plug_load_energy': 'plug_energy',
    'lighting_energy': 'lighting_energy',
}
CIRCUIT_COLS = ['lighting_energy', 'ceiling_fan_energy', 'plug_load_energy']


def _segments(s: pd.DataFrame) -> pd.Series:
    delta = s.groupby('room_id').timestamp.diff().dt.total_seconds() / 60
    return ((delta != 5) | s.room_id.ne(s.room_id.shift())).cumsum()


def compute_night_baselines(
    s: pd.DataFrame,
    max_nights: int = 5,
    min_obs_per_night: int = 24,
) -> pd.DataFrame:
    """Gap-safe observed-night (01:00-04:55) medians available from 06:00 same day.

    Expects `s` sorted by ['room_id', 'timestamp']. Never uses incomplete current-day
    night windows or future observations, and works across multi-week calendar gaps.
    """
    ts = pd.to_datetime(s['timestamp'])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize('Asia/Singapore')
    else:
        ts = ts.dt.tz_convert('Asia/Singapore')

    local_date = ts.dt.strftime('%Y-%m-%d')
    in_window = (ts.dt.hour >= 1) & (ts.dt.hour < 5)
    out = pd.DataFrame(index=s.index)

    for col in NIGHT_SENSORS:
        short = NIGHT_SHORT[col]
        out[f'{short}_above_night'] = np.nan
    out['night_baseline_count'] = 0.0
    out['night_baseline_age_days'] = np.nan

    for room_id, grp in s.groupby('room_id', sort=False):
        idx = grp.index
        r_ts = ts.loc[idx]
        r_ns = r_ts.astype('int64').to_numpy()
        r_dates = local_date.loc[idx]
        r_win = in_window.loc[idx]

        # Build per-night valid summaries per sensor
        win_df = grp.loc[r_win].copy()
        win_df['_date'] = r_dates.loc[r_win]
        avail_dates = sorted(win_df['_date'].unique())

        # Track overall valid-night count/age using sound+co2+wifi core sensors
        # and per-sensor night series independently so missing one sensor doesn't corrupt others.
        sensor_tables = {}
        for col in NIGHT_SENSORS:
            dates_list = []
            avail_list = []
            med_list = []
            if not win_df.empty and col in win_df:
                grouped = win_df.groupby('_date')[col]
                for d_str in avail_dates:
                    if d_str not in grouped.groups:
                        continue
                    vals = grouped.get_group(d_str).dropna()
                    if len(vals) >= min_obs_per_night:
                        avail_ts = pd.Timestamp(f'{d_str} 06:00:00', tz='Asia/Singapore')
                        dates_list.append(d_str)
                        avail_list.append(avail_ts.value)
                        med_list.append(float(vals.median()))
            sensor_tables[col] = (
                np.asarray(avail_list, dtype=np.int64),
                np.asarray(med_list, dtype=float),
            )

        # Compute causal lookup for each row in this room
        core_avail = sensor_tables['indoor_co2'][0]
        if len(core_avail) > 0:
            pos_core = np.searchsorted(core_avail, r_ns, side='right')
            cnt_core = np.minimum(pos_core, max_nights).astype(float)
            out.loc[idx, 'night_baseline_count'] = cnt_core
            has_core = pos_core > 0
            if has_core.any():
                oldest_idx = np.maximum(0, pos_core[has_core] - max_nights)
                oldest_ns = core_avail[oldest_idx]
                age_days = (r_ns[has_core] - oldest_ns) / (86400.0 * 1e9)
                out.loc[idx[has_core], 'night_baseline_age_days'] = age_days

        for col in NIGHT_SENSORS:
            short = NIGHT_SHORT[col]
            av, meds = sensor_tables[col]
            if len(av) == 0:
                continue
            pos = np.searchsorted(av, r_ns, side='right')
            baselines = np.full(len(idx), np.nan, dtype=float)
            # Only distinct pos values need median calculation
            for k in np.unique(pos):
                if k <= 0:
                    continue
                lo = max(0, k - max_nights)
                med_val = float(np.median(meds[lo:k]))
                baselines[pos == k] = med_val
            out.loc[idx, f'{short}_above_night'] = grp[col].to_numpy(dtype=float) - baselines

    return out


def features_v2(
    d: pd.DataFrame,
    include_physical: bool = True,
    include_night: bool = True,
    include_temporal: bool = True,
    include_circuits: bool = True,
    include_illuminance: bool = True,
    drop_rainfall_raw: bool = True,
    drop_wind: bool = False,
) -> pd.DataFrame:
    """Strictly causal, gap-safe candidate feature matrix in original row order."""
    source = d.copy()
    source['_order'] = np.arange(len(d))
    s = source.sort_values(['room_id', 'timestamp']).reset_index(drop=True)
    seg = _segments(s)

    x = base_features(s, temporal=False, ablate=False)
    # Remove columns dropped by experiment config
    if drop_rainfall_raw:
        x = x.drop(columns=['rainfall_raw'], errors='ignore')
    if drop_wind:
        x = x.drop(columns=['wind_direction', 'wind_speed'], errors='ignore')

    # Causal 5-min rainfall delta within contiguous segment
    if 'rainfall_raw' in s:
        r_diff = s['rainfall_raw'].groupby(seg).diff()
        x['rainfall_delta_5m'] = r_diff.clip(lower=0.0)

    if include_physical:
        x['temp_error'] = s['air_temperature'] - s['temp_setpoint']
        x['delta_t_supply'] = s['air_temperature'] - s['supply_air_temperature']
        x['co2_excess'] = s['indoor_co2'] - s['outdoor_co2']
        # Rooms 3-5 only (naturally NaN in Rooms 1-2 where supply_air_flow is NaN)
        x['cooling_proxy'] = s['supply_air_flow'] * x['delta_t_supply']
        x['co2_vent_term'] = (s['supply_air_flow'] / s['room_volume_m3']) * x['co2_excess']
        x['wifi_per_seat'] = s['wifi_connected_devices'] / s['seating_capacity']
        if include_circuits:
            x['lighting_per_m2'] = s['lighting_energy'] / s['floor_area_m2']
            x['fan_per_m2'] = s['ceiling_fan_energy'] / s['floor_area_m2']
            x['plug_per_m2'] = s['plug_load_energy'] / s['floor_area_m2']

    night_df = None
    if include_night:
        night_df = compute_night_baselines(s)
        for col in night_df.columns:
            if not include_circuits and ('plug_energy' in col or 'lighting_energy' in col):
                continue
            x[col] = night_df[col]

    if include_temporal:
        co2_g = s['indoor_co2'].groupby(seg)
        x['co2_diff_5m'] = s['indoor_co2'] - co2_g.shift(1)
        x['co2_diff_15m'] = s['indoor_co2'] - co2_g.shift(3)
        x['co2_diff_30m'] = s['indoor_co2'] - co2_g.shift(6)

        wifi_g = s['wifi_connected_devices'].groupby(seg)
        x['wifi_pastmax_15m'] = wifi_g.transform(lambda z: z.shift().rolling(3, min_periods=1).max())
        wifi_min = wifi_g.transform(lambda z: z.shift().rolling(3, min_periods=1).min())
        x['wifi_range_15m'] = x['wifi_pastmax_15m'] - wifi_min

        snd_g = s['sound_pressure_level'].groupby(seg)
        x['sound_pastmax_15m'] = snd_g.transform(lambda z: z.shift().rolling(3, min_periods=1).max())
        x['sound_paststd_15m'] = snd_g.transform(lambda z: z.shift().rolling(3, min_periods=2).std())
        ewm_short = snd_g.transform(lambda z: z.shift().ewm(halflife=2, min_periods=1).mean())
        ewm_long = snd_g.transform(lambda z: z.shift().ewm(halflife=12, min_periods=1).mean())
        x['sound_ewma_contrast'] = ewm_short - ewm_long

        temp_g = s['air_temperature'].groupby(seg)
        x['temp_diff_15m'] = s['air_temperature'] - temp_g.shift(3)

        if include_circuits:
            lt_g = s['lighting_energy'].groupby(seg)
            x['light_delta_5m'] = s['lighting_energy'] - lt_g.shift(1)
            x['light_abs_delta_15m'] = (
                s['lighting_energy']
                .groupby(seg)
                .transform(lambda z: z.diff().abs().rolling(3, min_periods=1).sum())
            )
            # Causal consecutive flat-on lighting steps
            if night_df is not None and 'lighting_energy_above_night' in night_df:
                lit = night_df['lighting_energy_above_night'].fillna(s['lighting_energy'] - 0.005) > 0.002
            else:
                lit = s['lighting_energy'] > 0.005
            flat_on = (lit & (x['light_delta_5m'].abs().fillna(0.0) < 0.002)).astype(int)
            # Run-length within segment & resets when flat_on == 0
            grp_key = (seg != seg.shift()) | (flat_on == 0)
            run_id = grp_key.cumsum()
            x['light_flat_on_steps'] = flat_on.groupby(run_id).cumsum().astype(float)

            # Contradiction features (only when circuits + night + temporal available)
            if night_df is not None:
                l_exc = np.maximum(0.0, night_df['lighting_energy_above_night'].to_numpy(dtype=float))
                s_abv = np.maximum(0.0, night_df['sound_above_night'].to_numpy(dtype=float))
                x['light_on_but_quiet'] = l_exc / (1.0 + s_abv)
                x['light_on_co2_decay'] = l_exc * np.maximum(0.0, -x['co2_diff_15m'].to_numpy(dtype=float))

    if not include_circuits:
        x = x.drop(columns=CIRCUIT_COLS, errors='ignore')
    if not include_illuminance:
        x = x.drop(columns=['illuminance'], errors='ignore')

    x = x.replace([np.inf, -np.inf], np.nan)
    x.index = s['_order']
    x = x.sort_index()
    x.index = d.index
    return x


def add_cross_fitted_sound_residual(
    train_df: pd.DataFrame,
    x_train: pd.DataFrame,
    eval_df: pd.DataFrame | None = None,
    x_eval: pd.DataFrame | None = None,
    n_blocks: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Compute leak-free per-room sound_hvac_residual via chronological block cross-fitting.

    Inside `train_df`, each date block's residual is predicted by a Ridge model fitted
    on all OTHER date blocks of that room (never in-sample). For `eval_df`, uses the
    full `train_df` per-room Ridge model.
    """
    xt = x_train.copy()
    xe = x_eval.copy() if x_eval is not None else None
    xt['sound_hvac_residual'] = np.nan
    if xe is not None:
        xe['sound_hvac_residual'] = np.nan

    for room_id in sorted(train_df['room_id'].unique()):
        hvac_cols = ['fcu_fan_speed'] if room_id in (1, 2) else ['ahu_fan_speed', 'supply_air_flow']
        m_tr = (train_df['room_id'] == room_id) & train_df['sound_pressure_level'].notna()
        if m_tr.sum() < 50:
            continue

        tr_room = train_df.loc[m_tr]
        dates = sorted(tr_room['timestamp'].dt.strftime('%Y-%m-%d').unique())
        if len(dates) < 2:
            continue
        blocks = np.array_split(dates, min(n_blocks, len(dates)))
        date_series = tr_room['timestamp'].dt.strftime('%Y-%m-%d')

        for blk in blocks:
            in_blk = date_series.isin(set(blk))
            out_blk = ~in_blk
            if out_blk.sum() < 20 or in_blk.sum() == 0:
                continue
            X_fit = tr_room.loc[out_blk, hvac_cols]
            if X_fit.isna().all().all():
                continue
            pipe = make_pipeline(
                SimpleImputer(strategy='median'),
                StandardScaler(),
                Ridge(alpha=10.0),
            )
            pipe.fit(X_fit, tr_room.loc[out_blk, 'sound_pressure_level'])
            X_pred = tr_room.loc[in_blk, hvac_cols]
            pred = pipe.predict(X_pred)
            resid = tr_room.loc[in_blk, 'sound_pressure_level'].to_numpy(dtype=float) - pred
            xt.loc[tr_room.index[in_blk], 'sound_hvac_residual'] = resid

        if eval_df is not None and xe is not None:
            m_ev = (eval_df['room_id'] == room_id) & eval_df['sound_pressure_level'].notna()
            if m_ev.any() and not tr_room[hvac_cols].isna().all().all():
                full_pipe = make_pipeline(
                    SimpleImputer(strategy='median'),
                    StandardScaler(),
                    Ridge(alpha=10.0),
                )
                full_pipe.fit(tr_room[hvac_cols], tr_room['sound_pressure_level'])
                pred_ev = full_pipe.predict(eval_df.loc[m_ev, hvac_cols])
                xe.loc[eval_df.index[m_ev], 'sound_hvac_residual'] = (
                    eval_df.loc[m_ev, 'sound_pressure_level'].to_numpy(dtype=float) - pred_ev
                )

    return xt, xe
