from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
TARGET='occupant_presence'
SENSORS=['indoor_co2','sound_pressure_level','wifi_connected_devices','air_temperature','indoor_relative_humidity','voc']
BASIC=['indoor_co2','sound_pressure_level','wifi_connected_devices','hour','room_id']
SCHEMA_VERSION='past-only-v1'

def load(name='train'):
    # Never read auxiliary labels or any original file.
    if name not in ('train','test'): raise ValueError('Only competition train/test are allowed')
    d=pd.read_csv(ROOT/'Dataset'/f'{name}.csv',usecols=lambda c:c!='occupant_count')
    d['timestamp']=pd.to_datetime(d.timestamp)
    return d

def fingerprint():
    h=hashlib.sha256()
    for n in ('train','test'):h.update((ROOT/'Dataset'/f'{n}.csv').read_bytes())
    return h.hexdigest()

def features(d, temporal=False, ablate=False):
    source=d.copy(); source['_order']=np.arange(len(d))
    s=source.sort_values(['room_id','timestamp']).reset_index(drop=True)
    x=s.drop(columns=['id','timestamp',TARGET,'occupant_count','room_type','_order'],errors='ignore').select_dtypes('number').astype(float)
    x['hour']=s.timestamp.dt.hour+s.timestamp.dt.minute/60
    x['weekday']=s.timestamp.dt.day_of_week
    x['hour_sin']=np.sin(2*np.pi*x.hour/24);x['hour_cos']=np.cos(2*np.pi*x.hour/24)
    delta=s.groupby('room_id').timestamp.diff().dt.total_seconds()/60
    x['fresh_segment']=(delta!=5).astype(float)
    if temporal:
        segment=((delta!=5)|s.room_id.ne(s.room_id.shift())).cumsum()
        for c in SENSORS:
            g=s[c].groupby(segment)
            for lag in (1,3,6,12):
                prev=g.shift(lag)
                x[f'{c}_lag{lag}']=prev
                x[f'{c}_delta{lag}']=s[c]-prev
            for window in (3,6,12):
                x[f'{c}_pastmean{window}']=g.transform(lambda z:z.shift().rolling(window,min_periods=1).mean())
        x['history_minutes']=s.groupby(segment).cumcount().clip(upper=12)*5
    if ablate:
        x=x.drop(columns=[c for c in x if 'lighting' in c or 'illuminance' in c])
    x=x.replace([np.inf,-np.inf],np.nan)
    x.index=s['_order'];x=x.sort_index();x.index=d.index
    return x

def predict(bundle, history):
    x=features(history,bundle['temporal'],bundle.get('ablate',False))[bundle['columns']]
    p=bundle['model'].predict_proba(x)[:,1]
    return p,(p>=bundle['threshold']).astype(int)
