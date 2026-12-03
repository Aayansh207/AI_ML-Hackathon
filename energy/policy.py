"""Circuit-level interval arithmetic. No energy is integrated across missing slots."""
import numpy as np
import pandas as pd
from dataclasses import dataclass,asdict

# Official waste circuits. HVAC fan electricity is exposed separately, not silently
# included in the challenge's lighting/fan/plug-load business calculation.
CIRCUITS=['lighting_energy','ceiling_fan_energy','plug_load_energy']
# Authoritative Singapore defaults (illustrative estimates only; thermal excluded):
# - SP Group Q4 2025 regulated tariff: S$0.2755/kWh ex-GST, S$0.3003/kWh incl. 9% GST
# - Energy Market Authority (EMA) Singapore 2025 Grid Emission Factor: 0.404 kg CO2e/kWh
DEFAULT_TARIFF_SGD = 0.3003
DEFAULT_EMISSION_FACTOR = 0.404

@dataclass(frozen=True)
class Settings:
    vacancy_minutes:int=15
    confidence:float=0.90
    load_minutes:int=10
    standby_multiplier:float=1.5
    env_vacancy_minutes:int=30
    env_prob_threshold:float=0.05
    def __post_init__(self):
        if self.vacancy_minutes not in (0,5,10,15,20,30,45,60):raise ValueError('Unsupported vacancy duration')
        if not .5<=self.confidence<=.999:raise ValueError('Confidence must be 0.5–0.999')
        if self.load_minutes not in (0,5,10,15,20,30):raise ValueError('Unsupported load duration')
        if not 1.0<=self.standby_multiplier<=5.0:raise ValueError('Standby multiplier must be 1.0–5.0')
        if self.env_vacancy_minutes not in (10,15,20,30,45,60):raise ValueError('Unsupported environmental vacancy duration')
        if not .01<=self.env_prob_threshold<=.5:raise ValueError('Environmental probability threshold must be 0.01–0.5')

def standby(train):
    empty=train[(train.occupant_presence==0)&(train.timestamp.dt.hour<6)]
    result={}
    for room in sorted(train.room_id.unique()):
        result[str(room)]={}
        for c in CIRCUITS:
            values=empty.loc[empty.room_id==room,c].dropna();values=values[values>=0]
            # Do not infer unsupported rooms from other room equipment.
            result[str(room)][c]={'kwh_per_interval':float(values.median()) if len(values)>=24 else None,'observations':len(values),'fallback':None if len(values)>=24 else 'suppress: fewer than 24 nighttime empty training intervals'}
    return result

def replay(records, baselines, settings=Settings()):
    d=records.sort_values(['room_id','timestamp']).copy().reset_index(drop=True)
    incidents=[];rows=[]
    for room,g in d.groupby('room_id',sort=True):
        previous=None;vacancy=0;load_duration=0;light_excess_mins=0;env_empty_mins=0;current=None
        for raw in g.to_dict('records'):
            raw={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in raw.items()}
            t=pd.Timestamp(raw['timestamp']);valid=previous is not None and (t-previous).total_seconds()==300
            previous=t
            b=baselines[str(room)];consumption=0.;baseline=0.;excess=0.;components={};metered=0
            for c in CIRCUITS:
                e=raw.get(c);base=b[c]['kwh_per_interval']
                ok=e is not None and pd.notna(e) and e>=0 and base is not None
                if ok:metered+=1
                ce=max(0.,float(e)-base) if ok and e>settings.standby_multiplier*base else 0.
                components[c]={'observed_kwh':float(e) if ok else None,'standby_kwh':base,'excess_kwh':ce if valid else 0.}
                if ok:consumption+=float(e);baseline+=base;excess+=ce
            available=metered==len(CIRCUITS);partial=0<metered<len(CIRCUITS)
            coverage_status='complete' if available else ('partial' if partial else 'missing')
            p=raw.get('probability');known=p is not None and pd.notna(p)
            empty=known and raw['prediction']==0
            confident=empty and (1-p)>=settings.confidence
            p_env=raw.get('p_env');env_known=p_env is not None and pd.notna(p_env)
            sensor_ok=all(pd.notna(raw.get(c)) for c in ['indoor_co2','sound_pressure_level','wifi_connected_devices'])
            if not valid:vacancy=0;load_duration=0;light_excess_mins=0;env_empty_mins=0
            vacancy=vacancy+5 if valid and confident and sensor_ok else 0
            load_duration=load_duration+5 if valid and available and excess>0 else 0
            light_exc=components['lighting_energy']['excess_kwh']
            light_excess_mins=light_excess_mins+5 if valid and available and light_exc>0 else 0
            env_empty_mins=env_empty_mins+5 if valid and sensor_ok and env_known and float(p_env)<settings.env_prob_threshold else 0
            primary_active=valid and available and sensor_ok and confident and excess>0 and vacancy>=settings.vacancy_minutes and load_duration>=settings.load_minutes
            contradiction_active=valid and available and sensor_ok and (light_excess_mins>=settings.env_vacancy_minutes) and (env_empty_mins>=settings.env_vacancy_minutes)
            active=primary_active or contradiction_active
            hvac_present=any(raw.get(k) is not None and pd.notna(raw.get(k)) for k in ['fcu_fan_energy','ahu_fan_energy','chilled_water_energy'])
            safety_status=('ADVISORY_ELIGIBLE' if active else 'SUPPRESSED_PARTIAL_CIRCUIT' if partial else 'HVAC_DIAGNOSTIC_ONLY' if (not available and hvac_present) or (valid and available and excess<=0) else 'SUPPRESSED_TRANSITION')
            reason=('stale or first reading / gap' if not valid else 'partial circuit coverage; unsafe to authorize action' if partial else 'missing sensor or circuit / unsupported baseline' if not available or not sensor_ok else 'FORGOTTEN_LIGHT_CONTRADICTION: sustained lighting > standby while calibrated environmental p_env indicates likely vacancy' if contradiction_active and not primary_active else 'occupied or uncertain occupancy' if (not confident and not active) else 'load at or below threshold' if excess<=0 else 'persistence not yet met' if not active else f'persistent confident vacancy and sustained circuit load > {settings.standby_multiplier:g}×standby')
            if not active and current:
                current['end_reason']=reason;incidents.append(current);current=None
            if active and current is None:
                ev_mins=max(vacancy,env_empty_mins if contradiction_active else 0)
                inc_type='FORGOTTEN_LIGHT_CONTRADICTION' if contradiction_active else 'PERSISTENT_VACANT_LOAD'
                current={'id':f'R{room}_{t.strftime("%Y%m%d%H%M")}','room_id':int(room),'start':t.isoformat(),'end':t.isoformat(),'evidence_start':(t-pd.Timedelta(minutes=max(0,ev_mins-5))).isoformat(),'observed_kwh':0.,'baseline_kwh':0.,'excess_kwh':0.,'occupied_intervals':0,'intervals':0,'reason':reason,'end_reason':'end of available replay','incident_type':inc_type,'safety_status':'ADVISORY_ELIGIBLE','forgotten_light_contradiction':bool(contradiction_active),'policy':asdict(settings),'components':{c:{'observed_kwh':0.,'baseline_kwh':0.,'excess_kwh':0.} for c in CIRCUITS}}
            if active:
                current['end']=t.isoformat();current['observed_kwh']+=consumption;current['baseline_kwh']+=baseline;current['excess_kwh']+=excess;current['intervals']+=1
                current['occupied_intervals']+=int(raw.get('actual')==1)
                if contradiction_active:
                    current['forgotten_light_contradiction']=True
                    current['incident_type']='FORGOTTEN_LIGHT_CONTRADICTION'
                for c,v in components.items():
                    current['components'][c]['observed_kwh']+=v['observed_kwh'];current['components'][c]['baseline_kwh']+=v['standby_kwh'];current['components'][c]['excess_kwh']+=v['excess_kwh']
            raw.update({'timestamp':t.isoformat(),'interval_valid':valid,'load_kwh':consumption if metered>0 else None,'standby_kwh':baseline if metered>0 else None,'excess_kwh':excess if valid and metered>0 else None,'official_waste_kwh':excess if valid and available and empty else 0.,'action':bool(active),'suppression_reason':None if active else reason,'safety_status':safety_status,'forgotten_light_contradiction':bool(contradiction_active),'incident_type':current['incident_type'] if active else None,'incident_id':current['id'] if active else None,'components':components,'vacancy_minutes':vacancy,'env_empty_minutes':env_empty_mins,'circuits_metered':metered,'coverage_status':coverage_status,'sensors_ok':sensor_ok,'hvac':{'fcu_fan_energy':raw.get('fcu_fan_energy'),'ahu_fan_energy':raw.get('ahu_fan_energy'),'chilled_water_energy':raw.get('chilled_water_energy')}})
            rows.append(raw)
        if current:incidents.append(current)
    return rows,incidents

def is_outside_fixed_schedule(timestamp):
    """Return True outside weekdays (Mon-Fri) 08:00-18:00 local time."""
    t=pd.Timestamp(timestamp)
    return t.weekday()>=5 or not(8<=t.hour<18)

def cost_and_carbon(kwh:float,tariff_sgd:float=DEFAULT_TARIFF_SGD,emission_factor:float=DEFAULT_EMISSION_FACTOR)->dict:
    """Illustrative electrical cost & Scope 2 carbon estimate (thermal chilled water excluded)."""
    return {'estimated_cost_sgd':float(kwh*tariff_sgd),'estimated_co2_kg':float(kwh*emission_factor),'tariff_sgd':float(tariff_sgd),'emission_factor':float(emission_factor),'sources':{'tariff':'SP Group regulated tariff Q4 2025 (S$0.3003/kWh incl. 9% GST)','emission_factor':'EMA Singapore Energy Statistics 2025 Grid Emission Factor (0.404 kg CO2e/kWh)'}}

def summary(rows, incidents, tariff_sgd:float=DEFAULT_TARIFF_SGD, emission_factor:float=DEFAULT_EMISSION_FACTOR):
    total=sum(r['load_kwh'] for r in rows if r['interval_valid'] and r['load_kwh'] is not None)
    waste=sum(r['official_waste_kwh'] for r in rows)
    est_excess=sum(i['excess_kwh'] for i in incidents)
    # A declared fixed schedule: assume off outside weekdays 08:00–18:00.
    outside=[r for r in rows if is_outside_fixed_schedule(r['timestamp'])]
    cc=cost_and_carbon(est_excess,tariff_sgd,emission_factor)
    return {'incidents':len(incidents),'contradiction_incidents':sum(1 for i in incidents if i.get('forgotten_light_contradiction')),'estimated_excess_kwh':est_excess,'estimated_cost_sgd':cc['estimated_cost_sgd'],'estimated_co2_kg':cc['estimated_co2_kg'],'tariff_sgd':cc['tariff_sgd'],'emission_factor':cc['emission_factor'],'cost_carbon_sources':cc['sources'],'occupied_action_intervals':sum(i['occupied_intervals'] for i in incidents),'occupied_incidents':sum(i['occupied_intervals']>0 for i in incidents),'action_intervals':sum(i['intervals'] for i in incidents),'recorded_kwh':total,'official_predicted_waste_kwh':waste,'waste_share_percent':100*waste/total if total else None,'policy_simulated_savings_kwh':est_excess,'fixed_schedule_simulated_savings_kwh':sum((r['excess_kwh'] or 0) for r in outside),'fixed_schedule_occupied_intervals':sum(r.get('actual')==1 and r['interval_valid'] and (r['excess_kwh'] or 0)>0 for r in outside),'measured_savings_kwh':None,'simulation_assumption':'All flagged above-standby electrical energy avoided after decision; thermal chilled water excluded; no actuation or rebound model; not measured savings.'}
