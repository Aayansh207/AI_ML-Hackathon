"""Reproducible experiments, frozen replay, and strict competition export."""
import argparse,json,sqlite3,hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,ExtraTreesClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from energy.features import ROOT,load,features,predict,fingerprint,BASIC,SCHEMA_VERSION
from energy.policy import standby,replay,summary,Settings

ART=ROOT/'artifacts'
def write_json(p,data):p.write_text(json.dumps(data,indent=2,default=str,allow_nan=False))
def model(kind):
    estimator={'majority':lambda:DummyClassifier(strategy='most_frequent'),'rf':lambda:RandomForestClassifier(n_estimators=160,min_samples_leaf=2,max_features='sqrt',random_state=42,n_jobs=-1),'boost':lambda:HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=23,learning_rate=.065,l2_regularization=3,random_state=42),'extra':lambda:ExtraTreesClassifier(n_estimators=180,min_samples_leaf=2,max_features=.8,random_state=42,n_jobs=-1)}[kind]()
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),estimator)

def metrics(y,p,rooms,times,threshold=.5):
    pred=(p>=threshold).astype(int)
    result={'macro_f1':float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),'classification_report':classification_report(y,pred,labels=[0,1],output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'occupied_as_empty':int(((y==1)&(pred==0)).sum()),'rows':len(y),'per_room':{}}
    for r in sorted(rooms.unique()):
        m=(rooms==r);result['per_room'][str(r)]={'macro_f1':float(f1_score(y[m],pred[m],average='macro',labels=[0,1],zero_division=0)),'rows':int(m.sum()),'occupied_as_empty':int(((y[m]==1)&(pred[m]==0)).sum())}
    v=pd.DataFrame({'y':np.asarray(y),'pred':pred,'room':np.asarray(rooms),'t':np.asarray(times) }).sort_values(['room','t'])
    delta=v.groupby('room').t.diff().dt.total_seconds()
    change=v.groupby('room').y.diff();trans=(change!=0)&change.notna()&(delta==300)
    # Symmetric proximity is diagnostic only, never an inference feature.
    near=pd.Series(False,index=v.index)
    for idx in v.index[trans]:
        row=v.loc[idx];near|=(v.room==row.room)&((v.t-row.t).abs()<=pd.Timedelta(minutes=15))
    result['transition_diagnostics']={'arrival_events':int((trans&(change==1)).sum()),'departure_events':int((trans&(change==-1)).sum()),'near_transition_rows':int(near.sum()),'near_transition_errors':int(((v.y!=v.pred)&near).sum()),'occupied_as_empty_near_transition':int(((v.y==1)&(v.pred==0)&near).sum())}
    return result

def fit_bundle(train,kind='rf',temporal=False,ablate=False):
    x=features(train,temporal,ablate);cols=BASIC if kind in ('rf','majority') else list(x.columns)
    m=model(kind);m.fit(x[cols],train.occupant_presence)
    return {'model':m,'columns':cols,'temporal':temporal,'ablate':ablate,'threshold':.5,'schema_version':SCHEMA_VERSION,'kind':kind}

def records_for(bundle,history,mask):
    p,pred=predict(bundle,history)
    d=history.loc[mask].copy();d['probability']=p[mask];d['prediction']=pred[mask];d['actual']=d.pop('occupant_presence') if 'occupant_presence' in d else None
    return d.drop(columns=['occupant_count'],errors='ignore')

def freeze(bundle,records,baselines,metadata):
    rows,incidents=replay(records,baselines,Settings(**metadata['policy']))
    # SQLite holds source readings + prediction provenance, no retraining in app.
    db=sqlite3.connect(ART/'replay.sqlite');db.execute('DROP TABLE IF EXISTS readings');db.execute('CREATE TABLE readings (id TEXT PRIMARY KEY, room_id INTEGER, timestamp TEXT, payload TEXT)')
    for r in rows:
        clean=json.loads(json.dumps(r,default=str,allow_nan=False))
        clean['model_version']=metadata['version'];clean['dataset_fingerprint']=metadata['dataset_fingerprint']
        db.execute('INSERT INTO readings VALUES (?,?,?,?)',(r['id'],r['room_id'],r['timestamp'],json.dumps(clean)))
    db.execute('CREATE INDEX IF NOT EXISTS room_time ON readings(room_id,timestamp)');db.commit();db.close()
    bundle.update({'version':metadata['version'],'dataset_fingerprint':metadata['dataset_fingerprint'],'policy':metadata['policy']})
    write_json(ART/'incidents.json',incidents);write_json(ART/'standby.json',baselines);write_json(ART/'model.json',metadata);joblib.dump(bundle,ART/'model.joblib')
    write_json(ART/'replay.json',{'model':metadata,'rows':json.loads(pd.DataFrame(rows).to_json(orient='records')),'incidents':incidents,'offline_recovery':True})
    return summary(rows,incidents)

def validate_submission(path):
    out=pd.read_csv(path);test=load('test')
    assert list(out.columns)==['id','occupant_presence'],'Exact output schema required'
    assert len(out)==len(test)==12960,'Expected exactly 12960 rows'
    assert out.id.tolist()==test.id.tolist(),'Must retain original input order'
    assert out.id.is_unique and not out.isna().any().any(),'Missing or duplicate outputs'
    assert set(out.occupant_presence.unique())<={0,1},'Only binary labels'
    assert pd.api.types.is_integer_dtype(out.occupant_presence),'Integer output required'
    return {'valid':True,'rows':len(out),'columns':list(out),'labels':sorted(out.occupant_presence.unique().tolist()),'test_order_preserved':True}

def bootstrap():
    ART.mkdir(exist_ok=True);d=load();cut=pd.Timestamp('2021-09-20',tz='Asia/Singapore');end=cut+pd.Timedelta(days=1)
    train=d[d.timestamp<cut];history=d[d.timestamp<end];mask=np.asarray(history.timestamp>=cut)
    bundle=fit_bundle(train);rec=records_for(bundle,history,mask)
    result=metrics(rec.actual,rec.probability,rec.room_id,pd.to_datetime(rec.timestamp))
    metadata={'version':'bootstrap-rf-v1','dataset_fingerprint':fingerprint(),'feature_schema':SCHEMA_VERSION,'evaluation_start':cut.isoformat(),'evaluation_end':end.isoformat(),'metrics':result,'stage':'provisional end-to-end baseline','available_dates':sorted(rec.timestamp.dt.strftime('%Y-%m-%d').unique().tolist()),'threshold':.5,'policy':Settings().__dict__}
    print('Bootstrap:',freeze(bundle,rec,standby(train),metadata),flush=True)
    write_json(ART/'bootstrap-evaluation.json',result)

def run():
    ART.mkdir(exist_ok=True);d=load();splits=[('2021-09-20','2021-09-25'),('2021-09-27','2021-10-02'),('2021-12-09','2021-12-10')]
    experiments=[('B0-majority','majority',False,False),('B0-RF','rf',False,False),('B1-current','boost',False,False),('B2-temporal','boost',True,False),('B3-extra','extra',True,False),('Ablation-no-light','boost',True,True)]
    results={};oof={};diagnostics=[]
    for name,kind,temporal,ablate in experiments:
        results[name]=[];oof[name]=[]
        for start,end in splits:
            a=pd.Timestamp(start,tz='Asia/Singapore');b=pd.Timestamp(end,tz='Asia/Singapore');tr=d[d.timestamp<a];h=d[d.timestamp<b];mask=np.asarray(h.timestamp>=a)
            bundle=fit_bundle(tr,kind,temporal,ablate);p,_=predict(bundle,h);v=h.loc[mask];prob=p[mask]
            score=metrics(v.occupant_presence,prob,v.room_id,v.timestamp);score.update({'start':start,'end_exclusive':end,'training_rows':len(tr)})
            results[name].append(score);oof[name].append((v.copy(),prob))
            print(name,start,round(score['macro_f1'],5),flush=True)
            if name=='B0-RF':
                miss=v[(v.occupant_presence==0)&(prob>=.5)]
                diagnostics.append({'fold':start,'empty_as_occupied':len(miss),'median_co2_empty_miss':float(miss.indoor_co2.median()) if len(miss) else None,'median_co2_correct_empty':float(v.loc[(v.occupant_presence==0)&(prob<.5),'indoor_co2'].median()),'hypothesis':'Test past CO2 trends plus sound and Wi-Fi history to separate residual CO2 from occupancy; do not assume causality.'})
        write_json(ART/'experiment-progress.json',results)
    # Keep temporal complexity only for a consistent gain, including per-room folds.
    means={k:float(np.mean([x['macro_f1'] for x in v])) for k,v in results.items()}
    candidates=['B0-RF','B1-current','B2-temporal','B3-extra']
    best=max(candidates,key=lambda k:means[k]);b1='B1-current'
    if best in ('B2-temporal','B3-extra') and (means[best]-means[b1]<.002 or sum(x['macro_f1']>y['macro_f1'] for x,y in zip(results[best],results[b1]))<2):best=b1
    config=next(e for e in experiments if e[0]==best)
    validation=pd.concat([v for v,p in oof[best]],ignore_index=True);prob=np.concatenate([p for v,p in oof[best]])
    threshold_scores={str(t):float(f1_score(validation.occupant_presence,prob>=t,average='macro')) for t in [.35,.4,.45,.5,.55,.6,.65]}
    threshold=float(max(threshold_scores,key=threshold_scores.get))
    # Keep the ordinary threshold unless validation improvement is material.
    if threshold_scores[str(threshold)]-threshold_scores['0.5']<.002:threshold=.5
    # Policy selected only on validation with baselines from corresponding fold training.
    policy_trials=[]
    for minutes in [0,10,15,30]:
        for conf in [.5,.8,.9,.95]:
            totals=[]
            for (v,p),(a,b) in zip(oof[best],splits):
                r=v.copy();r['actual']=r.occupant_presence;r['probability']=p;r['prediction']=(p>=threshold).astype(int)
                rows,inc=replay(r,standby(d[d.timestamp<pd.Timestamp(a,tz='Asia/Singapore')]),Settings(minutes,conf,0 if minutes==0 else 10));totals.append(summary(rows,inc))
            policy_trials.append({'settings':Settings(minutes,conf,0 if minutes==0 else 10).__dict__,'incidents':sum(x['incidents'] for x in totals),'estimated_excess_kwh':sum(x['estimated_excess_kwh'] for x in totals),'occupied_action_intervals':sum(x['occupied_action_intervals'] for x in totals)})
    # Minimize occupied action intervals among nonempty conservative policies;
    # preserve energy opportunity as tie-break. This is a declared advisory objective.
    conservative=[p for p in policy_trials if p['settings']['vacancy_minutes']>=10 and p['incidents']>0]
    selected=min(conservative,key=lambda p:(p['occupied_action_intervals'],-p['estimated_excess_kwh']))
    settings=Settings(**selected['settings'])
    # Final evaluation is opened once after all selection above.
    cut=pd.Timestamp('2021-12-10',tz='Asia/Singapore');tr=d[d.timestamp<cut];mask=np.asarray(d.timestamp>=cut)
    bundle=fit_bundle(tr,*config[1:]);bundle['threshold']=threshold
    rec=records_for(bundle,d,mask);final=metrics(rec.actual,rec.probability,rec.room_id,rec.timestamp,threshold)
    baseline=fit_bundle(tr,'rf');bp,_=predict(baseline,d);final_rf=metrics(d.loc[mask,'occupant_presence'],bp[mask],d.loc[mask,'room_id'],d.loc[mask,'timestamp'])
    # Also compare current model on final only for transparent ablation reporting;
    # this result never changes selection.
    report={'splits':splits,'final_start':cut.isoformat(),'final_end':'2021-12-11T00:00:00+08:00','experiments':results,'mean_macro_f1':means,'fold_range':{k:[min(r['macro_f1'] for r in v),max(r['macro_f1'] for r in v)] for k,v in results.items()},'selection':best,'threshold_scores':threshold_scores,'selected_threshold':threshold,'final':final,'final_rf':final_rf,'benchmark':{'public_leaderboard_macro_f1':.8827,'comparable':False,'reason':'Different/undisclosed leaderboard subset; no hidden-test labels used or official score obtained.'},'failure_investigation':diagnostics,'policy_validation_trials':policy_trials,'selected_policy':selected,'limitations':['Only one common labeled December day remains for final evaluation; cannot establish late-December hidden-test performance.','Time/room effects may shift; no observed intervention savings.']}
    write_json(ART/'evaluation.json',report)
    baselines=standby(tr)
    version=hashlib.sha256((fingerprint()+best+str(threshold)+json.dumps(settings.__dict__)).encode()).hexdigest()[:12]
    metadata={'version':'heldout-'+version,'deployment_version':'submission-'+version,'dataset_fingerprint':fingerprint(),'feature_schema':SCHEMA_VERSION,'evaluation_start':cut.isoformat(),'evaluation_end':'2021-12-11T00:00:00+08:00','metrics':final,'baseline_metrics':final_rf,'experiments':means,'fold_range':report['fold_range'],'selected_model':best,'threshold':threshold,'policy':settings.__dict__,'available_dates':['2021-12-10'],'benchmark':report['benchmark'],'feature_columns':bundle['columns'],'training_end_exclusive':cut.isoformat(),'energy_units':'kWh per 5-minute interval','stage':'frozen final held-out replay'}
    # freeze chosen policy (default replay helper uses Settings; replace incident outputs below)
    frozen=freeze(bundle,rec,baselines,metadata)
    rows,inc=replay(rec,baselines,settings);naive_rows,naive_inc=replay(rec,baselines,Settings(0,.5,0));final_policy={'selected':summary(rows,inc),'naive':summary(naive_rows,naive_inc)}
    write_json(ART/'policy-evaluation.json',final_policy)
    # Separate full-training artifact for actual competition inference.
    deployment=fit_bundle(d,*config[1:]);deployment['threshold']=threshold;deployment['version']=metadata['deployment_version'];deployment['dataset_fingerprint']=fingerprint();deployment['policy']=settings.__dict__;joblib.dump(deployment,ART/'submission-model.joblib')
    test=load('test');history=pd.concat([d,test],ignore_index=True);p,pred=predict(deployment,history)
    pd.DataFrame({'id':test.id,'occupant_presence':pred[len(d):]}).to_csv(ROOT/'submission.csv',index=False)
    write_json(ART/'submission-validation.json',validate_submission(ROOT/'submission.csv'))
    # Select real examples only from final legitimate held-out records, after evaluation.
    chosen=sorted(inc,key=lambda i:i['excess_kwh'],reverse=True)
    mistakes=rec[(rec.actual==1)&(rec.prediction==0)]
    withheld=[r for r in rows if r['suppression_reason'] and r['excess_kwh'] and r['excess_kwh']>0]
    cases={'incident':chosen[0] if chosen else None,'miss':json.loads(mistakes.head(1).to_json(orient='records',date_format='iso')),'withheld':withheld[0] if withheld else None}
    write_json(ART/'demo-cases.json',cases)
    print('FINAL',best,threshold,final['macro_f1'],'RF',final_rf['macro_f1'],flush=True);print('POLICY',final_policy,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bootstrap',action='store_true');p.add_argument('--validate',action='store_true');a=p.parse_args()
    if a.validate:print(validate_submission(ROOT/'submission.csv'))
    elif a.bootstrap:bootstrap()
    else:run()
