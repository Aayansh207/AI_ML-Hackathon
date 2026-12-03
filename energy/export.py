"""Generate submission from the frozen full-training artifact without retraining."""
import joblib
import pandas as pd
from energy.features import ROOT,load,predict,fingerprint
from energy.build import validate_submission

def main():
    bundle=joblib.load(ROOT/'artifacts/submission-model.joblib')
    if bundle['dataset_fingerprint']!=fingerprint():raise ValueError('Dataset changed; reproduce training before exporting')
    train=load();test=load('test');_,labels=predict(bundle,pd.concat([train,test],ignore_index=True))
    pd.DataFrame({'id':test.id,'occupant_presence':labels[len(train):]}).to_csv(ROOT/'submission.csv',index=False)
    print(validate_submission(ROOT/'submission.csv'))
if __name__=='__main__':main()
