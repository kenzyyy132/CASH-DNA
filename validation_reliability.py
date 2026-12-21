"""Diagnostic only: no test-set use or model selection."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
ROOT=Path(__file__).resolve().parent
def main():
    r=ROOT/'results'
    b=joblib.load(r/'model.joblib')
    data=pd.read_csv(ROOT/'data/data_banknote_authentication.txt',header=None,names=b['features']+['class'])
    split=pd.read_csv(r/'split.csv')
    train=data.loc[split.loc[split.partition=='development','row']]
    pipeline=b['pipeline']
    scores=cross_val_predict(clone(pipeline),train[b['features']],train['class'],
        cv=StratifiedKFold(5,shuffle=True,random_state=b['seed']),method='predict_proba')
    votes=(scores.max(axis=1)*pipeline['model'].n_neighbors).round().astype(int)
    pred=pipeline.classes_[scores.argmax(axis=1)]
    table=pd.DataFrame({'agreeing_neighbors':votes,'correct':pred==train['class'].to_numpy()})
    table=table.groupby('agreeing_neighbors').correct.agg(['count','sum','mean'])
    table['incorrect']=table['count']-table['sum']
    table=table.rename(columns={'sum':'correct','mean':'observed_accuracy'})
    table.to_csv(r/'validation_vote_reliability.csv')
    print(table)
if __name__=='__main__':
    main()
