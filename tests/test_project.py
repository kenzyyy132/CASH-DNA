import json, hashlib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from streamlit.testing.v1 import AppTest
from app import validate, ROOT, COLS, R, load_model

file = ROOT/'data/data_banknote_authentication.txt'
df = pd.read_csv(file,names=COLS+['class'])
bundle = load_model()
model = bundle['pipeline']
metrics = json.loads((R/'metrics.json').read_text())

def test_source():
    assert hashlib.sha256(file.read_bytes()).hexdigest()==bundle['sha256']
    assert df.shape==(1372,5)
    assert list(model.feature_names_in_)==COLS==bundle['features']

def test_partitions():
    split = pd.read_csv(R/'split.csv',index_col=0)
    assert split.index.is_unique and set(split.index)==set(df.drop_duplicates().index)
    assert not df.loc[split.index,COLS].duplicated().any()
    train = df.loc[split.index[split.partition=='development'],COLS]
    assert np.allclose(train.median(),list(bundle['median'].values()))
    if bundle['winner'].startswith('KNN'):
        assert np.allclose(model['scale'].mean_[:4],train.mean())
    else:
        assert model['scale']=='passthrough'

def test_reload_and_metrics():
    pred = pd.read_csv(R/'predictions.csv',index_col=0)
    X = df.loc[pred.index,COLS]
    assert np.array_equal(model.predict(X),pred.predicted)
    assert np.allclose(model.predict_proba(X)[:,1],pred.score_1)
    assert metrics['accuracy']==accuracy_score(pred.actual,pred.predicted)
    assert metrics['macro_f1']==f1_score(pred.actual,pred.predicted,average='macro')
    assert metrics['auc']==pytest.approx(roc_auc_score(pred.actual,pred.score_1))

# Invalid inputs exist only here.
@pytest.mark.parametrize('bad',[None,'',np.nan,np.inf,'text'])
def test_invalid(bad):
    fields = df.loc[0,COLS].to_dict()
    fields['entropy'] = bad
    with pytest.raises(ValueError):
        validate(fields)

def test_schema():
    with pytest.raises(ValueError):
        validate(df.iloc[0].to_dict())

def page(name):
    app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
    app.radio[0].set_value(name).run()
    assert not app.exception
    return app

def test_performance():
    app = page('Model Performance')
    assert app.metric[0].value==f"{metrics['accuracy']:.4f}"
    assert len(app.dataframe)==4

def test_notebook():
    app = page('ML Notebook')
    book = json.loads((ROOT/'notebooks/CASH_DNA.ipynb').read_text(encoding='utf8'))
    cells = [c for c in book['cells'] if c['cell_type']=='code']
    assert len(app.header)==11
    assert all(c['execution_count'] and ''.join(c['source']) in [s.value for s in app.code] for c in cells)
    assert len(app.get('imgs'))>=8

def test_live():
    app = page('Live Prediction')
    app.button[0].click().run()
    assert app.error
    app.selectbox[0].select(0).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value==str(model.predict(df.loc[[0],COLS])[0])
