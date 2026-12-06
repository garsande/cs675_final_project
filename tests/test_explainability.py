import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from app.explainability import explain_fold, summarize_shap

@pytest.mark.parametrize('kind',['rf','xgb'])
def test_shap_additivity(kind):
    pytest.importorskip('shap')
    from xgboost import XGBRegressor
    rng = np.random.default_rng(2938)
    data = pd.DataFrame(rng.normal(size=(60,4)),columns=['a','b','c','target'],index=pd.date_range('2020-01-01',periods=60))
    model = RandomForestRegressor(n_estimators=5,random_state=2938) if kind=='rf' else XGBRegressor(n_estimators=5,n_jobs=1,random_state=2938)
    pipe = Pipeline([('features',ColumnTransformer([('direct','passthrough',['a']),('pca',Pipeline([('scale',StandardScaler()),('pca',PCA(1))]),['b','c'])])),('model',model)])
    pipe.fit(data.iloc[:40].drop(columns='target'),data.target.iloc[:40])
    rows = explain_fold(pipe,data.iloc[40:],['a'],['b','c'],1,1,kind,5)
    assert len(rows)==10
    assert set(rows.feature)=={'a','PC1'}
    assert rows.date.min()>data.index[39]
    assert len(summarize_shap(rows))==2
    for _,g in rows.groupby('date'):
        assert g.base_value.iloc[0]+g.shap_value.sum()==pytest.approx(g.predicted.iloc[0],abs=1e-6)
