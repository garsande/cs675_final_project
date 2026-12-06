import numpy as np
import pandas as pd
import pytest
from app.statistical_tests import dm_test, holm, evaluate_statistics


def test_holm():
    np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])


def test_paired_evaluation():
    y=np.linspace(-.02,.03,40); dates=pd.date_range('2020-01-01',periods=40)
    p=pd.concat([pd.DataFrame(dict(date=dates,fold=np.repeat([1,2],20),model=m,actual=y,predicted=v)) for m,v in [('Zero return',0),('Perfect',y)]])
    t=evaluate_statistics(p,repetitions=50,window=5)
    assert t['Bootstrap_RMSE'].iloc[0].CI_low>0
    assert t['Direction_benchmarks'].iloc[1].pooled_accuracy_pct==100
    assert len(t['DM_tests'])==3
    assert dm_test(np.zeros(40))[1]!=dm_test(np.zeros(40))[1]
    with pytest.raises(ValueError): evaluate_statistics(p.iloc[:-1])
