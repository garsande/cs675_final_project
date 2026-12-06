import numpy as np
import pandas as pd
from app.indicators import technical_indicators


def test_indicator_values_and_causality():
    p = pd.Series(np.arange(100., 180.), index=pd.date_range('2020-01-01', periods=80))
    a = technical_indicators(p)
    assert a.rsi_14.iloc[-1] == 100
    assert np.isclose(a.momentum_5_pct.iloc[-1], 100*(179/174-1))
    assert a.macd_hist_pct.iloc[:33].isna().all()
    pd.testing.assert_frame_equal(a.iloc[:50], technical_indicators(p.iloc[:50]))
    assert technical_indicators(p*0+100).rsi_14.iloc[-1] == 50
