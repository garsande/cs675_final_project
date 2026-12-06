"""Causal technical indicators on observed closing prices."""
import numpy as np
import pandas as pd


def technical_indicators(close):
    p = close.astype(float).sort_index()
    delta = p.diff()
    # Simple rolling RSI (not Wilder-smoothed RSI).
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    total = gain + loss
    rsi = (100 * gain / total).mask(total.eq(0), 50)
    macd = p.ewm(span=12, adjust=False, min_periods=12).mean() - p.ewm(span=26, adjust=False, min_periods=26).mean()
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out = pd.DataFrame({'rsi_14': rsi, 'macd_pct': 100*macd/p,
                        'macd_signal_pct': 100*signal/p, 'macd_hist_pct': 100*(macd-signal)/p})
    for n in (5,10,20):
        out[f'momentum_{n}_pct'] = 100*(p/p.shift(n)-1)
    return out.replace([np.inf,-np.inf],np.nan)
