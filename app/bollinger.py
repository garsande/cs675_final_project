"""Descriptive rolling price indicators, independent of forecasting features."""
import numpy as np
import pandas as pd

BAND_SYMBOLS = ('^GSPC', '^IXIC', '^GDAXI', 'GC=F', 'CL=F', 'EURUSD=X')


def calculate_bands(csv_path, window=10, multiplier=2.0, start_date='2018-01-01'):
    if window < 2 or multiplier <= 0:
        raise ValueError('Window must be at least 2 and multiplier positive')
    frame = pd.read_csv(csv_path)
    frame.columns = frame.columns.str.strip().str.lower()
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    frame['symbol'] = frame['symbol'].astype(str).str.strip()
    frame['close'] = pd.to_numeric(frame['close'], errors='coerce')
    frame = frame.loc[frame.symbol.isin(BAND_SYMBOLS) & (frame.date >= pd.Timestamp(start_date))]
    if frame.duplicated(['date', 'symbol']).any():
        raise ValueError('Duplicate date/symbol keys')
    parts = []
    for symbol in BAND_SYMBOLS:
        p = frame.loc[frame.symbol.eq(symbol)].set_index('date').close.sort_index()
        p = p.loc[np.isfinite(p) & (p > 0)]
        if len(p) < window:
            raise ValueError(f'Insufficient positive closing prices for {symbol}')
        mean = p.rolling(window, min_periods=window).mean()
        std = p.rolling(window, min_periods=window).std(ddof=0)
        parts.append(pd.DataFrame({'symbol': symbol, 'close': p, 'middle': mean,
                                   'upper': mean + multiplier*std, 'lower': mean - multiplier*std,
                                   'bandwidth_pct': 200*multiplier*std/mean,
                                   'price_vs_mean_pct': 100*(p/mean-1)}))
    return pd.concat(parts).rename_axis('date').reset_index()
