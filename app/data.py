"""CSV validation and chronological aligned returns."""
from pathlib import Path
import numpy as np
import pandas as pd
from app.settings import SYMBOLS, Settings


def load_returns(csv_path: str | Path, settings: Settings = Settings()) -> pd.DataFrame:
    """Load the 12-asset panel, never forward-fill gaps, and remove suspect rows."""
    frame = pd.read_csv(csv_path)
    frame.columns = frame.columns.str.strip().str.lower()
    required = {'date', 'symbol', 'close'}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f'Missing CSV columns: {sorted(missing_columns)}')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    frame['symbol'] = frame['symbol'].astype(str).str.strip()
    frame['close'] = pd.to_numeric(frame['close'], errors='coerce')
    subset = frame.loc[frame.symbol.isin(SYMBOLS)].copy()
    duplicates = subset.duplicated(['date', 'symbol'])
    if duplicates.any():
        raise ValueError('Duplicate date/symbol keys among selected assets')
    unavailable = sorted(set(SYMBOLS) - set(subset.symbol))
    if unavailable:
        raise ValueError(f'Missing symbols in CSV: {unavailable}')
    # Restrict before pivot; this mirrors the report's 2018+ window.
    subset = subset.loc[subset.date >= pd.Timestamp(settings.start_date)]
    prices = (subset.pivot(index='date', columns='symbol', values='close')
              .sort_index().reindex(columns=SYMBOLS))
    # Missing closes remain missing and must NOT become synthetic zero returns.
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how='any')
    returns = returns.loc[returns.abs().le(settings.absolute_return_limit).all(axis=1)]
    if len(returns) < 50:
        raise ValueError(f'Only {len(returns)} aligned returns; need at least 50')
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError('Invalid aligned observation chronology')
    return returns
