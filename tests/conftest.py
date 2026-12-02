import numpy as np
import pandas as pd
import pytest
from app.settings import SYMBOLS


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(2938)
    dates = pd.date_range('2020-01-01', periods=260, freq='B')
    market = rng.normal(0.0004, 0.007, len(dates))
    data = {symbol: market * (1 if j < 6 else 0.5) + rng.normal(0, 0.005 + 0.001*j, len(dates))
            for j, symbol in enumerate(SYMBOLS)}
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_csv(sample_returns, tmp_path):
    prices = (1 + sample_returns).cumprod() * 100
    file = tmp_path / 'markets.csv'
    prices.stack().rename('close').reset_index().rename(
        columns={'level_0': 'date', 'level_1': 'symbol'}).to_csv(file, index=False)
    return file
