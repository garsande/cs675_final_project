import pandas as pd
import pytest
from app.data import load_returns
from app.settings import SYMBOLS


def test_returns_load_without_filling_gaps(sample_csv):
    data = load_returns(sample_csv)
    assert list(data.columns) == list(SYMBOLS)
    assert data.index.is_monotonic_increasing
    assert not data.isna().any().any()
    assert len(data) == 259  # first row has no prior observed close


def test_duplicate_asset_date_rejected(sample_csv):
    df = pd.read_csv(sample_csv)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(sample_csv, index=False)
    with pytest.raises(ValueError, match='Duplicate'):
        load_returns(sample_csv)


def test_missing_symbol_rejected(sample_csv):
    df = pd.read_csv(sample_csv)
    df = df[df.symbol != SYMBOLS[-1]]
    df.to_csv(sample_csv, index=False)
    with pytest.raises(ValueError, match='Missing symbols'):
        load_returns(sample_csv)
