import numpy as np
from app.forecasting import prepare_forecast_data, evaluate_forecasts


def test_features_only_use_past_values(sample_returns):
    data, own, other = prepare_forecast_data(sample_returns)
    pos = sample_returns.index.get_loc(data.index[0])
    assert np.isclose(data.iloc[0]['lag_1'], sample_returns.iloc[pos-1]['^GSPC'])
    assert np.isclose(data.iloc[0][other[0]], sample_returns.iloc[pos-1][other[0]])
    assert len(own) == 5
    assert len(other) == 11


def test_expanding_windows_are_temporal_and_nonoverlapping(sample_returns):
    result = evaluate_forecasts(sample_returns)
    metrics = result['Fold_metrics']
    assert len(metrics) == 9
    splits = metrics.drop_duplicates('fold').sort_values('fold')
    for _, row in splits.iterrows():
        assert row.test_end > row.test_start
    for a, b in zip(splits.iloc[:-1].itertuples(), splits.iloc[1:].itertuples()):
        assert a.test_end < b.test_start
    assert (metrics.RMSE >= 0).all()
    assert result['Forecast_PCA_weights'].shape[0] == 33
    assert np.isnan(metrics.loc[metrics.model == 'Zero return', 'direction_accuracy_pct']).all()
