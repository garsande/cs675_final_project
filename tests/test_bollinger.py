import numpy as np
from app.bollinger import calculate_bands
from app.reports import plot_bollinger


def test_bands(sample_csv, tmp_path):
    bands = calculate_bands(sample_csv)
    for _, g in bands.groupby('symbol'):
        assert g.middle.iloc[:9].isna().all()
        p = g.close.iloc[:10].to_numpy()
        assert np.isclose(g.middle.iloc[9], p.mean())
        assert np.isclose(g.upper.iloc[9], p.mean()+2*p.std())
        assert np.isclose(g.lower.iloc[9], p.mean()-2*p.std())
    plot_bollinger(bands, tmp_path)
    for name in ('bollinger_bands.png', 'bollinger_comparison.png', 'bollinger_bandwidth.png'):
        assert (tmp_path/name).stat().st_size > 0
