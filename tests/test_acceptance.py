"""End-to-end artifact generation without downloading non-public data."""
from app.main import run


def test_full_pipeline_produces_report_artifacts(sample_csv, tmp_path):
    out = tmp_path / 'artifacts'
    tables = run(str(sample_csv), str(out))
    assert len(tables) == 12
    for name in ('financial_market_analysis.xlsx', 'correlation.png', 'pca_variance.png', 'forecast_rmse.png'):
        assert (out / name).exists()
        assert (out / name).stat().st_size > 0
