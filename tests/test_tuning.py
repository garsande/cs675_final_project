from app.xgboost_model import evaluate_xgboost
from app.bollinger import calculate_bands
from app.data import load_returns


def test_nested_tuning(sample_csv):
    result = evaluate_xgboost(load_returns(sample_csv), calculate_bands(sample_csv), tune=True, n_iter=1)
    assert len(result['XGB_summary']) == 27
    assert len(result['Tuning_parameters']) == 36
    assert len(result['Tuning_comparison']) == 12
    assert result['XGB_predictions'].groupby(['fold','date']).model.nunique().eq(27).all()
    assert result['XGB_predictions'].groupby(['fold','date']).actual.nunique().eq(1).all()
    assert result['Tuning_parameters'].inner_cv_RMSE.notna().all()
