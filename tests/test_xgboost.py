from app.xgboost_model import evaluate_xgboost
from app.bollinger import calculate_bands
from app.data import load_returns


def test_matched_folds(sample_csv):
    result = evaluate_xgboost(load_returns(sample_csv), calculate_bands(sample_csv))
    m = result['XGB_fold_metrics']
    assert len(m) == 18
    assert m.RMSE.notna().all()
    p = result['XGB_predictions']
    assert p.groupby(['fold','date']).model.nunique().eq(6).all()
    assert p.groupby(['fold','date']).actual.nunique().eq(1).all()
