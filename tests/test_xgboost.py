from app.xgboost_model import evaluate_xgboost
from app.bollinger import calculate_bands
from app.data import load_returns


def test_matched_folds(sample_csv):
    result = evaluate_xgboost(load_returns(sample_csv), calculate_bands(sample_csv))
    m = result['XGB_fold_metrics']
    assert len(m) == 45
    assert m.RMSE.notna().all()
    p = result['XGB_predictions']
    assert p.groupby(['fold','date']).model.nunique().eq(15).all()
    assert p.groupby(['fold','date']).actual.nunique().eq(1).all()

    assert set(m.model) == {'Zero return', 'Single-asset Ridge', 'PCA + Ridge',
        'XGBoost returns', 'XGBoost PCA', 'XGBoost PCA Bollinger', 'XGBoost Bollinger',
        'Random Forest returns', 'Random Forest PCA', 'Random Forest Bollinger',
        'Random Forest PCA Bollinger', 'XGBoost indicators', 'XGBoost all features',
        'Random Forest indicators', 'Random Forest all features'}
    assert set(result['RF_importance'].model) == {n for n in m.model if n.startswith('Random Forest')}
    for name in ['XGBoost Bollinger', 'Random Forest Bollinger']:
        imp = result['XGB_importance'] if name.startswith('XGBoost') else result['RF_importance']
        features = set(imp.loc[imp.model.eq(name), 'feature'])
        assert {'bandwidth_pct', 'price_vs_mean_pct'} <= features
        assert not any(f.startswith('PC') for f in features)
