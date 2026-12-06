"""Matched-fold comparison of Ridge, Random Forest and XGBoost with causal features."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from app.forecasting import prepare_forecast_data, score_predictions
from app.settings import TARGET, Settings
from app.indicators import technical_indicators
from app.tuning import tune_model
import json


def evaluate_xgboost(returns, bands, settings=Settings(), tune=False, n_iter=12, explain=False, shap_limit=100):
    if n_iter < 1:
        raise ValueError("n_iter must be positive")
    if explain and not tune:
        raise ValueError("SHAP requires tuning")
    shap_rows = []
    tuning_rows = []
    data, own, other = prepare_forecast_data(returns)
    b = bands.loc[bands.symbol.eq(TARGET)].set_index('date').sort_index()
    # Strictly earlier observed close; never use target-date prices.
    # Align using a strict as-of join, including dates absent from the return panel.
    indicators = technical_indicators(b.close)
    b = b.join(indicators)
    technical = pd.merge_asof(pd.DataFrame({'date': data.index}),
        b[['bandwidth_pct', 'price_vs_mean_pct', *indicators.columns]].reset_index(), on='date',
        direction='backward', allow_exact_matches=False).set_index('date')
    data = data.join(technical).replace([np.inf, -np.inf], np.nan).dropna()
    tech = ['bandwidth_pct', 'price_vs_mean_pct']
    extra = list(indicators.columns)
    metrics, predictions, importance = [], [], []
    for fold, (start, end) in enumerate(settings.fold_boundaries, 1):
        train = data.iloc[:int(len(data)*start)]
        test = data.iloc[int(len(data)*start):int(len(data)*end)]
        if len(train)<20 or len(test)<5:
            raise ValueError('Insufficient observations for XGBoost comparison')
        scaler = StandardScaler().fit(train[other])
        pca = PCA(n_components=settings.forecast_components).fit(scaler.transform(train[other]))
        def features(frame):
            pc = pd.DataFrame(pca.transform(scaler.transform(frame[other])), index=frame.index,
                              columns=[f'PC{i+1}' for i in range(settings.forecast_components)])
            base = frame[own]
            cross = pd.concat([base, pc], axis=1)
            return base, cross, pd.concat([cross, frame[tech]], axis=1), pd.concat([base, frame[tech]], axis=1)
        a, c, d, b_only = features(train)
        at, ct, dt, bt = features(test)
        e = pd.concat([a, train[extra]], axis=1)
        et = pd.concat([at, test[extra]], axis=1)
        f = pd.concat([d, train[extra]], axis=1)
        ft = pd.concat([dt, test[extra]], axis=1)
        methods = {'Zero return': np.zeros(len(test))}
        for name, x, xt in [('Single-asset Ridge',a,at), ('PCA + Ridge',c,ct)]:
            s = StandardScaler().fit(x)
            methods[name] = Ridge(alpha=settings.ridge_alpha).fit(s.transform(x),train.target).predict(s.transform(xt))
        for name, x, xt in [('XGBoost returns',a,at), ('XGBoost PCA',c,ct), ('XGBoost PCA Bollinger',d,dt), ('XGBoost Bollinger',b_only,bt), ('XGBoost indicators',e,et), ('XGBoost all features',f,ft)]:
            model = XGBRegressor(objective='reg:squarederror', n_estimators=200, max_depth=3,
                learning_rate=.03, subsample=.8, colsample_bytree=.8, reg_alpha=.1,
                reg_lambda=1., random_state=2938, n_jobs=1, importance_type='gain', tree_method='hist')
            model.fit(x, train.target)
            methods[name] = model.predict(xt)
            importance.extend(dict(fold=fold, model=name, feature=f, gain=float(v)) for f,v in zip(x.columns,model.feature_importances_))
        for name, x, xt in [('Random Forest returns',a,at), ('Random Forest PCA',c,ct),
                            ('Random Forest Bollinger',b_only,bt), ('Random Forest PCA Bollinger',d,dt), ('Random Forest indicators',e,et), ('Random Forest all features',f,ft)]:
            model = RandomForestRegressor(n_estimators=200, max_depth=5,
                min_samples_leaf=10, max_features=0.8, random_state=2938, n_jobs=1)
            model.fit(x, train.target)
            methods[name] = model.predict(xt)
            importance.extend(dict(fold=fold, model=name, feature=f, gain=float(v))
                              for f,v in zip(x.columns,model.feature_importances_))
        if tune:
            for name in list(methods):
                if not name.startswith(('XGBoost', 'Random Forest')):
                    continue
                direct = list(own)
                if 'Bollinger' in name or 'all features' in name:
                    direct += tech
                if 'indicators' in name or 'all features' in name:
                    direct += extra
                cross = list(other) if 'PCA' in name or 'all features' in name else []
                estimator = (XGBRegressor(objective='reg:squarederror', tree_method='hist',
                    random_state=2938, n_jobs=1) if name.startswith('XGBoost') else
                    RandomForestRegressor(random_state=2938, n_jobs=1))
                pred, cv_rmse, params, fitted = tune_model(estimator, train, test, direct, cross,
                                                  settings.forecast_components, n_iter, return_pipeline=True)
                if explain:
                    from app.explainability import SELECTED, explain_fold
                    if name in SELECTED:
                        shap_rows.append(explain_fold(fitted, test, direct, cross, settings.forecast_components, fold, name + " tuned", shap_limit))
                methods[name + ' tuned'] = pred
                tuning_rows.append(dict(fold=fold, model=name + ' tuned',
                    inner_cv_RMSE=cv_rmse, best_params=json.dumps(params, sort_keys=True)))
        for name, pred in methods.items():
            score = score_predictions(test.target,pred)
            if name=='Zero return': score['direction_accuracy_pct']=np.nan
            metrics.append(dict(fold=fold,model=name,test_start=test.index.min(),test_end=test.index.max(),**score))
            predictions.append(pd.DataFrame(dict(date=test.index,fold=fold,model=name,actual=test.target.to_numpy(),predicted=pred)))
    m = pd.DataFrame(metrics)
    result = {'Technical_indicators':indicators, 'XGB_fold_metrics':m, 'XGB_summary':m.groupby('model',sort=False)[['RMSE','MAE','direction_accuracy_pct']].mean(),
            'XGB_predictions':pd.concat(predictions,ignore_index=True), 'XGB_importance':pd.DataFrame(importance).loc[lambda f: f.model.str.startswith('XGBoost')],
            'RF_importance':pd.DataFrame(importance).loc[lambda f: f.model.str.startswith('Random Forest')].rename(columns={'gain':'impurity_importance'})}

    if tune:
        result['Tuning_parameters'] = pd.DataFrame(tuning_rows)
        summary = result['XGB_summary']
        pairs = []
        for name in summary.index:
            if name.endswith(' tuned'):
                base = name[:-6]
                before, after = summary.loc[base, 'RMSE'], summary.loc[name, 'RMSE']
                pairs.append(dict(model=base, untuned_RMSE=before, tuned_RMSE=after,
                                  improvement_pct=100*(before-after)/before if before else np.nan))
        result['Tuning_comparison'] = pd.DataFrame(pairs)
    if shap_rows:
        from app.explainability import summarize_shap
        result["SHAP_values"] = pd.concat(shap_rows, ignore_index=True)
        result["SHAP_importance"] = summarize_shap(result["SHAP_values"])
    return result
