"""Leakage-safe, chronological baseline/Ridge/PCA+Ridge comparison."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from app.settings import TARGET, Settings


def prepare_forecast_data(returns: pd.DataFrame):
    """Target at t; every feature comes from t-1 or earlier."""
    target = returns[TARGET]
    own = pd.DataFrame({f'lag_{i}': target.shift(i) for i in (1, 2, 3)}, index=returns.index)
    own['mean_5'] = target.shift(1).rolling(5).mean()
    own['std_5'] = target.shift(1).rolling(5).std()
    other = returns.drop(columns=TARGET).shift(1)
    all_data = pd.concat([target.rename('target'), own, other], axis=1).dropna()
    return all_data, list(own.columns), list(other.columns)


def score_predictions(actual, predicted):
    a = np.asarray(actual)
    p = np.asarray(predicted)
    return {
        'RMSE': float(np.sqrt(mean_squared_error(a, p))),
        'MAE': float(mean_absolute_error(a, p)),
        'direction_accuracy_pct': float(100 * np.mean(np.sign(a) == np.sign(p))),
    }


def evaluate_forecasts(returns: pd.DataFrame, settings: Settings = Settings()) -> dict[str, pd.DataFrame]:
    data, own_columns, other_columns = prepare_forecast_data(returns)
    n = len(data)
    metrics, predictions, fold_weights = [], [], []
    for fold, (start, end) in enumerate(settings.fold_boundaries, 1):
        train_end, test_end = int(n * start), int(n * end)
        train, test = data.iloc[:train_end], data.iloc[train_end:test_end]
        if len(train) < 20 or len(test) < 5:
            raise ValueError(f'Fold {fold} is too small for reliable comparison')
        own_scaler = StandardScaler()
        own_train = own_scaler.fit_transform(train[own_columns])
        own_test = own_scaler.transform(test[own_columns])
        ridge = Ridge(alpha=settings.ridge_alpha).fit(own_train, train.target)
        cross_scaler = StandardScaler()
        cross_train = cross_scaler.fit_transform(train[other_columns])
        cross_test = cross_scaler.transform(test[other_columns])
        # Important: fit PCA on training observations only, not on test/future data.
        fold_pca = PCA(n_components=settings.forecast_components)
        pc_train = fold_pca.fit_transform(cross_train)
        pc_test = fold_pca.transform(cross_test)
        combined_scaler = StandardScaler()
        combined_train = combined_scaler.fit_transform(np.column_stack([own_train, pc_train]))
        combined_test = combined_scaler.transform(np.column_stack([own_test, pc_test]))
        extended = Ridge(alpha=settings.ridge_alpha).fit(combined_train, train.target)
        labels = [f'PC{i}' for i in range(1, settings.forecast_components + 1)]
        fold_weights.append(pd.DataFrame(fold_pca.components_.T, index=other_columns,
                                         columns=labels).assign(fold=fold))
        methods = {
            'Zero return': np.zeros(len(test)),
            'Single-asset Ridge': ridge.predict(own_test),
            'PCA + Ridge': extended.predict(combined_test),
        }
        for name, prediction in methods.items():
            score = score_predictions(test.target, prediction)
            if name == 'Zero return':
                score['direction_accuracy_pct'] = np.nan  # not a meaningful directional call
            metrics.append({'fold': fold, 'model': name,
                            'test_start': test.index.min(), 'test_end': test.index.max(), **score})
            predictions.append(pd.DataFrame({
                'date': test.index, 'fold': fold, 'model': name,
                'actual': test.target.to_numpy(), 'predicted': prediction,
            }))
    metrics_frame = pd.DataFrame(metrics)
    mean_results = metrics_frame.groupby('model', sort=False)[
        ['RMSE', 'MAE', 'direction_accuracy_pct']].mean()
    return {
        'Fold_metrics': metrics_frame, 'Model_summary': mean_results,
        'Predictions': pd.concat(predictions, ignore_index=True),
        'Forecast_PCA_weights': pd.concat(fold_weights),
    }
