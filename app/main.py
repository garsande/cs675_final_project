"""CLI entry point: python -m app.main --csv data/yourfile.csv"""
import argparse
from app.data import load_returns
from app.statistics import describe_returns
from app.pca import analyze_pca
from app.forecasting import evaluate_forecasts
from app.reports import export_results, plot_bollinger
from app.bollinger import calculate_bands


def run(csv_path: str, output_dir: str = 'results', xgboost: bool = False, tune: bool = False, n_iter: int = 12, explain: bool = False, shap_limit: int = 100, statistical: bool = False):
    tune = tune or explain
    xgboost = xgboost or tune or statistical
    returns = load_returns(csv_path)
    tables = {'Returns': returns}
    tables.update(describe_returns(returns))
    tables.update(analyze_pca(returns))
    tables.update(evaluate_forecasts(returns))
    bands = calculate_bands(csv_path)
    if xgboost:
        from app.xgboost_model import evaluate_xgboost
        tables.update(evaluate_xgboost(returns, bands, tune=tune, n_iter=n_iter, explain=explain, shap_limit=shap_limit))
    if statistical:
        from app.statistical_tests import evaluate_statistics
        tables.update(evaluate_statistics(tables["XGB_predictions"]))
    output = export_results(tables, output_dir)
    bands.to_csv(output / "bollinger_values.csv", index=False)
    plot_bollinger(bands, output)
    if xgboost:
        from app.reports import plot_xgboost
        plot_xgboost(tables, output)
        print(tables['XGB_summary'].round(6))
    if statistical:
        from app.statistical_tests import plot_statistics
        plot_statistics(tables, output)
    if explain:
        from app.explainability import plot_shap
        plot_shap(tables["SHAP_values"], output)
    print(f'Analyzed {len(returns)} aligned return observations.')
    print('\nPCA explained variance (%):\n', tables['PCA_variance'].round(3))
    print('\nOut-of-sample model comparison:\n', tables['Model_summary'].round(6))
    print(f'\nResults written to {output.resolve()}')
    return tables


def main():
    parser = argparse.ArgumentParser(description='DS675 Global Markets PCA + Forecasting')
    parser.add_argument('--csv', required=True, help='Path to Kaggle CSV')
    parser.add_argument('--output', default='results', help='Output folder')
    parser.add_argument('--xgboost', action='store_true', help='Run extended model comparison')
    parser.add_argument("--tune", action="store_true", help="Run nested hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=12, help="Candidates per search")
    parser.add_argument("--shap", action="store_true", help="Explain selected tuned models")
    parser.add_argument("--shap-limit", type=int, default=100, help="Maximum explained observations per model/fold")
    parser.add_argument("--statistical", action="store_true", help="Evaluate paired held-out forecasts")
    args = parser.parse_args()
    run(args.csv, args.output, args.xgboost, args.tune, args.n_iter, args.shap, args.shap_limit, args.statistical)


if __name__ == '__main__':
    main()
