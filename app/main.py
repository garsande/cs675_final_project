"""CLI entry point: python -m app.main --csv data/yourfile.csv"""
import argparse
from app.data import load_returns
from app.statistics import describe_returns
from app.pca import analyze_pca
from app.forecasting import evaluate_forecasts
from app.reports import export_results, plot_bollinger
from app.bollinger import calculate_bands


def run(csv_path: str, output_dir: str = 'results', xgboost: bool = False):
    returns = load_returns(csv_path)
    tables = {'Returns': returns}
    tables.update(describe_returns(returns))
    tables.update(analyze_pca(returns))
    tables.update(evaluate_forecasts(returns))
    bands = calculate_bands(csv_path)
    if xgboost:
        from app.xgboost_model import evaluate_xgboost
        tables.update(evaluate_xgboost(returns, bands))
    output = export_results(tables, output_dir)
    bands.to_csv(output / "bollinger_values.csv", index=False)
    plot_bollinger(bands, output)
    if xgboost:
        from app.reports import plot_xgboost
        plot_xgboost(tables, output)
        print(tables['XGB_summary'].round(6))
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
    args = parser.parse_args()
    run(args.csv, args.output, args.xgboost)


if __name__ == '__main__':
    main()
