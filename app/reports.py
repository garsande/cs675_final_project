"""Only this module writes results, charts, and Excel files."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export_results(tables: dict[str, pd.DataFrame], output_dir: str | Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output / 'financial_market_analysis.xlsx', engine='openpyxl') as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name)
    corr = tables['Correlation']
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=50, ha='right')
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(im, ax=ax, label='Pearson correlation')
    ax.set_title('Aligned daily return correlations')
    fig.tight_layout()
    fig.savefig(output / 'correlation.png', dpi=300)
    plt.close(fig)
    explained = tables['PCA_variance']
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(explained.index, explained.explained_percent, label='Individual variance')
    ax.plot(explained.index, explained.cumulative_percent, marker='o', label='Cumulative variance')
    ax.set_ylabel('Explained variance (%)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'pca_variance.png', dpi=300)
    plt.close(fig)
    metrics = tables['Fold_metrics']
    ax = metrics.pivot(index='fold', columns='model', values='RMSE').plot.bar(figsize=(9, 5))
    ax.set_ylabel('RMSE (decimal return units)')
    ax.set_title('Chronological test-fold prediction errors')
    ax.figure.tight_layout()
    ax.figure.savefig(output / 'forecast_rmse.png', dpi=300)
    plt.close(ax.figure)
    return output


def plot_bollinger(bands, output_dir, display_days=180):
    """Show individual native prices and comparable rebased price/band overlays."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(bands.date.max()) - pd.Timedelta(days=int(display_days))
    recent = bands.loc[bands.date.ge(cutoff)].dropna(subset=['middle'])
    groups = list(recent.groupby('symbol', sort=False))
    if not groups:
        raise ValueError('No complete bands in display period')
    fig, axes = plt.subplots(len(groups), 1, figsize=(12, 3*len(groups)), squeeze=False)
    for ax, (symbol, g) in zip(axes[:, 0], groups):
        x = g.date.to_numpy()
        ax.plot(x, g.close, label='Close')
        ax.plot(x, g.middle, label='10-observation mean', linestyle='--')
        ax.fill_between(x, g.lower.to_numpy(), g.upper.to_numpy(), alpha=.18, label='±2 standard deviations')
        ax.set_title(symbol); ax.legend(loc='upper left'); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'bollinger_bands.png', dpi=200); plt.close(fig)
    # Use a shared observed starting date, but retain each market's own rolling window.
    common = set.intersection(*(set(g.date) for _, g in groups))
    if not common:
        raise ValueError('No shared starting date for comparison')
    base_date = min(common)
    fig, ax = plt.subplots(figsize=(13, 7))
    for symbol, g in groups:
        base = g.loc[g.date.eq(base_date), 'close'].iloc[0]
        g = g.loc[g.date.ge(base_date)]
        line, = ax.plot(g.date, 100*g.close/base, label=symbol)
        ax.plot(g.date, 100*g.middle/base, color=line.get_color(), linestyle='--', alpha=.7)
        ax.fill_between(g.date.to_numpy(), (100*g.lower/base).to_numpy(), (100*g.upper/base).to_numpy(), color=line.get_color(), alpha=.07)
    ax.set_title('Cross-market prices and 10-observation Bollinger bands (rebased)')
    ax.set_ylabel('Index (common starting date = 100)'); ax.legend(ncol=3); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'bollinger_comparison.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5))
    for symbol, g in groups:
        ax.plot(g.date, g.bandwidth_pct, label=symbol)
    ax.set_title('Relative Bollinger band width'); ax.set_ylabel('Band width / rolling mean (%)'); ax.legend(ncol=3); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'bollinger_bandwidth.png', dpi=200); plt.close(fig)


def plot_xgboost(tables, output):
    output = Path(output)
    for metric in ['RMSE', 'MAE', 'direction_accuracy_pct']:
        ax = tables['XGB_summary'][metric].dropna().plot.bar(figsize=(13,7), rot=35)
        ax.set_ylabel(metric); ax.set_title('Matched chronological folds: '+metric)
        ax.figure.tight_layout(); ax.figure.savefig(output/f'xgb_{metric}.png',dpi=200); plt.close(ax.figure)
    imp = tables['XGB_importance'].query("model == 'XGBoost PCA Bollinger'")
    ax = imp.groupby('feature').gain.mean().sort_values().plot.barh(figsize=(9,6))
    ax.set_xlabel('Mean normalized gain'); ax.figure.tight_layout()
    ax.figure.savefig(output/'xgb_importance.png',dpi=200); plt.close(ax.figure)
    p = tables['XGB_predictions'].query("model == 'XGBoost PCA Bollinger'").sort_values('date')
    ax = p.set_index('date')[['actual','predicted']].plot(figsize=(12,5))
    ax.set_ylabel('Return'); ax.figure.tight_layout(); ax.figure.savefig(output/'xgb_predictions.png',dpi=200); plt.close(ax.figure)

    if 'RF_importance' in tables:
        imp = tables['RF_importance'].query("model == 'Random Forest PCA Bollinger'")
        ax = imp.groupby('feature').impurity_importance.mean().sort_values().plot.barh(figsize=(9,6))
        ax.set_xlabel('Mean normalized impurity importance')
        ax.set_title('Random Forest PCA + Bollinger')
        ax.figure.tight_layout(); ax.figure.savefig(output/'rf_importance.png',dpi=200); plt.close(ax.figure)
        p = tables['XGB_predictions'].query("model == 'Random Forest PCA Bollinger'").sort_values('date')
        ax = p.set_index('date')[['actual','predicted']].plot(figsize=(12,5))
        ax.set_ylabel('Return'); ax.figure.tight_layout(); ax.figure.savefig(output/'rf_predictions.png',dpi=200); plt.close(ax.figure)

    if 'Technical_indicators' in tables:
        t = tables['Technical_indicators'].dropna().tail(180)
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        axes[0].plot(t.index, t.rsi_14, label='RSI (14)')
        for level in (30, 70):
            axes[0].axhline(level, linestyle='--', alpha=.5)
        axes[0].set_ylim(0, 100)
        t[['macd_pct','macd_signal_pct','macd_hist_pct']].plot(ax=axes[1])
        t[['momentum_5_pct','momentum_10_pct','momentum_20_pct']].plot(ax=axes[2])
        for ax in axes:
            ax.legend(); ax.grid(alpha=.2)
        axes[1].set_ylabel('% of close'); axes[2].set_ylabel('Return (%)')
        fig.suptitle('S&P 500 technical indicators — last 180 observations')
        fig.tight_layout(); fig.savefig(output/'technical_indicators.png', dpi=200); plt.close(fig)

    if 'Tuning_comparison' in tables:
        t = tables['Tuning_comparison'].set_index('model')
        ax = t[['untuned_RMSE','tuned_RMSE']].plot.barh(figsize=(12,8))
        ax.set_xlabel('RMSE'); ax.set_title('Nested tuning: matched outer test folds')
        ax.figure.tight_layout(); ax.figure.savefig(output/'tuning_comparison.png',dpi=200); plt.close(ax.figure)
