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
