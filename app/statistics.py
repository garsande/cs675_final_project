"""Basic descriptive statistics across the asset-return panel."""
import numpy as np
import pandas as pd
from app.settings import Settings


def describe_returns(returns: pd.DataFrame, settings: Settings = Settings()) -> dict[str, pd.DataFrame]:
    return {
        'Statistics': pd.DataFrame({
            'mean': returns.mean(), 'variance': returns.var(ddof=1),
            'daily_std': returns.std(ddof=1),
            'annual_volatility': returns.std(ddof=1) * np.sqrt(settings.trading_days_per_year),
        }),
        'Covariance': returns.cov(),
        'Correlation': returns.corr(),
    }
