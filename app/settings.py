"""Single source of truth for experiment decisions."""
from dataclasses import dataclass

SYMBOLS = (
    '^GSPC', '^IXIC', '^GDAXI', '^FTSE', '^N225', '^HSI',
    'GC=F', 'CL=F', 'HG=F', 'EURUSD=X', 'GBPUSD=X', 'JPYUSD=X',
)
TARGET = '^GSPC'

@dataclass(frozen=True)
class Settings:
    start_date: str = '2018-01-01'
    absolute_return_limit: float = 0.50
    trading_days_per_year: int = 252
    forecast_components: int = 3
    ridge_alpha: float = 10.0
    fold_boundaries: tuple[tuple[float, float], ...] = (
        (0.55, 0.70), (0.70, 0.85), (0.85, 1.0)
    )
