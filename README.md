# Global Financial Markets — DS675 Milestone empirical analysis

A modular Python analytics repository **inspired by the organization** of [CommunityConnect](https://github.com/KKS071/communityconnect): code in `app/`, runnable code in `scripts/`, requirements/design in `docs/`, and `pytest` tests in `tests/`. This is a financial-data CLI, not an HOA API, so no web server or PostgreSQL is needed.

## Research question
Do previous-observation cross-market returns compressed by PCA improve next-observation S&P 500 return forecasts relative to S&P 500 history alone?

## Layout
```text
financial_markets_project/
├── app/
│   ├── __init__.py
│   ├── settings.py       # shared methodology settings
│   ├── data.py           # CSV validation and aligned returns
│   ├── statistics.py     # variance / covariance / correlation
│   ├── pca.py            # PC1–PC12 with eigenvalues & loadings
│   ├── forecasting.py    # baseline, Ridge, PCA+Ridge, time folds
│   ├── reports.py        # Excel & figures
│   └── main.py           # orchestration / command line
├── data/                 # place downloaded Kaggle CSV here
├── docs/design.md        # methodology & assumptions
├── scripts/demo.py       # example runner
├── tests/                # pytest unit/integration tests
├── requirements.txt
├── pytest.ini
└── README.md
```

## Install (Python 3.11+)
```bash
python3 -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Get data
Download CSV from [Global Financial Markets Dataset](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present) and save as `data/global_financial_markets_2000_Now.csv`. The sample data itself is not included.

## Run
```bash
python3 -m app.main --csv data/global_financial_markets_2000_Now.csv --output results
# or
python3 scripts/demo.py
```

## Test
```bash
python3 -m pytest
```

## Generated outputs
`results/financial_market_analysis.xlsx` includes returns, statistics, covariance, correlation, PC1–PC12 eigenvalue/variance/eigenvectors/loadings/scores, cross-market PCA weights per training fold, holdout predictions, model metrics, and summary. Charts: `correlation.png`, `pca_variance.png`, `forecast_rmse.png`.

## Important interpretation
- 12 original instruments -> 12 descriptive PCs; selecting 3 preserves about 56.21% of variance **in the reported historical snapshot**, not necessarily every dataset version.
- For forecasting, PCA is fitted only on the 11 **non-target** instruments inside each training window, using lagged values.
- Zero-return can win; no specific model is guaranteed to outperform.
- Missing trading dates, timestamps and the 50% screen are limitations rather than guarantees of data quality.
- Reported empirical metrics require the report's original snapshot; fresh Kaggle releases or changes in scaling may yield different results.
