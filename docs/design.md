# Design and traceability

## Research question
Can previous-observation cross-market returns compressed with PCA improve S&P 500 return forecasting over an S&P 500-only Ridge model?

## Pipeline
1. Read and validate Kaggle CSV (`app/data.py`): 12 specified assets, 2018 onward, no gap filling, absolute return filter <=50%.
2. Describe aligned returns (`app/statistics.py`): sample variance/covariance, Pearson correlations, sqrt(252) annualization.
3. Describe all 12 standardized PCs (`app/pca.py`): eigenvalues, eigenvectors, loadings, scores and explained variance.
4. Predict (`app/forecasting.py`): history through t-1, S&P 500 lags 1-3, rolling mean/std for previous 5 aligned returns; PCA on previous aligned observation of the other 11 instruments.
5. Evaluate expanding windows: train 55%, 70%, 85% and non-overlapping next 15% test windows. Zero return; Ridge alpha 10; PCA+Ridge with 3 PCs. Scale and fit PCA inside training windows only.
6. Report (`app/reports.py`): workbook (12 tabs) + 3 charts.

## Limits
PCA variance is not forecasting accuracy. Markets have mismatched clocks and holiday calendars; complete-case alignment reduces sample size. No significance tests or trading claims. Preprocessing choices could differ from published report outputs.

## Test evidence
`pytest -q` checks data validation, algebraic properties, temporal split, model consistency and generated artifacts using synthetic data. No dataset-specific results are hardcoded into tests.
