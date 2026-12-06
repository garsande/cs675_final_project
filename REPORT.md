# Global Financial Markets: Statistical Analysis and Return Forecasting

**DS675 Machine Learning — Milestone 3: Existing Work and Empirical Extension**

> **Viewing tip:** Open this report on GitHub to render the mathematical equations and Mermaid diagrams. Plain-text editors may show their source notation. Numbered equations use ordinary Markdown labels for portability. All worked examples are illustrative, not additional empirical findings.

## 1. Executive summary

This project investigates whether information from global financial markets improves forecasts of S&P 500 returns. We calculate returns, variance, covariance, correlation and principal components, then compare three forecasting approaches using chronological validation.

The first three principal components explain 56.21% of standardized variation in the descriptive 12-market analysis. Adding cross-market PCA features to Ridge regression improves its reported average prediction error only marginally. A simple zero-return benchmark achieves the lowest average RMSE and MAE. The findings are therefore negative or inconclusive rather than evidence of forecasting superiority.

> **Evidence status:** Numerical results in this report are transcribed from the supplied empirical report (pages 1–5). They are not a fresh execution of the repository code. The original CSV is required to reproduce them.

## 2. Research objective

**Research question:** Do previous-observation cross-market returns, summarized using Principal Component Analysis (PCA), improve next-observation S&P 500 return forecasts compared with using only S&P 500 history?

In simple terms, if we know how gold, oil, currencies and overseas stock markets moved previously, can we predict the next observed S&P 500 return more accurately?

## 3. Dataset and preprocessing

Source: [Global Financial Markets Dataset — Belbin Beno R M (Kaggle)](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present).

| Property | Reported snapshot |
|---|---:|
| Records | 191,607 |
| Instruments | 34 |
| Columns | 10 |
| Original date range | 2000-01-03 to 2026-10-29 |
| Selected instruments | 12 |
| Aligned return observations | 1,694 |
| Aligned date range | 2018-01-05 to 2026-10-29 |

The dataset includes date, symbol, open, high, low, close, volume, asset name, asset type and region. The original snapshot had no missing cells or duplicate `(date, symbol)` keys, although that does not guarantee economically valid prices.

| Category | Instrument | Symbol |
|---|---|---|
| Stock index | S&P 500 | `^GSPC` |
| Stock index | NASDAQ | `^IXIC` |
| Stock index | DAX | `^GDAXI` |
| Stock index | FTSE | `^FTSE` |
| Stock index | Nikkei 225 | `^N225` |
| Stock index | Hang Seng | `^HSI` |
| Commodity | Gold | `GC=F` |
| Commodity | Crude oil | `CL=F` |
| Commodity | Copper | `HG=F` |
| Currency | EUR/USD | `EURUSD=X` |
| Currency | GBP/USD | `GBPUSD=X` |
| Currency | JPY/USD | `JPYUSD=X` |

Preprocessing steps:

1. Select the 12 instruments and observations from 2018 onward.
2. Pivot closing prices by date and symbol; sort chronologically.
3. Calculate close-to-close percentage returns without forward-filling missing prices.
4. Retain rows with complete observed returns across all 12 instruments.
5. Exclude joint rows where any absolute return exceeds 50%.

Different markets have different holidays and closing times. Common-date alignment simplifies analysis but discards observations and does not resolve intraday timing differences.

## 4. Statistical analysis

### 4.1 Returns

Returns allow us to compare instruments with different price levels.

**Equation 1.**

$$
\boxed{r_t = \frac{P_t-P_{t-1}}{P_{t-1}}}
$$

Here, $P_t$ is the current closing price and $P_{t-1}$ is the previous closing price.

For example, a price increase from 100 to 102 produces a return of 2%, or 0.02 in decimal form.

### 4.2 Variance, standard deviation and volatility

Variance measures how much returns fluctuate around their average. Standard deviation is the square root of variance and expresses fluctuation in the same units as returns.

**Equation 2.**

$$
\boxed{s^2=\frac{\sum_{i=1}^{n}(r_i-\bar{r})^2}{n-1},\qquad s=\sqrt{s^2}}
$$

| Symbol | Meaning |
|---|---|
| $r_i$ | Return at observation $i$ |
| $\bar{r}$ | Mean return |
| $n$ | Number of observations |
| $s^2$ | Sample variance |
| $s$ | Sample standard deviation |

Annualized volatility uses the conventional approximation:

**Equation 3.**

$$
\boxed{s_{annual}=s\sqrt{252}}
$$

Here, 252 is the approximate number of US stock-market trading days per year. This is not a realized annual return.

| Instrument | Daily variance | Daily standard deviation | Annualized volatility |
|---|---:|---:|---:|
| S&P 500 | 0.0001509 | 1.23% | 19.5% |
| NASDAQ | 0.0002243 | 1.50% | 23.8% |
| DAX | 0.0001415 | 1.19% | 18.9% |
| FTSE | 0.0000937 | 0.97% | 15.4% |
| Gold | 0.0001262 | 1.12% | 17.8% |
| Crude oil | 0.0009053 | 3.01% | 47.8% |
| EUR/USD | 0.0000207 | 0.46% | 7.2% |
| JPY/USD | 0.0000561 | 0.75% | 11.9% |

Among the eight instruments tabulated in the original report, crude oil exhibits the greatest volatility and EUR/USD the lowest. The full 12-instrument statistics can be generated by the repository.

### 4.3 Covariance and correlation

Covariance measures whether two returns tend to move together. Correlation standardizes covariance to a scale from -1 to +1.

**Equation 4.**

$$
\boxed{\mathrm{Cov}(X,Y)=\frac{\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})}{n-1}}
$$

**Equation 5.**

$$
\boxed{\rho_{X,Y}=\frac{\mathrm{Cov}(X,Y)}{s_X\,s_Y}}
$$

| Symbol | Meaning |
|---|---|
| $x_i, y_i$ | Paired returns of instruments X and Y |
| $\bar{x}, \bar{y}$ | Mean returns |
| $s_X, s_Y$ | Sample standard deviations |
| $n$ | Number of paired observations |
| $\rho_{X,Y}$ | Pearson correlation coefficient |

**Worked example (illustrative):** X has returns of 1%, 2%, 3%; Y has returns of 2%, 4%, 6%. Their sample covariance is 0.0002 in decimal-return units, and their correlation is +1.

```mermaid
flowchart LR
 A[Paired returns] --> B[Center around means]
 B --> C[Multiply paired deviations]
 C --> D[Sample covariance]
 D --> E[Divide by both standard deviations]
 E --> F[Correlation: -1 to +1]
```

Positive correlation indicates co-movement; negative correlation indicates opposite movement; zero indicates no linear relationship. Both matrices have 12 rows and 12 columns because every instrument is compared with every other instrument. The correlation matrix diagonal is 1; the covariance matrix diagonal contains the individual variances.

The original heatmap (page 2) shows strong positive co-movement between S&P 500 and NASDAQ and between major European stock indices. Correlation is not causation and may change over time.

## 5. Principal Component Analysis (PCA)

PCA summarizes related variables into new weighted combinations called principal components. Imagine 12 news channels reporting overlapping information: PCA creates summaries of the largest patterns rather than requiring us to examine every channel separately.

### 5.1 Standardization and mathematical interpretation

Before PCA, standardize returns so that high-volatility instruments do not automatically dominate.

**Equation 6.**

$$
\boxed{z=\frac{x-\mu}{\sigma}}
$$

Here, $x$ is a return, $\mu$ is its fitting-sample mean and $\sigma$ is its fitting-sample standard deviation. Eigenvectors define component directions and weights; eigenvalues quantify variance along those directions. A component score is the weighted sum of standardized returns for one observation:

**Equation 7.**

$$
\boxed{PC_k=\sum_{j=1}^{12}w_{jk}z_j}
$$

| Symbol | Meaning |
|---|---|
| $PC_k$ | Score of component k |
| $w_{jk}$ | Eigenvector weight for instrument j in component k |
| $z_j$ | Standardized return of instrument j |

```mermaid
flowchart LR
 A[12 market returns] --> B[Standardization]
 B --> C[PCA: orthogonal directions]
 C --> D[PC1: 27.98%]
 C --> E[PC2: 17.17%]
 C --> F[PC3: 11.06%]
 D --> G[56.21% retained variance]
 E --> G
 F --> G
```

Components are orthogonal and their scores are uncorrelated in the fitting sample. Component signs are arbitrary.

### 5.2 What are PC1 through PC12?

PC1 captures the largest direction of variation, PC2 the next-largest orthogonal direction, and so on through PC12. They are **not** individual financial instruments.

| Component | Eigenvalue | Explained variance | Cumulative variance |
|---|---:|---:|---:|
| PC1 | 3.360 | 27.98% | 27.98% |
| PC2 | 2.062 | 17.17% | 45.15% |
| PC3 | 1.328 | 11.06% | 56.21% |
| PC4 | 1.190 | 9.91% | 66.12% |
| PC5 | 0.944 | 7.86% | 73.98% |
| PC6–PC12 combined | Not tabulated | 26.02% | 100% |

PC1 has its largest absolute coefficients for DAX, S&P 500, FTSE and NASDAQ, suggesting a shared stock-market pattern. PC2 and PC3 capture different patterns; their economic meanings cannot be confirmed without their actual weights. PC4 through PC12 capture progressively smaller directions of variation. Individual values for PC6–PC12 are not tabulated in the source report; the code calculates them.

**Illustrative example (not fitted weights):** If four standardized stock-market returns have weights of 0.5 each, a component could be written as `PC1 = 0.5*z_SP500 + 0.5*z_NASDAQ + 0.5*z_DAX + 0.5*z_FTSE`. If all four standardized returns increase, this illustrative component increases.

### 5.3 Why three components?

In the descriptive analysis, PC1–PC3 retain 56.21% of standardized variation while reducing 12 variables to three (75% fewer variables). The remaining 43.79% of variance is omitted. Three components were selected in advance, not optimized for forecasting. Capturing variance does not guarantee predictive usefulness.

### 5.4 Descriptive PCA versus forecasting PCA

| Aspect | Descriptive PCA | Forecasting PCA |
|---|---|---|
| Inputs | All 12 instruments | Other 11 instruments, excluding S&P 500 |
| Fit | Full aligned sample | Training window only |
| Components | All 12 calculated | Three retained |
| Purpose | Understand market relationships | Add lagged cross-market predictors |

The reported 56.21% applies to descriptive PCA, not necessarily to the three forecasting components.

## 6. Forecasting experiment

The target is the S&P 500 return at aligned observation `t`, which may not be the next calendar or trading day. Predictors use only previous aligned observations.

| Feature | Description |
|---|---|
| Lag 1, 2, 3 | Previous three S&P 500 returns |
| Mean 5 | Mean of previous five S&P 500 returns |
| Std 5 | Standard deviation of previous five S&P 500 returns |
| PC1, PC2, PC3 | PCA scores from previous aligned returns of the other 11 markets (extended model only) |

### 6.1 Models

- **Zero return:** Predict 0% change for every observation; a simple benchmark.
- **Single-asset Ridge:** Use the five historical S&P 500 features.
- **PCA + Ridge:** Use the five historical features plus three cross-market PCA scores.

Ridge regression is linear regression with a penalty on large coefficients, reducing the risk of overfitting. Alpha is fixed at 10.

**Equation 8.**

$$
\boxed{\min_{\beta_0,\beta}\sum_i(y_i-\beta_0-x_i^T\beta)^2+10\sum_j\beta_j^2}
$$

| Symbol | Meaning |
|---|---|
| $y_i$ | Actual target return |
| $x_i$ | Predictor vector |
| $\beta_0$ | Intercept |
| $\beta$ | Regression coefficients |
| 10 | Fixed regularization strength |

```mermaid
flowchart LR
 A[Historical return features] --> C[Ridge regression]
 B[Lagged cross-market PCA scores] --> C
 C --> D[Predicted return]
 C --> E[Penalty on large coefficients]
```

### 6.2 Chronological validation

| Fold | Training positions | Testing positions | Reported test dates |
|---|---|---|---|
| 1 | First 55% | Next 15% | 2022-11-18 to 2024-03-06 |
| 2 | First 70% | Next 15% | 2024-03-07 to 2025-07-10 |
| 3 | First 85% | Final 15% | 2025-07-11 to 2026-10-29 |

Percentages are approximate. Test periods do not overlap. Scaling and forecasting PCA are fitted only on training data and then applied to test data. This avoids fitting preprocessing transformations on future observations. No random shuffling is used.

## 7. Results and interpretation

### 7.1 Evaluation metrics

RMSE (root mean squared error) penalizes large errors more heavily. MAE (mean absolute error) measures the average absolute prediction error. Lower values are better for both. Directional accuracy measures the percentage of predictions with the correct return sign.

**Equation 9.**

$$
\boxed{RMSE=\sqrt{\frac{1}{n}\sum_i(y_i-\hat{y}_i)^2}}
$$

**Equation 10.**

$$
\boxed{MAE=\frac{1}{n}\sum_i|y_i-\hat{y}_i|}
$$

**Equation 11.**

$$
\boxed{DA=\frac{100}{n}\sum_{i=1}^{n}\mathbf{1}[\mathrm{sign}(y_i)=\mathrm{sign}(\hat{y}_i)]}
$$

Here, $y_i$ is the actual return, $\hat{y}_i$ is the predicted return, $n$ is the number of predictions and the indicator equals 1 when the signs match.

**Worked example (illustrative):** For errors of 0.01 and -0.02, MAE is 0.015 and RMSE is approximately 0.01581.

### 7.2 RMSE by test fold

| Fold | Zero return | Single-asset Ridge | PCA + Ridge |
|---|---:|---:|---:|
| 1 | **0.008824** | 0.009119 | 0.009116 |
| 2 | 0.011401 | 0.011388 | **0.011383** |
| 3 | **0.007704** | 0.007732 | 0.007737 |

### 7.3 Average model performance

| Model | Mean RMSE | Mean MAE | Directional accuracy |
|---|---:|---:|---:|
| Zero return | **0.009310** | **0.006695** | Not meaningful |
| Single-asset Ridge | 0.009413 | 0.006793 | 53.09% |
| PCA + Ridge | 0.009412 | 0.006791 | **53.35%** |

The extended model improves mean RMSE by only 0.000001 at the reported precision and directional accuracy by 0.26 percentage points relative to single-asset Ridge. Its RMSE improvement reverses in fold 3. The zero-return benchmark has the lowest average error. No statistical significance or trading profitability has been established.

## 8. Existing work and original contribution

The earlier milestone reviewed implementations using other financial datasets:

- [Chandrasekhar — Stock-Price-Prediction](https://github.com/Chandra01951/Stock-Price-Prediction): XGBoost and LSTM price forecasting with engineered indicators and chronological splitting.
- [Stock Prediction Experiments](https://github.com/Mr-Hadoop-Hotshot/stock-prediction-experiments-arima-lstm-xgboost): ARIMA, LSTM, XGBoost and linear regression comparisons, illustrating the importance of simple models.
- [AISHDM — Stock Market Prediction](https://github.com/AISHDM/stock-market-prediction): return and direction prediction, illustrating why good price-level fit need not imply good directional performance.

Our extension combines cross-market PCA with Ridge regression and tests its incremental predictive value using a zero-return benchmark and three chronological holdouts. The contribution is the controlled empirical comparison, not a new algorithm or a claim of unprecedented research. The other developers' performance numbers were not reproduced.

## 9. Limitations and future work

- Common-date alignment reduces the sample and may introduce selection bias.
- Different closing times and lagged aligned returns can make predictors stale.
- The 50% filter may remove legitimate extreme market movements.
- The 2018 start date, three-component choice and alpha of 10 are fixed analyst choices; no hyperparameter tuning was performed.
- No confidence intervals, significance tests or trading-cost analysis establish a reliable predictive or economic advantage.

Future work could use timestamp-aware as-of joins, nested time-series validation, component-count sensitivity analysis, Random Forest and XGBoost benchmarks, regime-specific evaluation and confidence intervals for differences between models.

## 10. Reproducing the analysis

The modular repository separates data processing, statistics, PCA, forecasting and reporting. See [README.md](README.md) and [docs/design.md](docs/design.md) for setup and design details.

```bash
pip install -r requirements.txt
python -m app.main --csv data/global_financial_markets_2000_Now.csv --output results
python -m pytest
```

| Module | Responsibility |
|---|---|
| `app/settings.py` | Analysis parameters |
| `app/data.py` | CSV validation and aligned returns |
| `app/statistics.py` | Variance, volatility, covariance and correlation |
| `app/pca.py` | Eigenvalues, eigenvectors, loadings and scores |
| `app/forecasting.py` | Historical features, models and validation |
| `app/reports.py` | Workbook and chart generation |
| `app/main.py` | Analysis entry point |

Expected generated artifacts (after running with the CSV):

| Output | Description |
|---|---|
| `results/financial_market_analysis.xlsx` | Returns, statistics, matrices, PCA results, predictions and metrics |
| `results/correlation.png` | Correlation heatmap |
| `results/pca_variance.png` | Individual and cumulative explained variance |
| `results/forecast_rmse.png` | RMSE comparison across holdouts |

The Bollinger extension also uses `app/bollinger.py` and produces the additional outputs listed in Section 13.

The original data snapshot is not bundled with the project. A newer Kaggle release or implementation differences may change the numerical results. The original report refers to `build_milestone_analysis.py`; this modular repository uses `app/main.py` as its entry point instead.

## 11. Conclusion and simple verbal explanation

We studied 12 global financial instruments to understand how they move together and whether they can help predict the S&P 500. Variance measures fluctuations, correlation measures relationships and PCA summarizes common patterns. We compared a no-change forecast, Ridge regression using S&P 500 history and Ridge regression with additional PCA features. Adding PCA helped only slightly, and the simple no-change forecast had the lowest average error.

**The main lesson is that markets moving together does not necessarily mean their past movements can predict future returns.** A negative or inconclusive result is a useful research finding when the experiment is properly controlled.

## 12. Source notes

Primary source: supplied `DS675_Milestone2_Empirical_Report.docx`, internally titled *Milestone 3: Existing Work and Empirical Extension*, pages 1–5. Explanatory material is adapted from the accompanying *Global Financial Markets — Simple Explanation* and *Understanding PC1 to PC12* documents. Dataset and related developer repositories are linked in Sections 3 and 8. The report is intended for the root of the financial-markets repository; it does not modify the source code or claim a new experimental run.

## 13. Extension: 10-observation Bollinger Bands

This descriptive extension compares S&P 500, NASDAQ, DAX, gold, crude oil and EUR/USD using their own observed positive closing prices, without forward filling. For each instrument, the middle band is the mean of the latest ten observed closes (including the current close); the upper and lower bands are that mean plus or minus twice the population standard deviation (`ddof=0`). The first nine observations have no complete band. Nonpositive and missing prices are excluded; therefore ten observations need not equal ten consecutive exchange sessions. This price analysis is separate from the aligned-return forecasting sample.

### 13.1 Mathematical definitions

**Equation 12.**

$$
\boxed{M_t=\frac{1}{10}\sum_{i=0}^{9}P_{t-i}}
$$

**Equation 13.**

$$
\boxed{\sigma_t=\sqrt{\frac{1}{10}\sum_{i=0}^{9}(P_{t-i}-M_t)^2}}
$$

**Equation 14.**

$$
\boxed{U_t=M_t+2\sigma_t,\qquad L_t=M_t-2\sigma_t}
$$

**Equation 15.**

$$
\boxed{BW_t=100\frac{U_t-L_t}{M_t}}
$$

**Equation 16.**

$$
\boxed{N_t=100\frac{P_t}{P_{start}}}
$$

| Symbol | Meaning |
|---|---|
| $P_t$ | Observed closing price |
| $M_t$ | Ten-observation moving average |
| $\sigma_t$ | Rolling population standard deviation |
| $U_t, L_t$ | Upper and lower bands |
| $BW_t$ | Relative bandwidth in percent |
| $N_t$ | Normalized price |
| $P_{start}$ | Closing price on shared starting date |

**Worked example (illustrative):** If the ten-observation mean is 100 and standard deviation is 3, the upper band is 106, lower band is 94 and bandwidth is 12%.

```mermaid
flowchart TD
 A[Latest ten observed closing prices] --> B[Moving average]
 A --> C[Population standard deviation]
 B --> D[Middle band]
 B --> E[Upper and lower bands]
 C --> E
 E --> F[Relative bandwidth]
 D --> F
```

### 13.2 Interpretation and outputs

Wider bands indicate greater recent price dispersion; narrower bands indicate less dispersion. A crossing is not proof of a future reversal. Relative bandwidth is `100 * (upper - lower) / middle`. For a combined chart, prices and bands are divided by each instrument's close on a shared starting date and multiplied by 100, avoiding misleading comparisons of different price units. The chart displays the final 180 calendar days of the supplied dataset, not live prices. Bands are calculated before restricting the display period. These indicators include the current close for visualization; forecasting uses strictly earlier observations, as described below.

Generated outputs: `results/bollinger_bands.png` (individual panels), `results/bollinger_comparison.png` (combined normalized chart), `results/bollinger_bandwidth.png` (relative volatility comparison), and `results/bollinger_values.csv` (daily prices and indicators). No empirical band findings are asserted until the original CSV is run.

## XGBoost extension: nonlinear return forecasting

XGBoost builds a sequence of regularized decision trees to reduce prediction error. Unlike Ridge regression, it can represent nonlinear feature interactions.

**Equation 17. Additive tree prediction**

$$
\boxed{\hat{y}_i=\sum_{k=1}^{K} f_k(x_i)}
$$

Here, K is the number of trees, and each f represents a tree contribution (with any initial prediction absorbed into the additive representation).

The experiment compares zero return, single-asset Ridge, PCA + Ridge, XGBoost returns, XGBoost PCA, and XGBoost PCA Bollinger. The last model adds relative bandwidth and price distance from the 10-observation moving average, taken strictly before the target date. All six models are evaluated on identical eligible observations in three expanding chronological folds. PCA and scaling are fitted on training data only. Because indicator availability can change eligible dates, the new comparison may differ from the original Ridge experiment; the original results above are retained.

Initial settings: 200 trees, depth 3, learning rate 0.03, row and column sampling 0.8, L1 penalty 0.1, L2 penalty 1.0, seed 2938. These are fixed starting values, not tuned results.

Run:

```bash
python -m pip install -r requirements.txt
python -m app.main --csv data/global_financial_markets_2000_Now.csv --xgboost
```

The workbook includes XGB_fold_metrics, XGB_summary, XGB_predictions and XGB_importance. Gain importance is a model-specific measure, not a causal effect; PCA axes can differ across folds. The comparison uses RMSE, MAE and directional accuracy. The initial six-model empirical results are recorded below. RSI, MACD, SHAP and hyperparameter tuning remain future work.

### Initial six-model empirical results

Results supplied by the project author from the actual dataset run (mean fold metrics):

| Model | RMSE | MAE | Directional accuracy (%) |
|---|---:|---:|---:|
| Zero return | 0.009553 | 0.006797155 | N/A |
| Single-asset Ridge | 0.009704 | 0.006907912 | 52.0833 |
| PCA + Ridge | 0.009712 | 0.006911414 | 51.6927 |
| XGBoost returns | 0.009455 | 0.006804558 | 52.8646 |
| XGBoost PCA | 0.009666 | 0.006894283 | 51.3021 |
| XGBoost PCA Bollinger | 0.009492 | 0.006834034 | 52.0833 |

Returns-only XGBoost reduced RMSE by approximately 2.57% versus returns-only Ridge and 1.03% versus zero return, but zero return retained the lowest MAE. Adding PCA worsened all three XGBoost metrics; adding Bollinger features to the PCA model reduced RMSE by 1.80%. These small differences do not establish statistical significance or trading profitability.

## Random Forest and feature ablation extension

Random Forest averages predictions from randomized trees trained on bootstrap samples. Unlike sequential boosting, the trees are fitted independently.

**Equation 18. Random Forest prediction**

$$
\boxed{\hat{y}(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x)}
$$

Here B is the number of trees and each T is an individual regression tree. For example, three illustrative tree predictions of 0.002, -0.001 and 0.005 average to 0.002.

```mermaid
flowchart TD
 A[Training observations] --> B[Bootstrap sample 1]
 A --> C[Bootstrap sample 2]
 A --> D[Bootstrap sample B]
 B --> E[Tree 1]
 C --> F[Tree 2]
 D --> G[Tree B]
 E --> H[Average prediction]
 F --> H
 G --> H
```

The extension retains the original six models and adds XGBoost Bollinger and four Random Forest variants: returns, PCA, Bollinger, and PCA Bollinger. All use the same eligible observations and folds. Random Forest settings are fixed: 200 trees, maximum depth 5, minimum leaf size 10, feature fraction 0.8, bootstrap enabled, seed 2938. These settings are not optimized. PCA and scaling remain training-only; technical features use strictly earlier prices.

The four feature sets permit paired comparisons of adding PCA with or without Bollinger features and adding Bollinger features with or without PCA. Compare algorithms on identical feature sets. The existing `--xgboost` flag now runs all 11 models; `XGB_summary`, `XGB_fold_metrics`, and `XGB_predictions` retain their names for compatibility and include Random Forest. `RF_importance` contains impurity-based importance, distinct from XGBoost gain; neither is causal and their magnitudes should not be compared directly. New charts are `rf_importance.png` and `rf_predictions.png`; existing metric charts now include all models.

**Results pending:** the five additional models require a run on the original CSV. Do not infer their performance from synthetic tests. Compare fold-level errors and consider a majority-direction benchmark and statistical testing before drawing stronger conclusions.

## Technical indicator extension: RSI, MACD and momentum

The next experiment adds four model configurations: XGBoost indicators, XGBoost all features, Random Forest indicators and Random Forest all features. The indicators-only configurations also retain historical return features; all-features configurations additionally retain PCA and Bollinger features.

### RSI (14 observations)

$$
RSI_t=100\frac{G_t}{G_t+L_t}
$$

Here G and L are simple 14-observation averages of positive price changes and absolute negative price changes. This is the simple rolling RSI variant, not Wilder smoothing. A flat window is assigned 50.

### MACD (12, 26, 9)

$$
MACD_t=EMA_{12,t}-EMA_{26,t}
$$

$$
S_t=EMA_9(MACD)_t
$$

The histogram is MACD minus its signal. All three values are divided by the current close and multiplied by 100 for scale comparability.

### Momentum

$$
M_{k,t}=100\left(\frac{P_t}{P_{t-k}}-1\right)
$$

The windows are 5, 10 and 20 observed closes. Indicators are calculated on the S&P 500 price history, then joined to target dates using strictly earlier observations. No future observations are used. All 15 models are evaluated on the same eligible rows, with three expanding chronological folds. The MACD warm-up removes additional initial rows, so the earlier 11-model results must be recomputed rather than directly compared across experiments.

Run `python -m app.main --csv data/global_financial_markets_2000_Now.csv --xgboost`. The workbook includes `Technical_indicators` and the expanded `XGB_summary`; the new `technical_indicators.png` shows RSI, normalized MACD and momentum. Empirical results are pending the dataset run. No claim of improved accuracy is made.

## Extended ensemble results (15 models)

The user-run dataset experiment produced the following mean outer-fold metrics. These replace the pending status for the technical-indicator experiment above.

| Model | RMSE | MAE | Direction (%) |
|---|---:|---:|---:|
| Zero return | .009505 | .006759 | N/A |
| Single-asset Ridge | .009655 | .006868 | 53.29173 |
| PCA + Ridge | .009659 | .006874 | 52.89699 |
| XGBoost returns | .009434 | .006758 | 51.70604 |
| XGBoost PCA | .009539 | .006824 | 50.25935 |
| XGBoost PCA Bollinger | .009370 | .006771 | 53.94686 |
| XGBoost Bollinger | .009322 | .006752 | 51.96695 |
| XGBoost indicators | .009424 | .006776 | 51.05091 |
| XGBoost all features | .009406 | .006787 | 52.89336 |
| Random Forest returns | .009441 | .006765 | 53.28758 |
| Random Forest PCA | .009484 | .006773 | 53.41882 |
| Random Forest Bollinger | .009397 | .006762 | 53.41882 |
| Random Forest PCA Bollinger | .009427 | .006759 | 53.55109 |
| Random Forest indicators | .009407 | .006750 | 53.15894 |
| Random Forest all features | .009395 | .006742 | 52.89544 |

XGBoost Bollinger reduced RMSE by approximately 1.93% relative to zero return. Random Forest all features had the lowest MAE; XGBoost PCA Bollinger had the highest directional accuracy. PCA alone worsened RMSE for all three algorithms. Differences are modest and statistical significance is not established.

## Nested hyperparameter optimization

Each of the twelve ensemble configurations receives a separate randomized search within each of three outer training windows. Three expanding inner splits select parameters by mean validation RMSE. A scikit-learn pipeline fits cross-market standardization and PCA separately inside each inner training split, then refits on the full outer training window. The outer test data are not used for parameter selection. All 27 configurations share the same eligible observations and outer folds. Earlier test results informed this extension, so the outer results are exploratory rather than a completely untouched final holdout.

Default: 12 candidates per search, seed 2938, one worker. XGBoost searches tree count, depth, learning rate, row and column sampling, L1/L2 penalties and minimum child weight. Random Forest searches tree count, depth, minimum leaf and split sizes and feature fraction.

```bash
python -m app.main --csv data/global_financial_markets_2000_Now.csv --tune --n-iter 12 --output results_tuned
```

The `--tune` flag enables the ensemble experiment automatically. Without it, `--xgboost` retains the 15-model experiment. `Tuning_parameters` records each fold's selected parameters and inner validation RMSE; `Tuning_comparison` records paired mean outer RMSE and percentage improvement. `tuning_comparison.png` visualizes paired errors. Existing importance sheets remain for untuned models only.

Tuned empirical results are pending. The full synthetic test suite did not finish within the execution time available; do not treat this extension as fully verified until local tests complete.

## Hyperparameter optimization: empirical results

The supplied 27-model experiment showed RMSE improvement in 8 of 12 tuned configurations and directional improvement in 11 of 12. XGBoost Bollinger tuned achieved RMSE 0.009269646 (approximately 2.48% below the zero-return benchmark of 0.009505). XGBoost returns tuned achieved the lowest reported MAE (0.006664). Random Forest PCA tuned achieved the highest reported directional accuracy (55.2654%), essentially tied with XGBoost all features tuned (55.2649%). These are exploratory results, not independent evidence of statistical significance or profitability.

## SHAP explainability

TreeSHAP decomposes each fitted tree ensemble prediction into its expected value and feature contributions:

$$
\boxed{f(x)=\phi_0+\sum_{j=1}^{p}\phi_j}
$$

The implementation explains six selected tuned configurations using their refitted outer-training pipelines and up to 100 evenly spaced held-out observations per fold. Tree-path-dependent SHAP uses training path statistics rather than a separate background dataset. The transformed PCA coordinates are explained, not the original market instruments. PCA loadings and signs can vary across folds, so importance is reported separately by fold. SHAP measures model attribution, not causal effects.

Global importance within each fold is calculated as:

$$
\boxed{I_j=\frac{1}{n}\sum_{i=1}^{n}|\phi_{ij}|}
$$

The workbook includes `SHAP_values` and `SHAP_importance`; plots include beeswarm, importance, waterfall (last sampled observation), and dependence (highest mean absolute attribution) for each selected model and fold. The implementation checks that contributions plus the baseline reconstruct the prediction. Actual SHAP results remain pending execution on the financial dataset.

Install `shap==0.50.0` in a compatible Python environment and run:

```bash
python -m app.main --csv data/global_financial_markets_2000_Now.csv --shap --n-iter 12 --shap-limit 100 --output results_shap
```

The command repeats nested tuning; use the same dataset, software versions and search settings as the prior experiment for comparability. Two synthetic additivity tests passed; the full financial pipeline has not been rerun here.

## Final SHAP and statistical evaluation

The full uploaded workbook contains 27 models, 760 matched held-out dates, 1,800 SHAP explanations and 18,300 feature contributions. The final evaluation uses recorded forecasts without retraining. The primary loss differential is squared zero-return error minus squared model error. The Diebold–Mariano-style statistic uses Bartlett-weighted Newey–West long-run variance and two-sided normal p-values, with lag 5 primary and lags 0 and 10 sensitivity checks. Holm adjustment is applied separately to the 26 comparisons at each lag.

$$
\boxed{d_t=y_t^2-(y_t-\hat y_t)^2}
$$

Paired circular block bootstrap (2,000 replicates, block length 10, seed 2938) resamples within each outer fold and estimates pointwise 95% percentile intervals for pooled RMSE reduction and directional accuracy difference versus always-up. Pooled RMSE differs from the earlier equally weighted mean of fold RMSEs. Rolling RMSE uses 60 aligned observations, including across adjacent fold boundaries. Always-up predicts a strictly positive sign; zero actual returns count as incorrect for that benchmark.

| Model | Pooled RMSE | RMSE reduction | 95% interval (approx.) |
|---|---:|---:|---:|
| XGBoost Bollinger tuned | .009336 | .000268 | [-.000032, .000726] |
| XGBoost returns tuned | .009351 | .000253 | [-.000030, .000657] |
| Random Forest Bollinger tuned | .009352 | .000251 | [-.000117, .000826] |

No model has a strictly positive RMSE-reduction interval or directional improvement interval. Minimum unadjusted p-values at lags 0, 5 and 10 are .136543, .174697 and .143610; all Holm-adjusted p-values equal 1. Always-up pooled accuracy is 55%; Random Forest PCA tuned and XGBoost all features tuned both achieve 55.2632%. The evidence does not establish superior expected forecasting loss or directional accuracy. These results are exploratory: the same outer test periods informed model development, the HAC test is asymptotic, and the bootstrap intervals are conditional on recorded forecasts, not simultaneous or inclusive of model-fitting uncertainty. No profitability claim is made.

Run the standalone evaluator without repeating tuning:

```bash
python -m app.statistical_tests --workbook results_shap_final/financial_market_analysis.xlsx --output results_statistics
```

Alternatively add `--statistical` to the existing full pipeline command. The standalone evaluator produces `statistical_evaluation.xlsx` and four graphs. Two new synthetic tests passed and the standalone evaluator ran successfully on the uploaded full workbook. The complete CSV-to-report pipeline was not rerun here.
