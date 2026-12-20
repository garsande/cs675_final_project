# CS675 project extensions: P1–P5

Five of the professor's optional projects (lecture of 9 December 2026), run on our Kaggle dataset
([Global Financial Markets Dataset](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present)).

| Notebook | Question | Answer |
|---|---|---|
| `P1_five_day_direction.ipynb` | Can 1/5/20-day returns beat "always up" over five days? | No: best +0.5 pp (not significant), 0.0 pp on non-overlapping windows |
| `P2_compressing_a_trading_day.ipynb` | Does an autoencoder reconstruct a day of 25 market returns better than PCA at the same k? | No: within ±3% of PCA at k = 1–10; worse with crypto |
| `P3_finding_groups_of_stocks.ipynb` | Do instruments with similar return histories cluster within familiar asset categories? | At 10 groups, hierarchy purity was 94.1% versus 70.6% for the autoencoder; their cross-category pairs averaged 0.465 and 0.107 test correlation, respectively. Categories use `asset_type`, not company sectors |
| `P4_recovering_missing_returns.ipynb` | Can one asset's hidden daily return be recovered from its peers' same-day returns? | Yes, partly: peer regression cuts test MAE 22% vs the sector mean (0.86 → 0.67 pp); the masked autoencoder (0.68 pp) does not beat it; the sector mean barely beats guessing 0 |
| `P5_reconstruction_error_volatility.ipynb` | Does reconstruction error add to a recent-volatility forecast of next week's volatility? | No: MAE 0.3807% → 0.3806%, p = 0.72 |

## CS675 mini project extension tasks
 1. Forecasting five-day market direction
 2. Compressing a trading day
 3. Finding groups of stocks
 4. Recovering missing or noisy returns
 5. Reconstruction error and future volatility

## Run
Colab or Jupyter, Python 3.10+:
```
pip install pandas numpy scipy scikit-learn matplotlib torch kagglehub
```

The P1, P2, P4, and P5 notebooks read `global_financial_markets_2000_Now.csv` from the working folder (or the path in the `GFM_CSV`
environment variable) and otherwise download it with `kagglehub`. Outputs go to `results_p1/`, `results_p2/`,
`results_p4/`, `results_p5/` (figures + a JSON of every number). Runtime on a 2-core CPU: P1 ≈ 3 min, P2 ≈ 10 min, P4 ≈ 15 s, P5 ≈ 1 min.
P3 reads `data/global_financial_markets_2000_Now.csv` by default (or the path in `GFM_CSV`); it uses the latest 200 complete aligned returns (100 train/100 test), treats `asset_type` as the category, and simulates data only if the CSV is missing. Tables, JSON, and plots are saved under the repository-root `results_p3/`.
P4 needs no PyTorch: its autoencoders are the course reference notebook's plain-NumPy version.

`src/` holds the same code as plain Python (`# %%` cells); `src/py2nb.py` converts it to a notebook.

## Attribution
Project specifications: CS675 course staff. Data: Belbin Beno R M (Kaggle, CC0), from Yahoo Finance.
Code drafted with the help of Claude (Anthropic), as encouraged by the professor; reviewed and run by the group.
