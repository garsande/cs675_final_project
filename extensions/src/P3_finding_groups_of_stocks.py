"""
Project 3: Finding groups of stocks
===================================

Research Question:
  Do instruments with similar return histories fall into familiar asset categories?
  Which pairs from different categories keep moving together?

Overview of Methodology:
  1. Data Setup:
     - Uses 100 trading days for training and the next 100 trading days for testing
       across the instruments in the project CSV (or 500 simulated stocks if it is unavailable).
     - Each instrument's 100-day training return series is standardized (mean=0, std=1)
       so that the autoencoder focuses on return *shape/co-movement* rather than
       raw volatility differences.
  2. Autoencoder (4-bit Grouping):
     - A symmetric PyTorch MLP autoencoder compresses each 100-day history into
       4 latent values (bottleneck dimension = 4).
     - Each latent value is binarized at its training median (0 if <= median,
       1 if > median). This creates a 4-bit code yielding at most 2^4 = 16 groups.
  3. Baseline (Correlation Hierarchy):
     - Computes the pairwise Pearson correlation matrix on the training period.
     - Converts correlation to distance: d = 1 - corr.
     - Runs agglomerative hierarchical clustering (average linkage) and cuts the
       dendrogram at the *same number of occupied groups* as the autoencoder.
     - Also sweeps every feasible group count k in [2, 16] for the baseline-only
       benchmark.
  4. Out-of-Sample Evaluation (Frozen Memberships):
     - Freezes both the AE and hierarchical group assignments from training.
     - Measures:
         (a) Category purity: fraction of instruments belonging to the dominant category
             in their group.
         (b) Cross-category persistence: average test-period return correlation of
             all same-group pairs whose instruments come from *different* categories,
             along with the exact number of pairs behind each average.
  5. Optional Extension:
     - Picks the highest-correlating cross-category pair from the test period and
       plots its cumulative returns in both the training and test windows to
       visually check whether the relationship persists.
"""

import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# =============================================================================
# 1. Configuration & Reproducibility
# =============================================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

N_STOCKS = 500          # Simulation fallback only
TRAIN_DAYS = 100        # First 100 trading days used to form groups
TEST_DAYS = 100         # Next 100 trading days used to test persistence
TOTAL_DAYS = TRAIN_DAYS + TEST_DAYS

BOTTLENECK_DIM = 4      # 4 hidden values -> 4-bit code -> max 16 groups
MAX_HIERARCHY_GROUPS = 16
EPOCHS = 120            # Number of passes over the training set
BATCH_SIZE = 32         # Mini-batch size for Adam optimizer
LR = 1e-3               # Learning rate

# Use the repository CSV by default; GFM_CSV can override it.
PRICE_CSV_PATH = Path(os.environ.get(
    "GFM_CSV",
    Path(__file__).resolve().parents[2] / "data" / "global_financial_markets_2000_Now.csv",
))
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results_p3"

# Automatically use GPU if available; otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 2. Data Loading / Simulation
# =============================================================================
def generate_simulated_returns(n_stocks=500, n_days=200, seed=42):
    """
    Generates realistic daily stock returns across 10 simulated sectors.
    Return model for stock i on day t:
        r_{i,t} = beta_m * market_t + beta_s * sector_{s(i),t} + idiosyncratic_{i,t}

    To ensure there are genuinely interesting cross-category pairs to discover,
    we also inject a shared hidden factor into 3 specific cross-sector pairs.
    """
    rng = np.random.default_rng(seed)
    categories = [
        "Tech", "Healthcare", "Financials", "Energy", "Consumer_Staples",
        "Consumer_Disc", "Industrials", "Utilities", "Materials", "Real_Estate",
    ]
    n_categories = len(categories)
    stocks_per_category = n_stocks // n_categories

    ticker_prefixes = {
        "Consumer_Staples": "CST",
        "Consumer_Disc": "CDI",
    }
    tickers = []
    category_map = {}
    for category in categories:
        for i in range(stocks_per_category):
            prefix = ticker_prefixes.get(category, category[:3].upper())
            ticker = f"{prefix}_{i:02d}"
            tickers.append(ticker)
            category_map[ticker] = category

    # Common market factor and category-specific factors
    market = rng.normal(0.0, 0.008, size=n_days)
    category_factors = rng.normal(0.0, 0.012, size=(n_categories, n_days))

    # Hidden cross-category latent factors (simulate supply-chain or macro ties)
    hidden_pairs = [
        ("TEC_00", "ENE_00"),  # e.g., AI data center + power/energy
        ("HEA_01", "UTI_01"),  # e.g., defensive dividend pair
        ("FIN_02", "IND_02"),  # e.g., cyclical macro pair
    ]
    hidden_signals = {
        pair: rng.normal(0.0, 0.018, size=n_days) for pair in hidden_pairs
    }

    returns = np.zeros((n_days, len(tickers)))
    for col_idx, ticker in enumerate(tickers):
        category_idx = col_idx // stocks_per_category
        beta_m = rng.uniform(0.5, 1.3)
        beta_s = rng.uniform(0.6, 1.2)
        idio = rng.normal(0.0, 0.012, size=n_days)
        returns[:, col_idx] = beta_m * market + beta_s * category_factors[category_idx] + idio

    # Inject shared hidden signals into our chosen cross-category pairs
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    for (t1, t2), sig in hidden_signals.items():
        if t1 in ticker_to_idx and t2 in ticker_to_idx:
            returns[:, ticker_to_idx[t1]] += sig
            returns[:, ticker_to_idx[t2]] += sig

    dates = pd.bdate_range("2025-01-02", periods=n_days)
    returns_df = pd.DataFrame(returns, index=dates, columns=tickers)
    category_series = pd.Series(category_map, name="category")
    return returns_df, category_series


def load_data(csv_path=None):
    """Load complete aligned returns and asset_type labels, or simulate if the CSV is absent."""
    csv_path = Path(csv_path) if csv_path is not None else PRICE_CSV_PATH
    if not csv_path.is_file():
        print("Project CSV unavailable; using simulated dataset: 500 stocks, 200 business days.")
        return generate_simulated_returns(N_STOCKS, TOTAL_DAYS, SEED)

    raw = pd.read_csv(csv_path)
    required = {"date", "close", "symbol", "asset_type"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")

    raw["date"] = pd.to_datetime(raw["date"], errors="raise")
    raw["close"] = pd.to_numeric(raw["close"], errors="raise")
    category_counts = raw.groupby("symbol")["asset_type"].nunique(dropna=True)
    if (category_counts > 1).any():
        inconsistent = category_counts[category_counts > 1].index.tolist()
        raise ValueError(f"Symbols have inconsistent asset_type labels: {inconsistent}")

    prices = raw.pivot(index="date", columns="symbol", values="close").sort_index()
    prices = prices.where(prices > 0)
    returns = prices.pct_change(fill_method=None)
    eligible_symbols = returns.count()
    eligible_symbols = eligible_symbols[eligible_symbols >= TOTAL_DAYS].index
    if len(eligible_symbols) < 2:
        raise ValueError(
            f"{csv_path} has fewer than two symbols with {TOTAL_DAYS} return observations"
        )

    aligned_returns = returns.loc[:, eligible_symbols].dropna(how="any")
    if len(aligned_returns) < TOTAL_DAYS:
        raise ValueError(
            f"{csv_path} has only {len(aligned_returns)} complete aligned return rows; "
            f"{TOTAL_DAYS} are required"
        )

    returns_df = aligned_returns.tail(TOTAL_DAYS)
    category_series = (
        raw.groupby("symbol")["asset_type"]
        .first()
        .reindex(returns_df.columns)
        .rename("category")
    )
    if category_series.isna().any():
        missing_labels = category_series[category_series.isna()].index.tolist()
        raise ValueError(f"Selected symbols have no asset_type label: {missing_labels}")

    print(
        f"Loaded {returns_df.shape[1]} instruments from {csv_path}: "
        f"{returns_df.shape[0]} complete aligned return days."
    )
    return returns_df, category_series


# =============================================================================
# 3. Autoencoder Architecture & Training
# =============================================================================
class StockAutoencoder(nn.Module):
    """
    Symmetric MLP Autoencoder:
      Encoder: 100 -> 64 -> 16 -> 4 (linear bottleneck)
      Decoder: 4 -> 16 -> 64 -> 100 (linear reconstruction)
    """
    def __init__(self, input_dim, bottleneck_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def train_autoencoder(X_train, bottleneck_dim=4, epochs=120, batch_size=32, lr=1e-3):
    """
    Trains the autoencoder to minimize MSE reconstruction loss on standardized
    100-day return histories. Returns the trained model, the 4-D latent vectors Z,
    and the loss history per epoch.
    """
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = StockAutoencoder(
        input_dim=X_train.shape[1], bottleneck_dim=bottleneck_dim
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    losses = []
    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(DEVICE)
            optimizer.zero_grad()
            recon, _ = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_x)
        losses.append(epoch_loss / len(X_train))

    # Extract frozen latent representations for all training stocks
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        _, Z = model(X_tensor)
        Z = Z.cpu().numpy()

    return model, Z, losses


# =============================================================================
# 4. Grouping & Evaluation Functions
# =============================================================================
def median_bit_groups(Z):
    """
    Converts each stock's 4-D latent vector into a 4-bit string (e.g. '1010')
    by splitting each hidden dimension at its training median.
    This yields at most 2^4 = 16 groups.
    """
    medians = np.median(Z, axis=0)
    bits = (Z > medians).astype(int)
    bit_strings = ["".join(str(b) for b in row) for row in bits]
    return pd.Series(bit_strings, name="group")


def hierarchical_groups(train_returns_df, n_clusters):
    """
    Baseline clustering directly on training-period return correlations.
    Distance matrix: D_{i,j} = 1 - corr(i, j).
    Uses average linkage and cuts the dendrogram to produce `n_clusters` groups.
    """
    n_instruments = len(train_returns_df.columns)
    if not 1 <= n_clusters <= n_instruments:
        raise ValueError(f"n_clusters must be between 1 and {n_instruments}, got {n_clusters}")

    corr = train_returns_df.corr().fillna(0.0).values
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = 1.0 - corr
    dist = (dist + dist.T) / 2.0        # Ensure exact numerical symmetry
    np.fill_diagonal(dist, 0.0)         # Zero diagonal required by squareform

    condensed = squareform(dist, checks=False)
    Z_link = linkage(condensed, method="average")
    labels = fcluster(Z_link, t=n_clusters, criterion="maxclust")
    return pd.Series(labels, index=train_returns_df.columns, name="group"), Z_link


def evaluate_grouping(group_series, category_series, test_returns_df):
    """
    Freezes group memberships and computes:
      - n_occupied: number of non-empty groups
      - category_purity: weighted average fraction of the dominant category per group
      - n_cross_category_pairs: total same-group pairs from different categories
      - avg_cross_category_test_corr: mean out-of-sample correlation of those pairs
      - top_pairs / all_pairs: sorted DataFrame of cross-category pairs
    """
    test_corr = test_returns_df.corr()
    df_meta = pd.DataFrame({
        "group": group_series.values,
        "category": category_series.reindex(group_series.index).values,
    }, index=group_series.index)

    # Category purity = dominant category's count in each group / total instruments
    dominant_counts = [grp["category"].value_counts().iloc[0] for _, grp in df_meta.groupby("group")]
    category_purity = sum(dominant_counts) / len(df_meta)

    # Collect same-group, cross-category pairs and measure test-period correlation
    pair_corrs = []
    pair_records = []
    for g, grp in df_meta.groupby("group"):
        tickers = grp.index.tolist()
        for t1, t2 in combinations(tickers, 2):
            c1, c2 = df_meta.loc[t1, "category"], df_meta.loc[t2, "category"]
            if c1 != c2:
                c = test_corr.loc[t1, t2]
                pair_corrs.append(c)
                pair_records.append((t1, c1, t2, c2, g, c))

    pair_df = pd.DataFrame(
        pair_records,
        columns=["instrument_1", "category_1", "instrument_2", "category_2", "group", "test_corr"],
    ).sort_values("test_corr", ascending=False)

    return {
        "n_occupied": df_meta["group"].nunique(),
        "category_purity": category_purity,
        "n_cross_category_pairs": len(pair_corrs),
        "avg_cross_category_test_corr": float(np.mean(pair_corrs)) if pair_corrs else np.nan,
        "top_pairs": pair_df.head(10),
        "all_pairs": pair_df,
    }


def summarize_category_mix(group_series, category_series, top_n=5):
    """Prints a crosstab of groups vs asset categories for the largest groups."""
    ct = pd.crosstab(group_series, category_series.reindex(group_series.index))
    top_groups = ct.sum(axis=1).sort_values(ascending=False).head(top_n).index
    print(f"\nAsset category mix table (top {top_n} largest groups):")
    print(ct.loc[top_groups])
    return ct


def save_p3_artifacts(
    sweep_df,
    comparison_df,
    category_mix,
    top_pairs,
    losses,
    output_dir=None,
):
    """Persist the P3 tables and numeric results under the repository results directory."""
    output_dir = Path(output_dir) if output_dir is not None else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    category_mix_df = category_mix.rename_axis("group").reset_index()
    tables = {
        "p3_baseline_sweep.csv": sweep_df,
        "p3_ae_hierarchy_comparison.csv": comparison_df,
        "p3_category_mix.csv": category_mix_df,
        "p3_top_cross_category_pairs.csv": top_pairs,
        "p3_training_losses.csv": pd.DataFrame({
            "epoch": np.arange(1, len(losses) + 1),
            "mse_loss": losses,
        }),
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)

    results = {
        "baseline_sweep": json.loads(sweep_df.to_json(orient="records")),
        "ae_hierarchy_comparison": json.loads(comparison_df.to_json(orient="records")),
        "category_mix": json.loads(category_mix_df.to_json(orient="records")),
        "top_cross_category_pairs": json.loads(top_pairs.to_json(orient="records")),
        "training_losses": [float(loss) for loss in losses],
    }
    with (output_dir / "p3_results.json").open("w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)

    return output_dir


def plot_training_losses(losses, output_dir=None):
    """Save and return the autoencoder training-loss figure."""
    output_dir = Path(output_dir) if output_dir is not None else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("P3 Autoencoder Training Loss")
    fig.tight_layout()
    fig.savefig(output_dir / "p3_ae_loss.png", dpi=150)
    return fig


def plot_surprising_pair(train_df, test_df, pairs, output_dir=None):
    """Save and return the top-pair figure, or do nothing when there is no eligible pair."""
    if pairs.empty:
        return None

    output_dir = Path(output_dir) if output_dir is not None else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    best_pair = pairs.iloc[0]
    t1, s1 = best_pair["instrument_1"], best_pair["category_1"]
    t2, s2 = best_pair["instrument_2"], best_pair["category_2"]
    train_corr_pair = train_df[t1].corr(train_df[t2])
    test_corr_pair = test_df[t1].corr(test_df[t2])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    axes[0].plot(train_df.index, train_df[t1].cumsum(), label=f"{t1} ({s1})")
    axes[0].plot(train_df.index, train_df[t2].cumsum(), label=f"{t2} ({s2})")
    axes[0].set_title(f"Train Period (100d) | corr={train_corr_pair:.3f}")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].plot(test_df.index, test_df[t1].cumsum(), label=f"{t1} ({s1})")
    axes[1].plot(test_df.index, test_df[t2].cumsum(), label=f"{t2} ({s2})")
    axes[1].set_title(f"Test Period (100d) | corr={test_corr_pair:.3f}")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=30)

    fig.suptitle(f"Surprising Cross-Category Pair: {t1} vs {t2}")
    fig.tight_layout()
    fig.savefig(output_dir / "p3_surprising_pair.png", dpi=150)
    return fig


# =============================================================================
# 5. Main Experiment Pipeline
# =============================================================================
def main():
    # Step 1: Load and split data chronologically into train (100d) and test (100d)
    returns_df, category_series = load_data()
    train_df = returns_df.iloc[:TRAIN_DAYS]
    test_df = returns_df.iloc[TRAIN_DAYS:TOTAL_DAYS]

    # Step 2: Standardize each stock's training return history (row = stock, col = day)
    X_raw = train_df.T.values
    means = X_raw.mean(axis=1, keepdims=True)
    stds = X_raw.std(axis=1, keepdims=True) + 1e-8
    X_train_std = (X_raw - means) / stds

    # Step 3: Baseline-only sweep across feasible group counts for this dataset
    max_clusters = min(MAX_HIERARCHY_GROUPS, len(train_df.columns))
    print(f"\n--- Baseline Sweep: Correlation Hierarchy (k = 2..{max_clusters}) ---")
    sweep_rows = []
    for k in range(2, max_clusters + 1):
        hc_groups, _ = hierarchical_groups(train_df, n_clusters=k)
        res = evaluate_grouping(hc_groups, category_series, test_df)
        sweep_rows.append({
            "k": k,
            "n_occupied": res["n_occupied"],
            "category_purity": round(res["category_purity"], 4),
            "n_cross_category_pairs": res["n_cross_category_pairs"],
            "avg_test_corr": round(res["avg_cross_category_test_corr"], 4),
        })
    sweep_df = pd.DataFrame(sweep_rows)
    print(sweep_df.to_string(index=False))

    # Step 4: Train the 4-D Autoencoder & form 4-bit median groups
    print("\n--- Training 4-D Autoencoder ---")
    _, Z_train, losses = train_autoencoder(
        X_train_std, bottleneck_dim=BOTTLENECK_DIM, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )
    print(f"Initial MSE: {losses[0]:.4f} | Final MSE: {losses[-1]:.4f}")

    ae_groups = median_bit_groups(Z_train)
    ae_groups.index = train_df.columns
    n_ae_occupied = ae_groups.nunique()

    # Step 5: Evaluate AE and matched Hierarchical Clustering baseline
    ae_eval = evaluate_grouping(ae_groups, category_series, test_df)
    hc_matched_groups, _ = hierarchical_groups(train_df, n_clusters=n_ae_occupied)
    hc_eval = evaluate_grouping(hc_matched_groups, category_series, test_df)

    print("\n--- Comparison: Autoencoder (4-bit) vs Matched Correlation Hierarchy ---")
    comparison = pd.DataFrame([
        {
            "Method": "Autoencoder (4-bit median)",
            "Occupied Groups": ae_eval["n_occupied"],
            "Category Purity": round(ae_eval["category_purity"], 4),
            "Cross-Category Pairs": ae_eval["n_cross_category_pairs"],
            "Avg Test Corr": round(ae_eval["avg_cross_category_test_corr"], 4),
        },
        {
            "Method": "Hierarchical (1 - corr)",
            "Occupied Groups": hc_eval["n_occupied"],
            "Category Purity": round(hc_eval["category_purity"], 4),
            "Cross-Category Pairs": hc_eval["n_cross_category_pairs"],
            "Avg Test Corr": round(hc_eval["avg_cross_category_test_corr"], 4),
        },
    ])
    print(comparison.to_string(index=False))

    # Inspect category mix and top persistent cross-category pairs
    category_mix = summarize_category_mix(ae_groups, category_series)
    print("\n[Autoencoder] Top 5 Cross-Category Pairs (by Test Correlation):")
    print(ae_eval["top_pairs"].head(5).to_string(index=False))

    # Step 6: Optional Extension - Plot a surprising cross-category pair
    pair_fig = plot_surprising_pair(train_df, test_df, ae_eval["top_pairs"])
    if pair_fig is None:
        print("\nNo same-group cross-category pairs are available to plot.")
    else:
        best_pair = ae_eval["top_pairs"].iloc[0]
        print(
            f"\nSaved surprising pair plot to "
            f"{RESULTS_DIR / 'p3_surprising_pair.png'} "
            f"({best_pair['instrument_1']} vs {best_pair['instrument_2']})."
        )
        plt.close(pair_fig)

    loss_fig = plot_training_losses(losses)
    plt.close(loss_fig)
    output_dir = save_p3_artifacts(
        sweep_df,
        comparison,
        category_mix,
        ae_eval["top_pairs"],
        losses,
    )
    print(f"Saved P3 tables, JSON, and plots to {output_dir}.")


if __name__ == "__main__":
    main()