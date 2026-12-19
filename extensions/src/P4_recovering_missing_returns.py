# %% [markdown]
# # P4 – Recovering missing or noisy returns
# **CS675 Mini-Project extension** · Kundan Singh, Sandeep Garg, Rajaram Patil, Joseph Strong
#
# **Question.** How well can we recover one asset's daily return when we can see what its peers did that day?
#
# **Setup (course spec, Project 4), adapted to our dataset.** We follow the professor's worked reference notebook
# (`04-recovering-returns-worked.ipynb`) step by step, with these changes for our data:
# * Panel: daily simple returns of the same 25 non-crypto assets used in P2 and P5 (10 stock indices, 7 commodity
#   futures, 8 USD FX pairs), on S&P 500 trading days, 2008 → latest. Our dataset has no individual stocks, so
#   **asset class plays the role of "sector"** (as in P2 and P5). Every class has several members, so every asset
#   has sector peers.
# * Split by date, as in the reference: first 60% of days = train, next 20% = validation, last 20% = test.
# * **Masked task.** On each validation and test day, hide one return. The hidden asset must have actually traded
#   that day (a market holiday's forward-filled zero is not a real observation), and at least one of its sector
#   peers must also have traded, so the sector-mean baseline is defined. The hidden entries are drawn once and
#   saved, so every method is scored on exactly the same entries.
# * Methods: **sector mean** (the baseline), **zero** (always guess 0, a sanity floor), **peer regression** (one
#   linear regression per asset on its sector peers, from the reference), **all-asset regression** (one linear
#   regression per asset on all 24 others – does information outside the sector help?), and the **masked denoising
#   autoencoder** from the reference (inputs: standardized returns with the hidden entry set to 0, plus a 0/1 mask).
# * Metric: mean absolute error on the hidden entries only, in percentage points; broken down by asset class and by
#   the size of the hidden return.
# * Optional extension (also from the reference): add Gaussian noise to every observed return and try to recover
#   the original values. Compare leaving the noisy values alone, shrinking them toward zero by a factor chosen on
#   validation dates, and a Gaussian denoising autoencoder.
#
# Data: [Global Financial Markets Dataset (Kaggle, CC0)](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present).
# Code adapted from the course's reference notebook with the help of Claude (Anthropic) and reviewed by the group.

# %%
import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
OUT = "results_p4"; os.makedirs(OUT, exist_ok=True)
MODEL_SEED = 17                   # same seed as the reference notebook
SEEDS = [17, 18, 19, 20, 21]      # the autoencoder is retrained with 5 seeds to show how much results move
WIDTHS = [4, 8, 12, 16, 32, 64]   # masked model: hidden-layer sizes tried (reference: 12), chosen on validation MAE
NOISE_WIDTHS = [8, 16, 32, 64]    # noise model: it must pass all 25 values through, so wider layers are also tried

DATA_PATH = os.environ.get("GFM_CSV", "global_financial_markets_2000_Now.csv")
if not os.path.exists(DATA_PATH):
    import kagglehub
    d = kagglehub.dataset_download("belbino/global-financial-markets-dataset-2010-present")
    DATA_PATH = os.path.join(d, "global_financial_markets_2000_Now.csv")
print("Using", DATA_PATH)

# %% [markdown]
# ## 1. Build the daily return panel
# Same construction as P2: dates are S&P 500 trading days, and each asset's price on a date is its latest close on
# or before that date. When a foreign market is closed, its return that day is therefore 0. We keep those zeros
# as model *inputs* (that's what we would see), but we never *hide* one, because it isn't a real observed return.
# `traded` records which entries were real trades.

# %%
raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
types = raw.groupby("symbol")["asset_type"].first()
names = raw.groupby("symbol")["asset_name"].first()
close = raw.pivot(index="date", columns="symbol", values="close").where(lambda x: x > 0)
cal = close.index[close["^GSPC"].notna()]
P = close.reindex(pd.date_range(close.index.min(), close.index.max())).ffill().reindex(cal)
R = P.pct_change()

ASSETS = [s for s in R.columns if types[s] != "Cryptocurrency" and s != "CL=F"]   # CL=F: negative price in 2020
stocks = R.loc["2008-01-02":, ASSETS].dropna(how="any")      # "stocks" = our assets (name kept from the reference)
traded = close.reindex(stocks.index)[ASSETS].notna()          # True if the asset really traded that day
sectors = types[ASSETS]
print(f"Panel: {stocks.shape[0]:,} days × {stocks.shape[1]} assets, "
      f"{stocks.index.min().date()} – {stocks.index.max().date()}")
print(sectors.value_counts().to_dict())
print(f"Share of entries that are real trades (not holiday fills): {traded.values.mean():.3f}")

n_dates = len(stocks)
first_cut, second_cut = int(0.6 * n_dates), int(0.8 * n_dates)
period = pd.Series("train", index=stocks.index, name="period")
period.iloc[first_cut:second_cut] = "validation"
period.iloc[second_cut:] = "test"
for label in ("train", "validation", "test"):
    d = period.index[period.eq(label)]
    print(f"{label:10s} {len(d):5d} days  {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}")

train = stocks.loc[period.eq("train")]

# %% [markdown]
# ## 2. Choose the hidden returns
# `peers[a]` lists the other assets in `a`'s class. An entry (day, asset) is **eligible** to be hidden if the asset
# traded that day and at least one of its peers did too. On each validation and test day we hide one eligible entry
# at random (fixed seeds 42 and 43, as in the reference) and save it in `cases`.

# %%
peers = {a: [b for b in ASSETS if sectors[b] == sectors[a] and b != a] for a in ASSETS}
col = {a: i for i, a in enumerate(ASSETS)}
T = traded.values
peer_traded = np.column_stack([T[:, [col[b] for b in peers[a]]].any(axis=1) for a in ASSETS])
eligible = pd.DataFrame(T & peer_traded, index=stocks.index, columns=ASSETS)


def pick_columns(elig_rows, rng):
    """For each row, pick one eligible column uniformly at random (random scores, ineligible ones set to -1)."""
    scores = np.where(elig_rows, rng.random(elig_rows.shape), -1.0)
    return scores.argmax(axis=1)


def make_cases(block, seed):
    frame = stocks.loc[period.eq(block)]
    elig = eligible.loc[frame.index].values
    frame, elig = frame[elig.any(axis=1)], elig[elig.any(axis=1)]          # skip days with nothing eligible
    columns = pick_columns(elig, np.random.default_rng(seed))
    values = frame.to_numpy()[np.arange(len(frame)), columns]
    return pd.DataFrame({"hidden asset": np.array(ASSETS)[columns], "truth": values}, index=frame.index)


cases = {block: make_cases(block, seed) for block, seed in (("validation", 42), ("test", 43))}
for b, c in cases.items():
    print(f"{b}: {len(c)} hidden entries;", c["hidden asset"].map(sectors).value_counts().to_dict())


def score_recovery(block, estimates, method):
    truth = cases[block]["truth"]
    if not estimates.index.equals(truth.index) or not np.isfinite(estimates).all():
        raise ValueError("Provide one finite estimate for each hidden entry, aligned by date.")
    return {"method": method, "period": block, "hidden entries": len(truth),
            "MAE (percentage points)": 100 * (truth - estimates).abs().mean()}


estimates = {}      # estimates[method][block] = date-indexed Series of guesses for the hidden entries

# %% [markdown]
# ## 3. Baseline: same-day sector mean (and a "guess zero" floor)
# For each hidden entry, average the returns of the peers in its class **that traded that day**. "Zero" always
# guesses 0 – any useful method has to beat it.

# %%
def sector_mean(block):
    c = cases[block]
    est = pd.Series(index=c.index, dtype=float)
    for a, group in c.groupby("hidden asset"):
        vals = stocks.loc[group.index, peers[a]].where(traded.loc[group.index, peers[a]])
        est.loc[group.index] = vals.mean(axis=1)          # mean skips the peers that didn't trade
    return est


estimates["Sector mean"] = {b: sector_mean(b) for b in cases}
estimates["Zero"] = {b: pd.Series(0.0, index=c.index) for b, c in cases.items()}

# %% [markdown]
# ## 4. Peer regressions
# * **Peer regression** (from the reference): for each asset, a linear regression on its sector peers, fitted on the
#   training days.
# * **All-asset regression** (our addition): the same, but using all 24 other assets. If this beats peer regression,
#   information from other classes helps.
#
# Unlike the sector mean, a regression learns *how much* each peer moves with the target (its weight), and it can
# learn that some "peers" barely move with it at all.

# %%
def regression_estimates(features_of):
    models = {a: LinearRegression().fit(train[features_of(a)], train[a]) for a in ASSETS}
    out = {}
    for b, c in cases.items():
        est = pd.Series(index=c.index, dtype=float)
        for a, group in c.groupby("hidden asset"):
            est.loc[group.index] = models[a].predict(stocks.loc[group.index, features_of(a)])
        out[b] = est
    return out, models


estimates["Peer regression"], peer_models = regression_estimates(lambda a: peers[a])
estimates["All-asset regression"], all_models = regression_estimates(lambda a: [b for b in ASSETS if b != a])

# %% [markdown]
# ## 5. Masked denoising autoencoder
# This is the reference notebook's model, unchanged except that training masks only hide entries that really traded.
# * Input (50 numbers): the 25 standardized returns with the hidden one replaced by 0, plus a 25-long 0/1 mask that
#   marks which one is hidden (so the model can tell "hidden" from "a real 0").
# * One tanh hidden layer, then a linear output layer that predicts all 25 standardized returns.
# * Loss: squared error on the hidden entry only. Every pass over the training days draws fresh random masks, so the
#   model learns to fill in any asset.
# * Written in plain NumPy, with the gradients worked out by hand, exactly as in the reference.
#
# We try four hidden-layer widths, pick the one with the lowest **validation** MAE, then retrain it with 5 seeds.

# %%
scaler = StandardScaler().fit(train)                     # means and SDs from training days only
z_train = scaler.transform(train)
elig_train = eligible.loc[train.index].values
keep = elig_train.any(axis=1)
z_train, elig_train = z_train[keep], elig_train[keep]
stock_count = len(ASSETS)


def masked_inputs(clean, columns):
    mask = np.zeros_like(clean)
    mask[np.arange(len(clean)), columns] = 1.0
    inputs = np.column_stack((np.where(mask == 1, 0.0, clean), mask))
    return inputs, mask


def train_denoiser(clean, make_batch, input_width, width, seed, epochs=100, extra=None):
    """Reference training loop: mini-batches of 64, plain gradient descent with step size 0.05."""
    rng = np.random.default_rng(seed)
    encoder = rng.normal(0, 1 / np.sqrt(input_width), size=(input_width, width))
    encoder_bias = np.zeros(width)
    decoder = rng.normal(0, 1 / np.sqrt(width), size=(width, stock_count))
    decoder_bias = np.zeros(stock_count)
    step_size = 0.05
    for epoch in range(epochs):
        order = rng.permutation(len(clean))
        for start in range(0, len(clean), 64):
            rows = order[start:start + 64]
            target = clean[rows]
            inputs, scored = make_batch(target, rows, rng)
            latent = np.tanh(inputs @ encoder + encoder_bias)
            predicted = latent @ decoder + decoder_bias
            output_gradient = 2 * (predicted - target) * scored / scored.sum()
            hidden_gradient = (output_gradient @ decoder.T) * (1 - latent ** 2)
            decoder -= step_size * (latent.T @ output_gradient)
            decoder_bias -= step_size * output_gradient.sum(axis=0)
            encoder -= step_size * (inputs.T @ hidden_gradient)
            encoder_bias -= step_size * hidden_gradient.sum(axis=0)
    return encoder, encoder_bias, decoder, decoder_bias


def reconstruct(inputs, parameters):
    encoder, encoder_bias, decoder, decoder_bias = parameters
    return np.tanh(inputs @ encoder + encoder_bias) @ decoder + decoder_bias


def masked_batch(clean, rows, rng):
    return masked_inputs(clean, pick_columns(elig_train[rows], rng))


def autoencoder_estimates(model):
    out = {}
    for b, c in cases.items():
        columns = np.array([col[a] for a in c["hidden asset"]])
        z = scaler.transform(stocks.loc[c.index])
        inputs, _ = masked_inputs(z, columns)              # the hidden value is replaced by 0 before the model sees it
        recovered = scaler.inverse_transform(reconstruct(inputs, model))
        out[b] = pd.Series(recovered[np.arange(len(z)), columns], index=c.index)
    return out


val_mae = {}
for w in WIDTHS:
    m = train_denoiser(z_train, masked_batch, 2 * stock_count, w, MODEL_SEED)
    val_mae[w] = score_recovery("validation", autoencoder_estimates(m)["validation"], "")["MAE (percentage points)"]
WIDTH = min(val_mae, key=val_mae.get)
print("Validation MAE (pp) by hidden width:", {w: round(v, 4) for w, v in val_mae.items()}, "→ chosen:", WIDTH)

seed_runs = [autoencoder_estimates(train_denoiser(z_train, masked_batch, 2 * stock_count, WIDTH, s)) for s in SEEDS]
estimates["Masked autoencoder"] = seed_runs[0]            # seed 17 is the headline run, as in the reference
seed_test_mae = [score_recovery("test", r["test"], "")["MAE (percentage points)"] for r in seed_runs]
print("Test MAE (pp) across seeds:", np.round(seed_test_mae, 4))

# %% [markdown]
# ## 6. Results on the hidden entries

# %%
METHODS = ["Zero", "Sector mean", "Peer regression", "All-asset regression", "Masked autoencoder"]
scores = pd.DataFrame([score_recovery(b, estimates[m][b], m) for m in METHODS for b in cases])
table = scores.pivot(index="method", columns="period", values="MAE (percentage points)").loc[METHODS]
table = table[["validation", "test"]]
table["test vs sector mean (%)"] = 100 * (1 - table["test"] / table.loc["Sector mean", "test"])
print("MAE on hidden entries, percentage points (lower is better):")
display(table.round(4))

# Is the autoencoder's gain over the sector mean bigger than chance? Paired bootstrap over the test days.
truth = cases["test"]["truth"]
err = pd.DataFrame({m: (estimates[m]["test"] - truth).abs() * 100 for m in METHODS})


def paired_ci(a, b, n=4000):
    """95% bootstrap interval for mean(error_a − error_b); above 0 means b is better."""
    d = (err[a] - err[b]).values
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


comparisons = {f"{a} − {b}": paired_ci(a, b) for a, b in [("Sector mean", "Masked autoencoder"),
                                                           ("Sector mean", "Peer regression"),
                                                           ("Peer regression", "Masked autoencoder"),
                                                           ("Peer regression", "All-asset regression")]}
print("Mean difference in test MAE (pp) and 95% bootstrap interval (> 0: second method is better):")
for k, (m, ci) in comparisons.items():
    print(f"  {k:45s} {m:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]")

# %% [markdown]
# ### By asset class and by the size of the hidden return
# For the size breakdown, test entries are split into five equal groups (quintiles) by |hidden return|.

# %%
cls = cases["test"]["hidden asset"].map(sectors)
by_class = err.groupby(cls).mean()
by_class["entries"] = cls.value_counts()
print("Test MAE (pp) by asset class:")
display(by_class.round(4))

size_bin = pd.qcut(truth.abs() * 100, 5)
by_size = err.groupby(size_bin, observed=True).mean()
by_size.index = [f"{iv.left:.2f}–{iv.right:.2f}" for iv in by_size.index]
by_size.index.name = "|hidden return| (%)"
print("Test MAE (pp) by size of the hidden return:")
display(by_size.round(4))

by_asset = err.groupby(cases["test"]["hidden asset"]).mean()
by_asset.insert(0, "class", sectors.reindex(by_asset.index))
by_asset.insert(1, "name", names.reindex(by_asset.index))
by_asset["entries"] = cases["test"]["hidden asset"].value_counts()
print("Test MAE (pp) by asset:")
display(by_asset.sort_values(["class", "Sector mean"]).round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
colors = ["#9e9e9e", "#4c72b0", "#55a868", "#8172b2", "#c44e52"]
table["test"].plot.barh(ax=axes[0], color=colors)
axes[0].invert_yaxis(); axes[0].set_xlabel("test MAE (pp)"); axes[0].set_title("All hidden test entries")
by_class[METHODS].plot.bar(ax=axes[1], color=colors, rot=0, legend=False)
axes[1].set_ylabel("test MAE (pp)"); axes[1].set_title("By asset class"); axes[1].set_xlabel("")
by_size[METHODS].plot(ax=axes[2], color=colors, marker="o")
axes[2].set_ylabel("test MAE (pp)"); axes[2].set_title("By size of the hidden return")
axes[2].set_xlabel("|hidden return| quintile (%)"); axes[2].tick_params(axis="x", rotation=20)
axes[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/masked_recovery.png", dpi=130); plt.show()

# %% [markdown]
# ## 7. Optional extension: removing Gaussian noise
# Same as the reference: add Gaussian noise with SD = 0.5 × each asset's training SD to **every** return on the
# validation and test days, and try to get back the original values. All methods see the same noise draws.
# * **Noisy input**: leave the noisy values alone.
# * **Shrinkage**: multiply every noisy value by one factor between 0 and 1, picked on validation days.
# * **Gaussian denoiser**: an autoencoder (same code as above, without the mask) trained on training days to map
#   noisy returns to clean ones, with fresh noise on every pass. Its hidden width is chosen on validation MSE.
#
# Errors are measured on all entries, in the original return units. The MSE is in (percentage points)².

# %%
noise_scale = 0.5 * train.std().to_numpy()
noisy_inputs, targets = {}, {}
for block, seed in (("validation", 81), ("test", 82)):
    targets[block] = stocks.loc[period.eq(block)].to_numpy()
    noise = np.random.default_rng(seed).normal(size=targets[block].shape) * noise_scale
    noisy_inputs[block] = targets[block] + noise
grid = np.linspace(0, 1, 21)
shrinkage = min(grid, key=lambda a: np.mean((a * noisy_inputs["validation"] - targets["validation"]) ** 2))
print("Selected shrinkage factor:", shrinkage)

z_train_all = scaler.transform(train)


def gaussian_batch(clean, rows, rng):
    noise = rng.normal(size=clean.shape) * (noise_scale / scaler.scale_)
    return clean + noise, np.ones_like(clean)


def denoise(block, model):
    standardized = (noisy_inputs[block] - scaler.mean_) / scaler.scale_
    return scaler.inverse_transform(reconstruct(standardized, model))


g_val = {}
g_models = {}
for w in NOISE_WIDTHS:
    g_models[w] = train_denoiser(z_train_all, gaussian_batch, stock_count, w, MODEL_SEED + 1)
    g_val[w] = np.mean((denoise("validation", g_models[w]) - targets["validation"]) ** 2)
G_WIDTH = min(g_val, key=g_val.get)
print("Gaussian denoiser validation MSE by width:", {w: round(v * 1e4, 4) for w, v in g_val.items()},
      "→ chosen:", G_WIDTH)
gaussian_model = g_models[G_WIDTH]

noise_rows = []
for block in noisy_inputs:
    for method, est in (("Noisy input", noisy_inputs[block]),
                        ("Validation-selected shrinkage", shrinkage * noisy_inputs[block]),
                        ("Gaussian denoiser", denoise(block, gaussian_model))):
        e = est - targets[block]
        noise_rows.append({"method": method, "period": block, "MSE (pp²)": 1e4 * np.mean(e ** 2),
                           "MAE (pp)": 100 * np.mean(np.abs(e))})
noise_comparison = pd.DataFrame(noise_rows)
noise_table = noise_comparison.pivot(index="method", columns="period")
noise_table = noise_table.loc[["Noisy input", "Validation-selected shrinkage", "Gaussian denoiser"]]
display(noise_table.round(4))

# By asset class on test days
cls_cols = sectors[ASSETS].values
noise_by_class = {}
for method, est in (("Noisy input", noisy_inputs["test"]),
                    ("Validation-selected shrinkage", shrinkage * noisy_inputs["test"]),
                    ("Gaussian denoiser", denoise("test", gaussian_model))):
    sq = (est - targets["test"]) ** 2 * 1e4
    noise_by_class[method] = {c: float(sq[:, cls_cols == c].mean()) for c in sorted(set(cls_cols))}
noise_by_class = pd.DataFrame(noise_by_class)
print("Test MSE (pp²) by asset class:")
display(noise_by_class.round(4))

# By asset: does the denoiser struggle where volatility changed between the training and test years?
den_test = denoise("test", gaussian_model)
noise_by_asset = pd.DataFrame({
    "name": names.reindex(ASSETS).values, "class": cls_cols,
    "Noisy input": 1e4 * ((noisy_inputs["test"] - targets["test"]) ** 2).mean(0),
    "Shrinkage": 1e4 * ((shrinkage * noisy_inputs["test"] - targets["test"]) ** 2).mean(0),
    "Gaussian denoiser": 1e4 * ((den_test - targets["test"]) ** 2).mean(0),
    "test SD / train SD": (stocks.loc[period.eq("test")].std() / train.std()).values}, index=ASSETS)
noise_by_asset = noise_by_asset.sort_values("test SD / train SD")
print("Test MSE (pp²) by asset, sorted by how much more volatile the test years were than the training years:")
display(noise_by_asset.round(3))
denoiser_wins = int((noise_by_asset["Gaussian denoiser"] < noise_by_asset["Shrinkage"]).sum())
print(f"Denoiser beats shrinkage on {denoiser_wins} of {len(ASSETS)} assets")

fig, ax = plt.subplots(figsize=(8, 4.2))
noise_by_class.plot.bar(ax=ax, rot=0, color=["#9e9e9e", "#4c72b0", "#c44e52"])
ax.set_ylabel("test MSE (pp²)"); ax.set_xlabel(""); ax.set_title("Recovering returns from noisy observations")
fig.tight_layout(); fig.savefig(f"{OUT}/noise_recovery.png", dpi=130); plt.show()

# %% [markdown]
# ## 8. Save every number

# %%
results = {
    "panel": {"days": int(n_dates), "assets": ASSETS, "classes": sectors.to_dict(),
              "train": [str(train.index.min().date()), str(train.index.max().date())],
              "test": [str(cases["test"].index.min().date()), str(cases["test"].index.max().date())]},
    "hidden_entries": {b: int(len(c)) for b, c in cases.items()},
    "masked_mae_pp": table.round(6).to_dict(),
    "autoencoder_width_val_mae": val_mae, "autoencoder_width": WIDTH,
    "autoencoder_test_mae_by_seed": dict(zip(SEEDS, seed_test_mae)),
    "paired_differences_pp": comparisons,
    "test_mae_by_class": by_class.round(6).to_dict(),
    "test_mae_by_size": by_size.round(6).to_dict(),
    "test_mae_by_asset": by_asset.drop(columns=["class", "name"]).round(6).to_dict(),
    "noise": {"shrinkage": float(shrinkage), "denoiser_width": G_WIDTH,
              "table": noise_comparison.round(6).to_dict(orient="records"),
              "test_mse_by_class": noise_by_class.round(6).to_dict(),
              "test_mse_by_asset": noise_by_asset.drop(columns=["name", "class"]).round(6).to_dict(),
              "denoiser_beats_shrinkage_assets": denoiser_wins},
}
with open(f"{OUT}/p4_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
cases["test"].assign(**{m: estimates[m]["test"] for m in METHODS}).to_csv(f"{OUT}/test_cases_and_estimates.csv")
print("saved", OUT)
