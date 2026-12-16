# %% [markdown]
# # P2 – Compressing a trading day: autoencoder vs PCA
# **CS675 Mini-Project extension** · Kundan Singh, Sandeep Garg, Rajaram Patil, Joseph Strong
#
# **Question.** At the same number of factors *k*, how much better does a nonlinear autoencoder reconstruct a
# *new* day of cross-market returns than PCA?
#
# **Setup (course spec, Project 2), adapted to our dataset.**
# * One example = one trading day. The row holds that day's simple returns r = P(t)/P(t−1) − 1 for every asset.
# * Our dataset has 34 assets, not 100 stocks, so asset class plays the role of "sector". The **main panel** has
#   25 assets from 2008 onward: 10 stock indices, 7 commodity futures and 8 USD FX pairs. Crypto is excluded
#   because it starts in 2014–2020. WTI is excluded because its −37.63 close on 2020-04-20 makes returns undefined
#   (Brent carries the same oil information; daily correlation 0.94).
# * A **crypto panel** (all 34 assets, May 2020 onward) is used as a robustness check.
# * Each asset is standardized with its own **training** mean and standard deviation.
# * Split by date: train 2008–2018, validation 2019–2020, test 2021 → latest. All assets on a date stay together.
# * Autoencoder: d → 16 → k → 16 → d in PyTorch (a scaled-down 100-50-10-50-100). The hidden activation is chosen
#   on validation error from {tanh, ReLU, sigmoid}; a linear autoencoder is included as a sanity check
#   (it should match PCA). Everything else is held fixed across widths: layer sizes, optimizer, learning rate,
#   weight decay, batch size, epoch budget and early-stopping rule. Five seeds per setting.
# * Baseline: PCA fitted on the same standardized training rows, reconstructing test days with the first k components.
# * Metric: mean squared error of the standardized test returns, averaged over the same assets and days.
#
# Data: [Global Financial Markets Dataset (Kaggle, CC0)](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present).
# Code drafted with the help of Claude (Anthropic) and reviewed by the group.

# %%
import json, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))
OUT = "results_p2"; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
KS = [1, 2, 3, 5, 10]
ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "linear": nn.Identity}

DATA_PATH = os.environ.get("GFM_CSV", "global_financial_markets_2000_Now.csv")
if not os.path.exists(DATA_PATH):
    import kagglehub
    d = kagglehub.dataset_download("belbino/global-financial-markets-dataset-2010-present")
    DATA_PATH = os.path.join(d, "global_financial_markets_2000_Now.csv")
print("Using", DATA_PATH)

# %% [markdown]
# ## 1. Build the daily return panel
# Dates are S&P 500 trading days. Each asset's price for a date is its latest close on or before that date
# (forward-fill), so a local holiday shows a zero return and the move appears on the next session.

# %%
raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
types = raw.groupby("symbol")["asset_type"].first()
names = raw.groupby("symbol")["asset_name"].first()
close = raw.pivot(index="date", columns="symbol", values="close").where(lambda x: x > 0)
cal = close.index[close["^GSPC"].notna()]
P = close.reindex(pd.date_range(close.index.min(), close.index.max())).ffill().reindex(cal)
R = P.pct_change()


def panel(symbols, start):
    X = R.loc[start:, symbols].dropna(how="any")
    return X


MAIN = [s for s in R.columns if types[s] != "Cryptocurrency" and s != "CL=F"]
Xm = panel(MAIN, "2008-01-02")
print(f"Main panel: {Xm.shape[0]:,} days × {Xm.shape[1]} assets, {Xm.index.min().date()} – {Xm.index.max().date()}")
print(types[MAIN].value_counts().to_dict())


def split(X, tr_end, va_end):
    return X.loc[:tr_end], X.loc[pd.Timestamp(tr_end) + pd.Timedelta(days=1):va_end], X.loc[pd.Timestamp(va_end) + pd.Timedelta(days=1):]


tr, va, te = split(Xm, "2018-12-31", "2020-12-31")
print(f"train {len(tr)}  val {len(va)}  test {len(te)} days")
mu, sd = tr.mean(), tr.std()
Ztr, Zva, Zte = [((d - mu) / sd).values.astype(np.float32) for d in (tr, va, te)]

# %% [markdown]
# ## 2. PCA baseline

# %%
def pca_mse(Ztr, Zte, k):
    p = PCA(n_components=k).fit(Ztr)
    rec = p.inverse_transform(p.transform(Zte))
    return float(((Zte - rec) ** 2).mean()), rec

pca_curve = {k: pca_mse(Ztr, Zte, k)[0] for k in KS}
pca_val = {k: pca_mse(Ztr, Zva, k)[0] for k in KS}
print("PCA test MSE:", {k: round(v, 4) for k, v in pca_curve.items()})
print("(a model that always outputs 0 – the training mean – scores", round(float((Zte ** 2).mean()), 4), ")")

# %% [markdown]
# ## 3. Autoencoder
# Fixed across widths: hidden layer 16 units, Adam (lr 1e-3, weight decay 1e-5), batch 64, at most 400 epochs,
# early stopping on validation MSE with patience 30 (best weights restored). Only k and the activation change.

# %%
class AE(nn.Module):
    def __init__(self, d, k, act, hidden=16):
        super().__init__()
        A = ACTS[act]
        self.enc = nn.Sequential(nn.Linear(d, hidden), A(), nn.Linear(hidden, k))
        self.dec = nn.Sequential(nn.Linear(k, hidden), A(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(Ztr, Zva, k, act, seed, epochs=400, patience=30, bs=64):
    torch.manual_seed(seed); np.random.seed(seed)
    m = AE(Ztr.shape[1], k, act)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    xt, xv = torch.tensor(Ztr), torch.tensor(Zva)
    best, best_state, wait = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(xt), generator=g).split(bs):
            opt.zero_grad(); loss = ((m(xt[idx]) - xt[idx]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(xv) - xv) ** 2).mean().item()
        if v < best - 1e-6:
            best, best_state, wait = v, {k_: t.clone() for k_, t in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(best_state)
    return m, best, ep + 1


def recon(m, Z):
    with torch.no_grad():
        return m(torch.tensor(Z)).numpy()


t0 = time.time()
rows = []
models = {}
for k in KS:
    for act in ACTS:
        for s in SEEDS:
            m, vbest, ep = train_ae(Ztr, Zva, k, act, s)
            te_mse = float(((Zte - recon(m, Zte)) ** 2).mean())
            rows.append(dict(k=k, act=act, seed=s, val_mse=vbest, test_mse=te_mse, epochs=ep))
            models[(k, act, s)] = m
    print(f"k={k} done ({time.time()-t0:.0f}s)")
runs = pd.DataFrame(rows)
summ = runs.groupby(["k", "act"]).agg(val_mean=("val_mse", "mean"), test_mean=("test_mse", "mean"),
                                       test_sd=("test_mse", "std"), epochs=("epochs", "mean")).reset_index()
summ.round(4)

# %% [markdown]
# **Choosing the activation on validation.** For each k we pick the nonlinear activation with the lowest mean
# validation error, then report its test error. The linear autoencoder is shown only as a check against PCA.

# %%
chosen = (summ[summ.act != "linear"].sort_values("val_mean").groupby("k").head(1).set_index("k").sort_index())
cmp = pd.DataFrame({
    "PCA test MSE": pd.Series(pca_curve),
    "AE activation (chosen on val)": chosen["act"],
    "AE test MSE (mean of 5 seeds)": chosen["test_mean"],
    "AE test MSE sd": chosen["test_sd"],
    "Linear AE test MSE": summ[summ.act == "linear"].set_index("k")["test_mean"],
})
cmp["AE gain vs PCA (%)"] = 100 * (1 - cmp["AE test MSE (mean of 5 seeds)"] / cmp["PCA test MSE"])
cmp.round(4)

# %%
S1, S2, S3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=150)
ax.plot(KS, [pca_curve[k] for k in KS], marker="o", color=S1, label="PCA")
ax.errorbar(KS, cmp["AE test MSE (mean of 5 seeds)"], yerr=cmp["AE test MSE sd"], marker="s", color=S2,
            capsize=3, label="Autoencoder (activation chosen on validation; mean ± sd, 5 seeds)")
ax.set_xticks(KS); ax.set_xlabel("Number of factors k (bottleneck width / PCA components)")
ax.set_ylabel("Test MSE (standardized returns)")
ax.set_title("Reconstructing a new trading day: autoencoder vs PCA")
ax.legend(frameon=False, fontsize=8)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/p2_error_curves.png"); plt.show()

# %% [markdown]
# ## 4. Where do the methods differ? (one asset class or one period?)
# For k = 3 we compare squared errors asset by asset and month by month (AE = best validation seed of the chosen
# activation).

# %%
K0 = 3
act0 = chosen.loc[K0, "act"]
best_seed = runs[(runs.k == K0) & (runs.act == act0)].sort_values("val_mse").iloc[0].seed
ae_rec = recon(models[(K0, act0, int(best_seed))], Zte)
pca_rec = pca_mse(Ztr, Zte, K0)[1]
e_ae, e_pca = (Zte - ae_rec) ** 2, (Zte - pca_rec) ** 2
by_asset = pd.DataFrame({"asset": [names[s] for s in te.columns], "class": [types[s] for s in te.columns],
                         "PCA": e_pca.mean(0), "AE": e_ae.mean(0)}, index=te.columns)
by_asset["PCA − AE"] = by_asset["PCA"] - by_asset["AE"]
by_class = by_asset.groupby("class")[["PCA", "AE", "PCA − AE"]].mean()
share = by_asset["PCA − AE"].clip(lower=0).sort_values(ascending=False)
top3_share = float(share.head(3).sum() / share.sum()) if share.sum() > 0 else float("nan")
print(by_class.round(4)); print("Top-3 assets account for", round(100 * top3_share, 1), "% of the positive PCA−AE gap")
by_asset.sort_values("PCA − AE", ascending=False).round(4).head(8)

# %%
month = pd.Series((e_pca - e_ae).mean(1), index=te.index).resample("ME").mean()
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]})
o = by_asset.sort_values("PCA − AE")
axs[0].barh(o["asset"], o["PCA − AE"], color=[S2 if v > 0 else S1 for v in o["PCA − AE"]], height=0.65)
axs[0].axvline(0, color=GRAY, lw=0.8); axs[0].tick_params(axis="y", labelsize=6.5)
axs[0].set_title(f"Gap by asset (k={K0}); > 0 means AE better", fontsize=9)
axs[1].bar(month.index, month.values, width=20, color=[S2 if v > 0 else S1 for v in month.values])
axs[1].axhline(0, color=GRAY, lw=0.8); axs[1].set_title("Gap by month (test period)", fontsize=9)
axs[1].tick_params(axis="x", labelsize=7, rotation=45)
for a in axs:
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/p2_gap_breakdown.png"); plt.show()

# %% [markdown]
# ## 5. Robustness: all 34 assets including crypto (May 2020 onward)
# Short sample: train 2020-05 → 2023, validation 2024, test 2025 → latest. Same protocol, activation fixed to the
# one chosen on the main panel at each k.

# %%
Xc = panel(list(R.columns.drop("CL=F")), "2020-05-01")
ctr, cva, cte = split(Xc, "2023-12-31", "2024-12-31")
cmu, csd = ctr.mean(), ctr.std()
Ctr, Cva, Cte = [((d - cmu) / csd).values.astype(np.float32) for d in (ctr, cva, cte)]
crow = []
for k in (3, 5, 10):
    pm = pca_mse(Ctr, Cte, k)[0]
    ae = [float(((Cte - recon(train_ae(Ctr, Cva, k, chosen.loc[k, "act"], s)[0], Cte)) ** 2).mean()) for s in SEEDS]
    crow.append(dict(k=k, PCA=pm, AE_mean=np.mean(ae), AE_sd=np.std(ae), gain_pct=100 * (1 - np.mean(ae) / pm)))
crypto = pd.DataFrame(crow)
print(f"Crypto panel: {Xc.shape[1]} assets, train {len(ctr)}, val {len(cva)}, test {len(cte)} days")
crypto.round(4)

# %%
json.dump({"main_panel": {"assets": MAIN, "n_days": int(len(Xm)), "train": len(tr), "val": len(va), "test": len(te),
                          "test_period": [str(te.index.min().date()), str(te.index.max().date())]},
           "comparison": json.loads(cmp.reset_index().rename(columns={"index": "k"}).to_json(orient="records")),
           "all_runs": json.loads(summ.to_json(orient="records")),
           "by_class_k3": json.loads(by_class.reset_index().to_json(orient="records")),
           "top3_share_of_gap": top3_share,
           "crypto_panel": json.loads(crypto.to_json(orient="records")),
           "zero_model_test_mse": float((Zte ** 2).mean())},
          open(f"{OUT}/p2_results.json", "w"), indent=1)
print("saved", OUT)
