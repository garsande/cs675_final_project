# %% [markdown]
# # P5 – Reconstruction error and future volatility
# **CS675 Mini-Project extension** · Kundan Singh, Sandeep Garg, Rajaram Patil, Joseph Strong
#
# **Question.** Does the pattern of today's cross-market returns – how badly an autoencoder reconstructs them –
# tell us anything about next week's S&P 500 volatility **beyond** what recent volatility already tells us?
#
# **Setup (course spec, Project 5), adapted to our dataset.**
# * Panel: daily simple returns of the 25 non-crypto assets used in P2 (10 indices, 7 commodities, 8 FX pairs),
#   S&P 500 trading days, 2008 → latest.
# * Blocks in time order:
#   1. **Autoencoder block** 2008–2012 (fit) + 2013 (validation: early stopping, activation choice).
#   2. **Calibration block** 2014–2019: compute the daily score, set its 20th/80th-percentile cut-offs, and fit the
#      forecasting regressions.
#   3. **Test block** 2020 → latest: forecasts at origins spaced five trading days apart.
# * Daily score S(t) = Σᵢ e(t,i)² / Σᵢ r(t,i)², with e = observed return − reconstruction, both in original return
#   units; days with a zero denominator are skipped.
# * Target: sample standard deviation of the five S&P 500 daily returns t+1 … t+5.
# * Baseline: linear regression on the trailing 5- and 20-day standard deviations of S&P 500 returns ending at t.
#   Augmented: the same regression plus two indicators, S(t) < 20th percentile and S(t) > 80th percentile.
# * Comparison: mean absolute forecast error on identical, non-overlapping test origins.
# * Extensions: PCA in place of the autoencoder at the same k; a continuous score; per-asset-class scores (the
#   lecture's "per-sector" variant); five autoencoder seeds; stability by period.
#
# Data: [Global Financial Markets Dataset (Kaggle, CC0)](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present).
# Code drafted with the help of Claude (Anthropic) and reviewed by the group.

# %%
import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))
OUT = "results_p5"; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
K = 3                  # bottleneck width (P2: the autoencoder's best relative result was at small k)
H = 5                  # forecast horizon (trading days)
ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}

DATA_PATH = os.environ.get("GFM_CSV", "global_financial_markets_2000_Now.csv")
if not os.path.exists(DATA_PATH):
    import kagglehub
    d = kagglehub.dataset_download("belbino/global-financial-markets-dataset-2010-present")
    DATA_PATH = os.path.join(d, "global_financial_markets_2000_Now.csv")
print("Using", DATA_PATH)

# %% [markdown]
# ## 1. Data, blocks and target

# %%
raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
types = raw.groupby("symbol")["asset_type"].first()
close = raw.pivot(index="date", columns="symbol", values="close").where(lambda x: x > 0)
cal = close.index[close["^GSPC"].notna()]
P = close.reindex(pd.date_range(close.index.min(), close.index.max())).ffill().reindex(cal)
R = P.pct_change()
ASSETS = [s for s in R.columns if types[s] != "Cryptocurrency" and s != "CL=F"]
X = R.loc["2008-01-02":, ASSETS].dropna(how="any")
sp = R["^GSPC"].reindex(X.index)

BLOCKS = {"ae_fit": ("2008-01-01", "2012-12-31"), "ae_val": ("2013-01-01", "2013-12-31"),
          "calib": ("2014-01-01", "2019-12-31"), "test": ("2020-01-01", "2100-01-01")}
blk = {k: X.loc[a:b].index for k, (a, b) in BLOCKS.items()}
for k, v in blk.items():
    print(f"{k:7s} {len(v):5d} days  {v.min().date()} – {v.max().date()}")

target = pd.concat([sp.shift(-j) for j in range(1, H + 1)], axis=1).std(axis=1, ddof=1)   # std of r(t+1..t+5)
target[sp.shift(-H).isna()] = np.nan
std5 = sp.rolling(5).std(); std20 = sp.rolling(20).std()


def origins(block, step=1, offset=0):
    """Origins whose whole 5-day target window lies inside the block."""
    idx = blk[block]
    pos = pd.Series(np.arange(len(X)), index=X.index)
    last = pos[idx[-1]]
    ok = (pos[idx] + H <= last).values & target.reindex(idx).notna().values & std20.reindex(idx).notna().values
    return idx[ok][offset::step]

cal_o, test_o = origins("calib"), origins("test", step=H)
print(f"calibration origins (daily): {len(cal_o)}   test origins (every {H}th day): {len(test_o)}")

# %% [markdown]
# ## 2. Autoencoder on the early block, and the daily reconstruction score

# %%
mu, sd = X.loc[blk["ae_fit"]].mean(), X.loc[blk["ae_fit"]].std()
Z = ((X - mu) / sd).astype(np.float32)


class AE(nn.Module):
    def __init__(self, d, k, act, hidden=16):
        super().__init__()
        A = ACTS[act]
        self.enc = nn.Sequential(nn.Linear(d, hidden), A(), nn.Linear(hidden, k))
        self.dec = nn.Sequential(nn.Linear(k, hidden), A(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(Ztr, Zva, k, act, seed, epochs=400, patience=30, bs=64):
    torch.manual_seed(seed)
    m = AE(Ztr.shape[1], k, act); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    xt, xv = torch.tensor(Ztr), torch.tensor(Zva); g = torch.Generator().manual_seed(seed)
    best, state, wait = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(xt), generator=g).split(bs):
            opt.zero_grad(); ((m(xt[idx]) - xt[idx]) ** 2).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(xv) - xv) ** 2).mean().item()
        if v < best - 1e-6:
            best, state, wait = v, {a: b.clone() for a, b in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    m.load_state_dict(state); return m, best


Zfit, Zval = Z.loc[blk["ae_fit"]].values, Z.loc[blk["ae_val"]].values
val_scores = {(a, s): train_ae(Zfit, Zval, K, a, s) for a in ACTS for s in SEEDS}
act_val = {a: np.mean([val_scores[(a, s)][1] for s in SEEDS]) for a in ACTS}
ACT = min(act_val, key=act_val.get)
print("validation MSE by activation:", {a: round(v, 4) for a, v in act_val.items()}, "→ chosen:", ACT)


def score_from_rec(Zrec):
    rec = Zrec * sd.values + mu.values                          # back to original return units
    e = X.values - rec
    num = (e ** 2).sum(1); den = (X.values ** 2).sum(1)
    S = pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=X.index)
    return S, pd.DataFrame(e, index=X.index, columns=ASSETS)


def ae_score(seed, act=ACT):
    m = val_scores[(act, seed)][0]
    with torch.no_grad():
        Zrec = m(torch.tensor(Z.values)).numpy()
    return score_from_rec(Zrec)


def pca_score(k=K):
    p = PCA(n_components=k).fit(Zfit)
    return score_from_rec(p.inverse_transform(p.transform(Z.values)))

S_ae, E_ae = ae_score(min(SEEDS, key=lambda s: val_scores[(ACT, s)][1]))
S_pca, E_pca = pca_score()
print("Score on calibration block: median", round(S_ae.loc[cal_o].median(), 3),
      "| correlation of AE and PCA scores:", round(S_ae.corr(S_pca), 3))

# %% [markdown]
# ## 3. Baseline vs augmented regression

# %%
def design(S, cut=None, kind="tails"):
    D = pd.DataFrame({"std5": std5, "std20": std20})
    if kind == "tails":
        D["low"] = (S < cut[0]).astype(float); D["high"] = (S > cut[1]).astype(float)
    elif kind == "continuous":
        D["log_score"] = np.log(S)
    return D


def compare(S, kind="tails", S_extra=None, test=test_o, calib=cal_o):
    cut = (S.loc[calib].quantile(0.2), S.loc[calib].quantile(0.8))
    base_X = design(S, kind="none")
    aug_X = design(S, cut, kind) if S_extra is None else pd.concat([design(S, kind="none"), S_extra], axis=1)
    out = {}
    for name, D in (("baseline", base_X), ("augmented", aug_X)):
        lr = LinearRegression().fit(D.loc[calib], target.loc[calib])
        f = pd.Series(lr.predict(D.loc[test]), index=test)
        out[name] = (f, lr, list(D.columns))
    eb = (target.loc[test] - out["baseline"][0]).abs(); ea = (target.loc[test] - out["augmented"][0]).abs()
    d = (eb - ea).values                                        # > 0: augmented better
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return dict(MAE_baseline=float(eb.mean()), MAE_augmented=float(ea.mean()),
                gain_pct=float(100 * (1 - ea.mean() / eb.mean())),
                diff_ci95=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                p_paired_t=float(stats.ttest_1samp(d, 0).pvalue), n_test=int(len(d)), cut=cut,
                coefs=dict(zip(out["augmented"][2], np.round(out["augmented"][1].coef_, 6))),
                f_base=out["baseline"][0], f_aug=out["augmented"][0])


main = compare(S_ae)
show = lambda r: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("f_")}
print("Main result (autoencoder, k=3, tail indicators):"); show(main)

# %% [markdown]
# MAEs are in daily-return units (0.01 = 1%). `gain_pct` is the relative reduction in MAE from adding the
# indicators; `diff_ci95` is a bootstrap interval for the mean reduction (valid because test origins don't overlap).

# %% [markdown]
# ## 4. Variants: PCA, continuous score, per-asset-class scores, seeds, origin offsets

# %%
rows = {"AE, tail indicators (spec)": main, "PCA (k=3), tail indicators": compare(S_pca),
        "AE, continuous log score": compare(S_ae, "continuous"),
        "PCA, continuous log score": compare(S_pca, "continuous")}
# per-asset-class scores (lecture variant: one relative error per "sector")
cls = pd.DataFrame({c: (E_ae[[a for a in ASSETS if types[a] == c]] ** 2).sum(1) /
                       (X[[a for a in ASSETS if types[a] == c]] ** 2).sum(1).replace(0, np.nan)
                    for c in ["Stock Index", "Commodity", "Currency"]})
cls_log = np.log(cls.clip(lower=1e-6)).add_prefix("log_score_")
# days when a whole class was closed have no score: fill with that class's calibration-block median
cls_log = cls_log.fillna(cls_log.loc[cal_o].median())
rows["AE, per-class continuous scores (3)"] = compare(S_ae, S_extra=cls_log)
var = pd.DataFrame({k: show(v) for k, v in rows.items()}).T[["MAE_baseline", "MAE_augmented", "gain_pct", "diff_ci95", "p_paired_t", "n_test"]]
var

# %%
seed_res = pd.DataFrame([show(compare(ae_score(s)[0])) for s in SEEDS], index=[f"seed {s}" for s in SEEDS])
off_res = pd.DataFrame([show(compare(S_ae, test=origins("test", step=H, offset=o))) for o in range(H)],
                       index=[f"offset {o}" for o in range(H)])
print("Across 5 autoencoder seeds: gain % mean", round(seed_res.gain_pct.mean(), 2), "sd", round(seed_res.gain_pct.std(), 2))
print("Across 5 origin offsets: gain % range", round(off_res.gain_pct.min(), 2), "to", round(off_res.gain_pct.max(), 2))
pd.concat([seed_res, off_res])[["MAE_baseline", "MAE_augmented", "gain_pct", "p_paired_t"]].round(6)

# %% [markdown]
# ## 5. Design question: high-error days are already volatile – does the score add anything?
# (a) How does the score relate to current volatility? (b) Within the same level of recent volatility, is next
# week's volatility different on low/high-score days? (c) Does the gain persist across periods?

# %%
tc = test_o
grp = pd.cut(S_ae.loc[tc], [-np.inf, main["cut"][0], main["cut"][1], np.inf], labels=["low score", "middle", "high score"])
vt = pd.qcut(std20.loc[tc], 3, labels=["calm", "normal", "turbulent"])
ann = np.sqrt(252) * 100
cond = (pd.DataFrame({"next_week_vol": target.loc[tc] * ann, "score": grp, "recent_vol": vt})
        .groupby(["recent_vol", "score"]).next_week_vol.agg(["mean", "count"]).round(1).unstack("score"))
print("Spearman corr(score, trailing 20-day vol) on test origins:",
      round(stats.spearmanr(S_ae.loc[tc], std20.loc[tc]).correlation, 3))
print("Share of test origins: low", round((grp == "low score").mean(), 3), " high", round((grp == "high score").mean(), 3))
cond

# %% [markdown]
# **Is the turbulent/low-score pattern real?** In the test block, low-score days in turbulent markets are followed by
# much higher volatility. Because we noticed that on test data, we check the same table on the earlier calibration
# block (2014–2019, non-overlapping origins) before drawing any conclusion.

# %%
co = origins("calib", step=H)
grp_c = pd.cut(S_ae.loc[co], [-np.inf, main["cut"][0], main["cut"][1], np.inf], labels=["low score", "middle", "high score"])
vt_c = pd.qcut(std20.loc[co], 3, labels=["calm", "normal", "turbulent"])
cond_calib = (pd.DataFrame({"next_week_vol": target.loc[co] * ann, "score": grp_c, "recent_vol": vt_c})
              .groupby(["recent_vol", "score"]).next_week_vol.agg(["mean", "count"]).round(1).unstack("score"))
cond_calib

# %%
per = []
for name, (a, b) in {"2020–2022": ("2020", "2022"), "2023–latest": ("2023", "2100")}.items():
    sub = tc[(tc >= a) & (tc <= f"{b}-12-31")]
    eb = (target.loc[sub] - main["f_base"].loc[sub]).abs().mean(); ea = (target.loc[sub] - main["f_aug"].loc[sub]).abs().mean()
    per.append(dict(period=name, n=len(sub), MAE_baseline=eb, MAE_augmented=ea, gain_pct=100 * (1 - ea / eb)))
yearly = pd.DataFrame({"MAE_base": (target.loc[tc] - main["f_base"]).abs(), "MAE_aug": (target.loc[tc] - main["f_aug"]).abs()}).groupby(tc.year).mean()
yearly["gain_pct"] = 100 * (1 - yearly.MAE_aug / yearly.MAE_base)
periods = pd.DataFrame(per)
print(periods.round(6)); yearly.round(6)

# %%
S1, S2, S3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]})
data = [target.loc[tc][grp == g] * ann for g in ["low score", "middle", "high score"]]
bp = axs[0].boxplot(data, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color="black"))
axs[0].set_xticks([1, 2, 3], ["Low score\n(< 20th pct)", "Middle", "High score\n(> 80th pct)"])
for b, c in zip(bp["boxes"], [S1, GRAY, S2]): b.set_facecolor(c); b.set_alpha(0.8)
axs[0].set_ylabel("Next-week S&P 500 volatility\n(annualized %)")
axs[0].set_title("Following week's volatility by today's score", fontsize=9)
x = np.arange(len(yearly)); w = 0.38
axs[1].bar(x - w / 2, yearly.MAE_base * 100, w - 0.03, color=GRAY, label="Baseline (std5, std20)")
axs[1].bar(x + w / 2, yearly.MAE_aug * 100, w - 0.03, color=S2, label="+ low/high score indicators")
axs[1].set_xticks(x, yearly.index); axs[1].set_ylabel("MAE (daily vol, %)")
axs[1].set_title("Forecast error by test year (non-overlapping weeks)", fontsize=9); axs[1].legend(frameon=False, fontsize=7.5)
for a in axs:
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/p5_score_and_mae.png"); plt.show()

# %%
json.dump({"activation": ACT, "k": K, "val_mse_by_act": act_val,
           "blocks": {k: [str(v.min().date()), str(v.max().date()), int(len(v))] for k, v in blk.items()},
           "n_calib_origins": int(len(cal_o)), "n_test_origins": int(len(test_o)),
           "main": show(main), "variants": json.loads(var.to_json(orient="index", default_handler=str)),
           "seeds": json.loads(seed_res.to_json(orient="index", default_handler=str)),
           "offsets": json.loads(off_res.to_json(orient="index", default_handler=str)),
           "conditional": cond.to_json(), "conditional_calib": cond_calib.to_json(), "periods": json.loads(periods.to_json(orient="records")),
           "yearly": json.loads(yearly.to_json()),
           "spearman_score_vol20": float(stats.spearmanr(S_ae.loc[tc], std20.loc[tc]).correlation)},
          open(f"{OUT}/p5_results.json", "w"), indent=1, default=str)
print("saved", OUT)

# %% [markdown]
# ## 6. Conclusion
# * **No added information.** Adding the low/high reconstruction-score indicators to the recent-volatility regression
#   changes the test MAE from 0.3807% to 0.3806% (daily volatility units), a 0.04% improvement with p = 0.72 over
#   345 non-overlapping weeks (2020 → 2026). The bootstrap interval for the improvement straddles zero.
# * **Robust null.** PCA at the same k, a continuous score, per-asset-class scores, five autoencoder seeds (mean gain
#   0.02% ± 0.05%) and all five origin offsets (−0.04% to +0.20%) give the same answer, in both 2020–2022 and
#   2023 → latest.
# * **The score is not just volatility.** Its rank correlation with trailing 20-day volatility is only −0.11, so it
#   measures something different (how *co-ordinated* today's moves were), but that information does not help
#   forecast next week's S&P 500 volatility once recent volatility is known.
# * **Design question.** On test data, turbulent weeks with a *low* score (broad, well-reconstructed moves such as
#   selloffs) were followed by much higher volatility. The same table on the calibration block does not show this,
#   so we treat it as a feature of the 2020–2026 sample (25 weeks), not a stable signal.
