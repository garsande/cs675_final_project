# %% [markdown]
# # P1 – Forecasting five-day market direction (S&P 500)
# **CS675 Mini-Project extension** · Kundan Singh, Sandeep Garg, Rajaram Patil, Joseph Strong
#
# **Question.** Can recent returns tell us whether the S&P 500 will finish higher five trading days from now,
# better than simply predicting "up" every day?
#
# **Setup (course spec, Project 1).**
# * Forecast made just after the close on day *t*. Label = 1 if M(t+h) > M(t), else 0, with h = 5 (also 10 and 20).
# * Features: trailing returns over 1, 5 and 20 sessions, M(t)/M(t−k) − 1. An *extended* set adds recent
#   volatility and trend features that worked for volatility in our main project.
# * Models: logistic regression, random forest and a small neural network (MLP). Settings are chosen on the
#   validation period; the probability cut-off is also tuned there.
# * Baseline: "always up", whose accuracy equals the share of positive forward returns on the dates scored.
# * Chronological split: train 2001–2014, validation 2015–2018, test 2019 → latest. Every forward window lies
#   entirely inside its own split.
# * Scored on **daily origins** and on **non-overlapping origins** (every h-th day), because adjacent labels
#   share h−1 daily returns.
#
# Data: [Global Financial Markets Dataset (Kaggle, CC0)](https://www.kaggle.com/datasets/belbino/global-financial-markets-dataset-2010-present).
# Code drafted with the help of Claude (Anthropic) and reviewed by the group.

# %%
import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]
OUT = "results_p1"; os.makedirs(OUT, exist_ok=True)

# ---- data location ---------------------------------------------------------------------------
# Local / uploaded file, or download from Kaggle on Colab (needs `pip install kagglehub`).
DATA_PATH = os.environ.get("GFM_CSV", "global_financial_markets_2000_Now.csv")
if not os.path.exists(DATA_PATH):
    import kagglehub
    d = kagglehub.dataset_download("belbino/global-financial-markets-dataset-2010-present")
    DATA_PATH = os.path.join(d, "global_financial_markets_2000_Now.csv")
print("Using", DATA_PATH)

# %% [markdown]
# ## 1. Market series and features
# The market level M(t) is the S&P 500 close (^GSPC). Trading days are the S&P 500's own sessions.

# %%
raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
sp = raw[raw.symbol == "^GSPC"].set_index("date").sort_index()
M = sp["close"]
print(f"S&P 500: {len(M):,} sessions, {M.index.min().date()} to {M.index.max().date()}")

r = M.pct_change()
F = pd.DataFrame(index=M.index)
for k in (1, 5, 20):
    F[f"ret_{k}"] = M / M.shift(k) - 1                     # spec features
F["vol_5"] = r.rolling(5).std()                            # extended features
F["vol_20"] = r.rolling(20).std()
F["sma200_gap"] = np.log(M / M.rolling(200).mean())
F["range_5"] = np.log(sp["high"] / sp["low"]).rolling(5).mean()
SPEC = ["ret_1", "ret_5", "ret_20"]
EXT = SPEC + ["vol_5", "vol_20", "sma200_gap", "range_5"]

SPLITS = {"train": ("2001-01-01", "2014-12-31"), "val": ("2015-01-01", "2018-12-31"), "test": ("2019-01-01", "2100-01-01")}


def make_xy(h):
    fwd = M.shift(-h) / M - 1                              # return from t to t+h
    y = (fwd > 0).astype(int)
    pos = pd.Series(np.arange(len(M)), index=M.index)
    parts = {}
    for name, (a, b) in SPLITS.items():
        idx = M.loc[a:b].index
        last = pos[idx[-1]]
        ok = (pos[idx] + h <= last) & F.loc[idx, EXT].notna().all(axis=1) & fwd.loc[idx].notna()
        idx = idx[ok.values]                                # whole forward window inside the split
        parts[name] = (F.loc[idx], y.loc[idx], fwd.loc[idx])
    return parts


p5 = make_xy(5)
for k, (X, y, _) in p5.items():
    print(f"{k:5s}: {len(y):5d} origins  {X.index.min().date()} – {X.index.max().date()}   share up = {y.mean():.3f}")

# %% [markdown]
# ## 2. Models, tuned on the validation period
# Each model's settings **and** its probability cut-off are chosen by validation accuracy. Random forest and
# MLP are run with 5 seeds; we report mean ± standard deviation.

# %%
GRIDS = {
    "Logistic": [dict(C=c) for c in (0.001, 0.01, 0.1, 1, 10)],
    "Random forest": [dict(max_depth=d, min_samples_leaf=l) for d in (2, 4, 6) for l in (50, 200)],
    "MLP": [dict(hidden_layer_sizes=hs, alpha=a) for hs in ((16,), (32, 16)) for a in (1e-3, 1e-1, 1.0)],
}
CUTS = np.round(np.arange(0.40, 0.61, 0.02), 2)


def build(name, params, seed):
    if name == "Logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, **params)
    return make_pipeline(StandardScaler(), MLPClassifier(max_iter=500, early_stopping=True,
                                                         random_state=seed, **params))


def fit_select(name, feats, parts, seed):
    (Xtr, ytr, _), (Xva, yva, _) = parts["train"], parts["val"]
    best = None
    for params in GRIDS[name]:
        m = build(name, params, seed).fit(Xtr[feats], ytr)
        p = m.predict_proba(Xva[feats])[:, 1]
        for c in CUTS:
            acc = accuracy_score(yva, p > c)
            if best is None or acc > best[0] + 1e-12:
                best = (acc, params, c)
    acc, params, cut = best
    # refit on train only (validation is kept for selection; test untouched)
    m = build(name, params, seed).fit(Xtr[feats], ytr)
    return m, params, cut, acc


def nonoverlap_acc(y, pred, h):
    """Accuracy on every h-th origin starting at offset 0, plus the min/max over the h possible offsets.
    (Averaging over all h offsets would just reproduce the daily accuracy, so we report one series and the spread.)"""
    accs = [accuracy_score(y.iloc[o::h], pred[o::h]) for o in range(h)]
    return float(accs[0]), float(np.min(accs)), float(np.max(accs)), int(len(y.iloc[0::h]))


def nonoverlap_gain(y, pred, h, B=2000, seed=0):
    """Gain (pp) of model over always-up on non-overlapping origins: offset-0 value, range over offsets,
    and an i.i.d. bootstrap 95% CI for offset 0 (non-overlapping labels share no returns)."""
    rng = np.random.default_rng(seed)
    gains = []
    for o in range(h):
        yy = y.values[o::h]; pp = np.asarray(pred)[o::h]
        gains.append(100 * (np.mean(pp == yy) - np.mean(yy == 1)))
    yy = y.values[0::h]; d = (np.asarray(pred)[0::h] == yy).astype(float) - (yy == 1).astype(float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() * 100 for _ in range(B)]
    return gains[0], min(gains), max(gains), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), len(yy)


def block_boot_gain(y, pred, base_pred, block=20, B=2000, seed=0):
    """95% CI of (model − baseline) accuracy with a moving-block bootstrap (handles overlap)."""
    rng = np.random.default_rng(seed)
    d = (np.asarray(pred) == y.values).astype(float) - (np.asarray(base_pred) == y.values).astype(float)
    n = len(d); nb = int(np.ceil(n / block)); g = []
    for _ in range(B):
        s = rng.integers(0, n - block + 1, nb)
        g.append(np.concatenate([d[i:i + block] for i in s])[:n].mean())
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def evaluate(h, feats, label):
    parts = make_xy(h)
    Xte, yte, fte = parts["test"]
    base = np.ones(len(yte), dtype=int)
    rows, preds = [], {}
    b_daily = accuracy_score(yte, base)
    b_no = nonoverlap_acc(yte, base, h)
    rows.append(dict(model="Always up", features="-", h=h, acc_daily=b_daily, gain_pp=0.0,
                     acc_nonoverlap=b_no[0], gain_no_pp=0.0, share_up=1.0, auc=np.nan))
    for name in GRIDS:
        seeds = [0] if name == "Logistic" else SEEDS
        res = []
        for s in seeds:
            m, params, cut, vacc = fit_select(name, feats, parts, s)
            p = m.predict_proba(Xte[feats])[:, 1]
            pr = (p > cut).astype(int)
            no = nonoverlap_acc(yte, pr, h)
            res.append(dict(acc=accuracy_score(yte, pr), no=no[0], ng=nonoverlap_gain(yte, pr, h), auc=roc_auc_score(yte, p),
                            up=pr.mean(), params=params, cut=float(cut), vacc=vacc, pred=pr))
        a = np.array([x["acc"] for x in res]); n_ = np.array([x["no"] for x in res])
        preds[name] = res[0]["pred"]
        rows.append(dict(model=name, features=label, h=h, acc_daily=a.mean(), acc_daily_sd=a.std(),
                         gain_pp=100 * (a.mean() - b_daily), acc_nonoverlap=n_.mean(),
                         gain_no_pp=100 * (n_.mean() - b_no[0]),
                         gain_no_range_pp=(round(res[0]["ng"][1], 2), round(res[0]["ng"][2], 2)),
                         gain_no_ci95_pp=tuple(round(v, 2) for v in res[0]["ng"][3]), n_nonoverlap=res[0]["ng"][4],
                         share_up=np.mean([x["up"] for x in res]),
                         auc=np.mean([x["auc"] for x in res]), val_acc=np.mean([x["vacc"] for x in res]),
                         params=str(res[0]["params"]), cutoff=res[0]["cut"],
                         gain_ci95_pp=tuple(100 * v for v in block_boot_gain(yte, res[0]["pred"], base))))
    return pd.DataFrame(rows), preds, (Xte, yte, fte)


# %% [markdown]
# ## 3. Results – five-day horizon

# %%
tabs, store = [], {}
for feats, label in ((SPEC, "1/5/20-day returns"), (EXT, "extended")):
    t, preds, test = evaluate(5, feats, label)
    tabs.append(t); store[label] = (preds, test)
res5 = pd.concat(tabs).drop_duplicates(subset=["model", "features"])
cols = ["model", "features", "acc_daily", "acc_daily_sd", "gain_pp", "gain_ci95_pp", "acc_nonoverlap",
        "gain_no_pp", "gain_no_range_pp", "gain_no_ci95_pp", "n_nonoverlap", "share_up", "auc", "cutoff", "params"]
print(f"Test origins: {len(store['extended'][1][1])} daily, about {len(store['extended'][1][1])//5} non-overlapping")
res5[cols].round(4)

# %% [markdown]
# **How to read this.** `gain_pp` is the model's accuracy minus "always up" in percentage points, on the same test
# dates. `gain_ci95_pp` is a 95% moving-block-bootstrap interval for that gain (20-day blocks, which respects the
# overlap of adjacent labels). `acc_nonoverlap` scores only every fifth origin (starting at the first test date); `gain_no_range_pp` shows how the
gain changes across the five possible starting offsets, and `gain_no_ci95_pp` is an ordinary bootstrap interval,
valid because non-overlapping labels share no daily returns. For random forest and MLP, the range and both
intervals are for seed 0; the accuracy columns are the mean over 5 seeds.
# `share_up` is how often the model says "up".

# %% [markdown]
# ## 4. Design question: is a run of correct calls just one sustained rally?
# Adjacent five-day labels share four daily returns, so one long rally produces a long run of correct "up" calls.
# We (a) score non-overlapping origins (above), and (b) measure how much of each model's correct calls sit in long
# runs, compared with "always up".

# %%
def run_stats(correct, min_len=20):
    runs, cur = [], 0
    for c in correct:
        if c: cur += 1
        else:
            if cur: runs.append(cur)
            cur = 0
    if cur: runs.append(cur)
    runs = np.array(runs) if runs else np.array([0])
    return dict(longest_run=int(runs.max()), share_correct_in_runs_ge20=float(runs[runs >= min_len].sum() / max(1, runs.sum())))

preds, (Xte, yte, fte) = store["extended"]
rs = {"Always up": run_stats(yte.values == 1)}
for k, v in preds.items():
    rs[k] = run_stats(v == yte.values)
pd.DataFrame(rs).T

# %% [markdown]
# ## 5. Accuracy by period (test years)

# %%
yr = pd.DataFrame({"Always up": (yte == 1).groupby(yte.index.year).mean()})
for k, v in preds.items():
    yr[k] = pd.Series(v == yte.values, index=yte.index).groupby(yte.index.year).mean()
yr["n_origins"] = yte.groupby(yte.index.year).size()
display_yr = (yr.drop(columns="n_origins") * 100).round(1).assign(n=yr["n_origins"])
print(display_yr)

S1, S2, S3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8b86"
fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
x = np.arange(len(yr)); w = 0.2
for i, (c, col) in enumerate([("Always up", GRAY), ("Logistic", S1), ("Random forest", S2), ("MLP", S3)]):
    ax.bar(x + (i - 1.5) * w, yr[c] * 100, width=w - 0.02, color=col, label=c)
ax.set_xticks(x, yr.index); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(30, 90)
ax.axhline(50, color="#c9c8c2", lw=0.8)
ax.set_title("Five-day direction accuracy by test year (extended features)")
ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/p1_accuracy_by_year.png"); plt.show()

# %% [markdown]
# ## 6. Optional extension: 10- and 20-day horizons
# Labels **and** the always-up baseline are recomputed for each horizon.

# %%
hz = []
for h in (5, 10, 20):
    t, _, (_, yh, _) = evaluate(h, EXT, "extended")
    t["test_share_up"] = yh.mean(); hz.append(t)
horizons = pd.concat(hz)
horizons[["h", "model", "acc_daily", "gain_pp", "gain_ci95_pp", "acc_nonoverlap", "gain_no_pp", "gain_no_range_pp", "gain_no_ci95_pp", "n_nonoverlap", "share_up", "test_share_up"]].round(4)

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=150)
for c, col in [("Logistic", S1), ("Random forest", S2), ("MLP", S3)]:
    d = horizons[horizons.model == c]
    ax.plot(d.h, d.gain_no_pp, marker="o", color=col, label=c)
ax.axhline(0, color=GRAY, lw=1)
ax.set_xticks([5, 10, 20]); ax.set_xlabel("Horizon (trading days)")
ax.set_ylabel("Gain over always-up (pp)\nnon-overlapping origins")
ax.set_title("Does a longer horizon help the models?")
ax.legend(frameon=False, fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/p1_gain_by_horizon.png"); plt.show()

# %% [markdown]
# ## 7. Stability across market periods
# Repeat the five-day comparison with an earlier test block: train 2001–2008, validate 2009–2011, test 2012–2018.

# %%
SPLITS_MAIN = dict(SPLITS)
SPLITS.update({"train": ("2001-01-01", "2008-12-31"), "val": ("2009-01-01", "2011-12-31"), "test": ("2012-01-01", "2018-12-31")})
early, _, (_, ye, _) = evaluate(5, EXT, "extended")
SPLITS.clear(); SPLITS.update(SPLITS_MAIN)
early["test_share_up"] = ye.mean()
early[["model", "acc_daily", "gain_pp", "gain_ci95_pp", "acc_nonoverlap", "gain_no_pp", "gain_no_range_pp", "gain_no_ci95_pp", "share_up", "test_share_up"]].round(4)

# %%
def to_json(df):
    return json.loads(df.drop(columns=[c for c in df.columns if c == "params"], errors="ignore").to_json(orient="records"))

json.dump({"h5": to_json(res5), "runs": rs, "by_year": json.loads(display_yr.to_json()),
           "horizons": to_json(horizons), "early_block": to_json(early),
           "test_period": [str(yte.index.min().date()), str(yte.index.max().date())],
           "n_test_daily": int(len(yte))}, open(f"{OUT}/p1_results.json", "w"), indent=1, default=str)
print("saved", OUT)

# %% [markdown]
# ## 8. Conclusion
# * On 2019–2026 test dates the S&P 500 finished higher five days later 60.6% of the time, so "always up" scores 60.6%.
# * No model beats it in a meaningful way. The best (logistic regression, extended features) gains +0.5 pp on daily
#   origins with a 95% interval that includes zero; on non-overlapping origins the gain is 0.0 pp (0 to +1.3 pp
#   across offsets). The spec features alone (1/5/20-day returns) lose 0.3–1.0 pp.
# * Every tuned model learns to say "up" 95–100% of the time. At 10 and 20 days the baseline rises to 64% and 69%
#   and the models collapse completely into "always up".
# * The earlier test block (2012–2018) gives the same answer: all models are 0.2–0.4 pp below always-up.
# * Non-overlapping scoring changes the picture mostly through uncertainty: only ~395 independent five-day windows,
#   so a ±1.3 pp interval, larger than any gain we found.
