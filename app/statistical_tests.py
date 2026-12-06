"""Paired held-out forecast evaluation; no model fitting required."""
import argparse
from pathlib import Path
from math import erfc, sqrt
import numpy as np
import pandas as pd


def dm_test(d, lag=5):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2 or not 0 <= lag < n:
        raise ValueError('Invalid HAC lag or sample size')
    z = d - d.mean()
    variance = z @ z / n
    for k in range(1, lag+1):
        variance += 2*(1-k/(lag+1))*(z[k:] @ z[:-k])/n
    if variance <= 0:
        return np.nan, np.nan
    stat = d.mean()/np.sqrt(variance/n)
    return stat, erfc(abs(stat)/sqrt(2))


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    # Count undefined tests conservatively in the family size.
    out[order] = np.minimum(1, np.maximum.accumulate(p[order]*(len(p)-np.arange(len(order)))))
    return out


def evaluate_statistics(predictions, repetitions=2000, block=10, window=60, seed=2938):
    p = predictions[['date','fold','model','actual','predicted']].copy()
    p['date'] = pd.to_datetime(p.date)
    if p.isna().any().any() or not np.isfinite(p[['actual','predicted']]).all().all():
        raise ValueError('Missing or nonfinite forecast data')
    if p.duplicated(['date','fold','model']).any():
        raise ValueError('Duplicate forecast keys')
    if p.groupby(['date','fold']).actual.nunique().ne(1).any():
        raise ValueError('Actual returns disagree across models')
    wide = p.pivot(index=['date','fold'],columns='model',values='predicted').sort_index()
    if wide.isna().any().any() or 'Zero return' not in wide or not wide['Zero return'].eq(0).all() or wide.index.get_level_values('date').duplicated().any():
        raise ValueError('Forecasts must share unique dates and a zero benchmark')
    y = p.drop_duplicates(['date','fold']).set_index(['date','fold']).actual.reindex(wide.index).to_numpy()
    n = len(y)
    if n <= 10 or repetitions < 1 or block < 1 or window < 1:
        raise ValueError('Invalid evaluation settings')
    folds = wide.index.get_level_values('fold').to_numpy()
    groups = [np.flatnonzero(folds==f) for f in pd.unique(folds)]
    rng = np.random.default_rng(seed)
    # Paired circular blocks sampled separately inside each outer fold.
    indices = []
    for g in groups:
        starts = rng.integers(0,len(g),size=(repetitions,int(np.ceil(len(g)/block))))
        indices.append(g[((starts[:,:,None]+np.arange(block))%len(g)).reshape(repetitions,-1)[:,:len(g)]])
    idx = np.concatenate(indices,axis=1)
    dm, ci, direction, rolling = [], [], [], []
    baseline = y*y
    up = y>0
    direction.append(dict(model='Always up',pooled_accuracy_pct=100*up.mean(),fold_mean_accuracy_pct=100*np.mean([up[g].mean() for g in groups]),difference_pp=0.))
    for name in wide:
        pred = wide[name].to_numpy(); loss=(y-pred)**2
        roll = pd.Series(loss).rolling(window,min_periods=window).mean().pow(.5)
        rolling.append(pd.DataFrame(dict(date=wide.index.get_level_values('date'),fold=folds,model=name,rolling_RMSE=roll)))
        if name=='Zero return': continue
        d=baseline-loss
        for lag in (0,5,10):
            stat,pval=dm_test(d,lag)
            dm.append(dict(model=name,HAC_lag=lag,mean_loss_difference=d.mean(),DM=stat,p_value=pval))
        delta=np.sqrt(baseline[idx].mean(axis=1))-np.sqrt(loss[idx].mean(axis=1))
        lo,hi=np.quantile(delta,[.025,.975])
        ci.append(dict(model=name,pooled_RMSE=np.sqrt(loss.mean()),RMSE_reduction=np.sqrt(baseline.mean())-np.sqrt(loss.mean()),CI_low=lo,CI_high=hi,block_length=block,repetitions=repetitions))
        correct=np.sign(pred)==np.sign(y)
        diff=correct.astype(float)-up.astype(float)
        dlo,dhi=np.quantile(100*diff[idx].mean(axis=1),[.025,.975])
        direction.append(dict(model=name,pooled_accuracy_pct=100*correct.mean(),fold_mean_accuracy_pct=100*np.mean([correct[g].mean() for g in groups]),difference_pp=100*diff.mean(),CI_low_pp=dlo,CI_high_pp=dhi))
    dm=pd.DataFrame(dm)
    dm['Holm_p']=dm.groupby('HAC_lag').p_value.transform(holm)
    return {'DM_tests':dm,'Bootstrap_RMSE':pd.DataFrame(ci),'Direction_benchmarks':pd.DataFrame(direction),'Rolling_RMSE':pd.concat(rolling,ignore_index=True)}


def plot_statistics(tables, output):
    import matplotlib.pyplot as plt
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    d=tables['DM_tests'].query('HAC_lag == 5').sort_values('Holm_p')
    ax=d.set_index('model')[['p_value','Holm_p']].plot.barh(figsize=(10,12)); ax.axvline(.05,ls='--'); ax.set_xlabel('Two-sided p-value'); ax.figure.tight_layout(); ax.figure.savefig(output/'dm_pvalues.png',dpi=200); plt.close(ax.figure)
    c=tables['Bootstrap_RMSE'].sort_values('RMSE_reduction'); fig,ax=plt.subplots(figsize=(10,12)); pos=np.arange(len(c)); ax.hlines(pos,c.CI_low,c.CI_high); ax.scatter(c.RMSE_reduction,pos); ax.set_yticks(pos,c.model); ax.axvline(0,ls='--'); ax.set_xlabel('Pooled RMSE reduction vs zero (95% pointwise CI)'); fig.tight_layout(); fig.savefig(output/'bootstrap_rmse.png',dpi=200); plt.close(fig)
    d=tables['Direction_benchmarks'].sort_values('pooled_accuracy_pct'); ax=d.set_index('model').pooled_accuracy_pct.plot.barh(figsize=(10,12)); ax.axvline(float(d.loc[d.model.eq('Always up'),'pooled_accuracy_pct'].iloc[0]),ls='--'); ax.set_xlabel('Pooled directional accuracy (%)'); ax.figure.tight_layout(); ax.figure.savefig(output/'direction_benchmarks.png',dpi=200); plt.close(ax.figure)
    r=tables['Rolling_RMSE']; names=['Zero return']+list(c.nlargest(3,'RMSE_reduction').model); ax=r[r.model.isin(names)].pivot(index='date',columns='model',values='rolling_RMSE').plot(figsize=(12,5)); ax.set_ylabel('Rolling RMSE'); ax.figure.tight_layout(); ax.figure.savefig(output/'rolling_rmse.png',dpi=200); plt.close(ax.figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--workbook',required=True); parser.add_argument('--output',default='results_statistics'); args=parser.parse_args()
    tables=evaluate_statistics(pd.read_excel(args.workbook,sheet_name='XGB_predictions'))
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    with pd.ExcelWriter(output/'statistical_evaluation.xlsx') as writer:
        for name,table in tables.items(): table.to_excel(writer,sheet_name=name,index=False)
    plot_statistics(tables,output)

if __name__=='__main__': main()
