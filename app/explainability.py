"""Held-out TreeSHAP explanations for fitted outer-fold pipelines."""
import numpy as np
import pandas as pd

SELECTED = {'XGBoost Bollinger', 'XGBoost returns', 'Random Forest PCA',
            'Random Forest Bollinger', 'XGBoost all features', 'Random Forest all features'}


def explain_fold(pipe, test, direct, cross, components, fold, name, limit=100):
    import shap
    if limit < 1:
        raise ValueError('SHAP sample limit must be positive')
    sample = test.iloc[np.linspace(0, len(test)-1, min(limit, len(test)), dtype=int)]
    raw = sample.drop(columns='target')
    names = list(direct) + ([f'PC{i+1}' for i in range(components)] if cross else [])
    x = np.asarray(pipe.named_steps['features'].transform(raw))
    explanation = shap.TreeExplainer(pipe.named_steps['model'], feature_perturbation='tree_path_dependent')(x)
    values = np.asarray(explanation.values)
    base = np.broadcast_to(np.asarray(explanation.base_values).reshape(-1), (len(x),))
    pred = pipe.predict(raw)
    np.testing.assert_allclose(base + values.sum(axis=1), pred, atol=1e-6, rtol=1e-4)
    return pd.DataFrame([dict(model=name, fold=fold, date=date, feature=feature,
        feature_value=x[i,j], shap_value=values[i,j], base_value=base[i], predicted=pred[i])
        for i,date in enumerate(sample.index) for j,feature in enumerate(names)])


def summarize_shap(rows):
    # Keep PCs fold-specific: their loadings and signs can change between fits.
    return (rows.groupby(['model','fold','feature']).shap_value
            .agg(mean_abs_shap=lambda s: s.abs().mean(), mean_shap='mean', observations='size').reset_index())


def plot_shap(rows, output):
    from pathlib import Path
    import matplotlib.pyplot as plt
    import shap
    output = Path(output)
    for (model, fold), g in rows.groupby(['model','fold']):
        stem = model.lower().replace(' ','_') + f'_fold{fold}'
        names = g.feature.drop_duplicates().tolist()
        v = g.pivot(index='date',columns='feature',values='shap_value')[names]
        x = g.pivot(index='date',columns='feature',values='feature_value')[names]
        base = g.groupby('date').base_value.first().reindex(v.index).to_numpy()
        exp = shap.Explanation(values=v.to_numpy(), base_values=base, data=x.to_numpy(), feature_names=names)
        for suffix, draw in [('beeswarm', lambda: shap.plots.beeswarm(exp,show=False)),
                             ('importance', lambda: shap.plots.bar(exp,show=False)),
                             ('waterfall', lambda: shap.plots.waterfall(exp[-1],show=False))]:
            plt.figure(); draw(); plt.gcf().savefig(output/f'shap_{stem}_{suffix}.png',dpi=200,bbox_inches='tight'); plt.close('all')
        top = v.abs().mean().idxmax()
        fig, ax = plt.subplots(); ax.scatter(x[top],v[top],s=12,alpha=.6); ax.set(xlabel=top,ylabel='SHAP contribution (return)',title=f'{model} — fold {fold}'); fig.tight_layout(); fig.savefig(output/f'shap_{stem}_dependence.png',dpi=200); plt.close(fig)
