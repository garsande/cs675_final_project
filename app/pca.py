"""Descriptive PCA on 12 assets; not used directly in future prediction."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def analyze_pca(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    standardized = StandardScaler().fit_transform(returns)
    pca = PCA(n_components=returns.shape[1]).fit(standardized)
    names = [f'PC{i}' for i in range(1, returns.shape[1] + 1)]
    explained = pd.DataFrame({
        'eigenvalue': pca.explained_variance_,
        'explained_percent': 100 * pca.explained_variance_ratio_,
        'cumulative_percent': 100 * np.cumsum(pca.explained_variance_ratio_),
    }, index=names)
    weights = pd.DataFrame(pca.components_.T, index=returns.columns, columns=names)
    loadings = weights.mul(np.sqrt(pca.explained_variance_), axis=1)
    scores = pd.DataFrame(pca.transform(standardized), index=returns.index, columns=names)
    return {
        'PCA_variance': explained, 'PCA_eigenvectors': weights,
        'PCA_loadings': loadings, 'PCA_scores': scores,
    }
