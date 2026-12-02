import numpy as np
from app.statistics import describe_returns
from app.pca import analyze_pca


def test_correlation_matrix_is_symmetric_with_unit_diagonal(sample_returns):
    m = describe_returns(sample_returns)['Correlation'].to_numpy()
    assert np.allclose(m, m.T)
    assert np.allclose(np.diag(m), 1.0)


def test_pca_has_12_orthogonal_components_and_full_variance(sample_returns):
    results = analyze_pca(sample_returns)
    values = results['PCA_variance']
    weights = results['PCA_eigenvectors']
    assert len(values) == 12
    assert list(values.index) == [f'PC{i}' for i in range(1, 13)]
    assert np.isclose(values.explained_percent.sum(), 100)
    assert np.all(np.diff(values.explained_percent) <= 1e-10)
    assert np.allclose(weights.to_numpy().T @ weights.to_numpy(), np.eye(12))
