"""Nested chronological model selection; preprocessing is fitted inside CV."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


def tune_model(model, train, test, direct, cross, components, n_iter=12, return_pipeline=False):
    transformers = [('direct', 'passthrough', direct)]
    if cross:
        transformers.append(('pca', Pipeline([('scale', StandardScaler()),
                            ('pca', PCA(n_components=components))]), cross))
    pipe = Pipeline([('features', ColumnTransformer(transformers)), ('model', model)])
    if model.__class__.__name__ == 'XGBRegressor':
        space = dict(n_estimators=[100,200,300,500], max_depth=[2,3,4,5],
                     learning_rate=[.01,.03,.05,.1], subsample=[.6,.8,1.],
                     colsample_bytree=[.6,.8,1.], reg_alpha=[0,.01,.1,1],
                     reg_lambda=[.5,1,5,10], min_child_weight=[1,3,5,10])
    else:
        space = dict(n_estimators=[100,200,300,500], max_depth=[3,5,7,10],
                     min_samples_leaf=[5,10,15,20], min_samples_split=[2,5,10,20],
                     max_features=[.5,.8,1.])
    search = RandomizedSearchCV(pipe, {'model__'+k:v for k,v in space.items()},
        n_iter=n_iter, cv=TimeSeriesSplit(n_splits=3), scoring='neg_root_mean_squared_error',
        random_state=2938, n_jobs=1, refit=True, error_score='raise')
    search.fit(train.drop(columns='target'), train.target)
    pred = search.predict(test.drop(columns='target'))
    params = {k.removeprefix('model__'):v for k,v in search.best_params_.items()}
    return (pred, -search.best_score_, params, search.best_estimator_) if return_pipeline else (pred, -search.best_score_, params)
