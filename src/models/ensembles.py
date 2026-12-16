"""Hand-written Stacking and Blending regressors used in the ML baselines."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class StackingRegressor(BaseEstimator, RegressorMixin):
    # NOTE: the meta-model is fit on in-sample predictions of the base models
    # (same as the original notebook).
    def __init__(self, base_models, meta_model):
        self.base_models = base_models
        self.meta_model = meta_model
        self.trained_base_models = []

    def fit(self, X, y):
        meta_features = []
        for name, model in self.base_models:
            model.fit(X, y)
            self.trained_base_models.append((name, model))
            meta_features.append(model.predict(X))
        self.meta_model.fit(np.column_stack(meta_features), y)
        return self

    def predict(self, X):
        meta_features = [model.predict(X) for _, model in self.trained_base_models]
        return self.meta_model.predict(np.column_stack(meta_features))


class BlendingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_models, meta_model, validation_split=0.2):
        self.base_models = base_models
        self.meta_model = meta_model
        self.validation_split = validation_split
        self.trained_base_models = []

    def fit(self, X, y):
        split_idx = int(len(X) * (1 - self.validation_split))
        X_train_split, X_blend = X[:split_idx], X[split_idx:]
        y_train_split, y_blend = y[:split_idx], y[split_idx:]

        meta_features = []
        for name, model in self.base_models:
            model.fit(X_train_split, y_train_split)
            self.trained_base_models.append((name, model))
            meta_features.append(model.predict(X_blend))

        self.meta_model.fit(np.column_stack(meta_features), y_blend)
        return self

    def predict(self, X):
        meta_features = [model.predict(X) for _, model in self.trained_base_models]
        return self.meta_model.predict(np.column_stack(meta_features))
