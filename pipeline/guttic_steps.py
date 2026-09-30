"""Preprocessing steps of the ML-GutTIC pipeline that learn from the training
data. They live in their own module so parallel workers can import them.

Both are fitted on the training people only and then applied unchanged to the
test people (design Step 3, Parts A-C).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class DropAllZero(BaseEstimator, TransformerMixin):
    """Step 3A: drop every feature that is zero for all training samples.

    A feature that is absent in every training person carries no information
    for learning (Lee & Lee 2024 chose features from the training data only;
    mikropml/OMA removes zero-variance features).
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_ = (X != 0).any(axis=0)
        if not self.keep_.any():
            raise ValueError("every feature is zero in the training data")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


class CLR(BaseEstimator, TransformerMixin):
    """Step 3B/3C: centred log-ratio transform.

    The pseudocount is half the smallest non-zero value of the training data
    (the rule of OMA/mia `pseudocount = TRUE` and of MMUPHin); it is added to
    every value before the log, and the same value is reused for test data.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        positive = X[X > 0]
        if positive.size == 0:
            raise ValueError("no non-zero value in the training data")
        self.pseudocount_ = positive.min() / 2.0
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        logged = np.log(np.asarray(X, dtype=float) + self.pseudocount_)
        return logged - logged.mean(axis=1, keepdims=True)
