"""Model definitions and hyperparameter search spaces (scope: Dummy, LR, RF, HistGradientBoosting)."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.pipeline import RANDOM_STATE, build_preprocessor


def make_model(name, use_missing_flags=True, drop_borderline=False):
    """Return an unfitted Pipeline(preprocessing -> model)."""
    if name == "dummy":
        pre = build_preprocessor("tree", use_missing_flags, drop_borderline=drop_borderline)
        clf = DummyClassifier(strategy="prior")
    elif name == "logreg":
        pre = build_preprocessor("linear", use_missing_flags, drop_borderline=drop_borderline)
        clf = LogisticRegression(max_iter=2000)
    elif name == "rf":
        pre = build_preprocessor("tree", use_missing_flags, drop_borderline=drop_borderline)
        clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "hgb":
        pre = build_preprocessor("tree", use_missing_flags, drop_borderline=drop_borderline)
        clf = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=RANDOM_STATE)
    else:
        raise ValueError(name)
    return Pipeline([("prep", pre), ("model", clf)])


SEARCH_SPACES = {
    "logreg": {"model__C": [0.01, 0.1, 1, 10],
               "model__class_weight": [None, "balanced"]},
    "rf": {"model__max_depth": [10, 20, None],
           "model__min_samples_leaf": [1, 5, 20],
           "model__max_features": ["sqrt", 0.3],
           "model__class_weight": [None, "balanced_subsample"]},
    "hgb": {"model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 100],
            "model__l2_regularization": [0.0, 1.0]},
}