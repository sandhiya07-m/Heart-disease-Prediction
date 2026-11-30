"""Model candidates, preprocessing and evaluation helpers."""
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from . import config

# Newer scikit-learn versions announce that SVC(probability=True) will change; harmless here.
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), config.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.ONEHOT),
        ("pass", "passthrough", config.PASSTHROUGH),
    ])


def candidates():
    """Name -> estimator. The first one mirrors the original notebook (but scaled)."""
    seed = config.SEED
    return {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "SVM (RBF)": SVC(probability=True, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                random_state=seed),
        "Gradient boosting": GradientBoostingClassifier(random_state=seed),
    }


def build_pipeline(estimator):
    return Pipeline([("prep", preprocessor()), ("clf", estimator)])


SCORING = {"accuracy": "accuracy", "roc_auc": "roc_auc", "precision": "precision",
           "recall": "recall", "f1": "f1"}


def cross_validate_all(X, y):
    """Repeated stratified k-fold CV of every candidate. Returns {name: {metric: (mean, std)}}."""
    cv = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=config.CV_REPEATS,
                                 random_state=config.SEED)
    out = {}
    for name, est in candidates().items():
        res = cross_validate(build_pipeline(est), X, y, cv=cv, scoring=SCORING, n_jobs=1)
        out[name] = {m: (float(np.mean(res[f"test_{m}"])), float(np.std(res[f"test_{m}"])))
                     for m in SCORING}
    return out


def wilson_interval(correct, n, z=1.96):
    """95 % confidence interval for an accuracy measured on n test samples."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))
