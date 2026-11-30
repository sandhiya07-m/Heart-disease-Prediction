"""Loading the trained model and making predictions for the app."""
import json

import joblib
import pandas as pd

from . import config, data, model as model_lib


def train_quick():
    """Fit the default model on all cleaned data (used if no saved model can be loaded)."""
    df, _ = data.clean(data.load_raw())
    X, y = data.make_xy(df)
    pipe = model_lib.build_pipeline(model_lib.candidates()["Logistic regression"])
    return pipe.fit(X, y)


def load_model(path=config.MODEL_PATH):
    """Load the saved pipeline; if it is missing or was saved with an incompatible
    scikit-learn version, silently fall back to a quick re-training (takes about a second)."""
    try:
        return joblib.load(path), "loaded"
    except Exception:
        return train_quick(), "retrained"


def predict_proba(model, values):
    """Probability (0-1) that the profile looks like the heart-disease group."""
    row = pd.DataFrame([{f: float(values[f]) for f in config.FEATURES}])
    return float(model.predict_proba(row)[0, 1])


def model_info(path=config.RESULTS_DIR / "metrics.json"):
    return json.loads(path.read_text()) if path.exists() else None
