import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from heart import config, data


def test_clean_removes_duplicates_and_invalid_codes():
    raw = data.load_raw()
    df, rep = data.clean(raw)
    assert rep["rows_raw"] == len(raw)
    assert rep["rows_clean"] == len(df) == rep["rows_raw"] - rep["duplicates_removed"] - rep["invalid_codes_removed"]
    assert df.duplicated().sum() == 0
    assert df["ca"].between(0, 3).all() and df["thal"].between(1, 3).all()


def test_label_direction_matches_clinical_indicators():
    """target == DISEASE_CLASS must be the group with the clinically 'worse' indicators."""
    ev = data.label_evidence(data.clean(data.load_raw())[0])
    sick, healthy = ev[config.DISEASE_CLASS], ev[1 - config.DISEASE_CLASS]
    assert sick["exang"] > healthy["exang"]
    assert sick["oldpeak"] > healthy["oldpeak"]
    assert sick["ca"] > healthy["ca"]
    assert sick["thalach"] < healthy["thalach"]


def test_make_xy_marks_disease_class_as_one():
    df, _ = data.clean(data.load_raw())
    X, y = data.make_xy(df)
    assert list(X.columns) == config.FEATURES
    assert (y == (df[config.TARGET] == config.DISEASE_CLASS)).all()
