import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from heart import config, data, model as ml, predict

HIGH = dict(age=62, sex=0, cp=0, trestbps=140, chol=268, fbs=0, restecg=0, thalach=110,
            exang=1, oldpeak=3.6, slope=0, ca=2, thal=3)       # many risk indicators
LOW = dict(age=40, sex=1, cp=2, trestbps=120, chol=200, fbs=0, restecg=1, thalach=180,
           exang=0, oldpeak=0.0, slope=2, ca=0, thal=2)         # few risk indicators


@pytest.fixture(scope="module")
def pipe():
    df, _ = data.clean(data.load_raw())
    X, y = data.make_xy(df)
    return ml.build_pipeline(ml.candidates()["Logistic regression"]).fit(X, y)


def test_probabilities_are_valid(pipe):
    for v in (HIGH, LOW):
        assert 0.0 <= predict.predict_proba(pipe, v) <= 1.0


def test_high_risk_profile_scores_above_low_risk_profile(pipe):
    assert predict.predict_proba(pipe, HIGH) > 0.5 > predict.predict_proba(pipe, LOW)


def test_wilson_interval_contains_the_estimate():
    lo, hi = ml.wilson_interval(52, 60)
    assert lo < 52 / 60 < hi


def test_load_model_falls_back_when_file_missing(tmp_path):
    model, source = predict.load_model(tmp_path / "missing.joblib")
    assert source == "retrained" and 0 <= predict.predict_proba(model, LOW) <= 1


def test_streamlit_app_runs_and_answers():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()                       # the form's submit button
    assert not at.exception
    assert any("Similarity" in s.value for s in at.subheader)
