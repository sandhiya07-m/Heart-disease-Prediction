"""Settings shared by training, prediction and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "heart_disease_data.csv"
MODEL_PATH = ROOT / "models" / "heart_model.joblib"
RESULTS_DIR = ROOT / "results"
README = ROOT / "README.md"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
TARGET = "target"

# Which value of the CSV's `target` column marks the patients WITH heart disease.
# The dataset documentation says 1, but the data itself shows the opposite (see
# `label_evidence()` in data.py and the README): the group with target == 1 has far less
# exercise-induced angina, less ST depression, fewer blocked vessels and a higher maximum
# heart rate. The pipeline therefore models "disease-like profile" = (target == DISEASE_CLASS).
DISEASE_CLASS = 0

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ONEHOT = ["cp", "restecg", "slope", "thal"]
PASSTHROUGH = ["sex", "fbs", "exang", "ca"]

# Codes outside the documented ranges (data-entry errors in the public file) are removed.
VALID_RANGES = {"ca": (0, 3), "thal": (1, 3)}

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS, CV_REPEATS = 5, 5
