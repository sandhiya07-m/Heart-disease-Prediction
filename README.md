# Heart Disease Risk-Profile Prediction

![tests](https://github.com/YOUR-USERNAME/heart-disease-prediction/actions/workflows/tests.yml/badge.svg)

A small machine-learning project that estimates, from 13 routine clinical measurements, how closely a patient's profile resembles the patients with heart disease in the classic Cleveland heart-disease dataset (303 patients). A Streamlit web app lets you enter the values and see the model's estimate.

> **This is an educational project, not a medical device.** It must not be used to diagnose, rule out or treat any condition. See [Limitations](#limitations).

## What was done

- Replaced a single unscaled logistic regression on one 61-patient test split with a **cross-validated comparison of four models** (logistic regression, SVM, random forest, gradient boosting) and a separate hold-out test.
- Cleaned the data (duplicates, invalid category codes) and documented exactly what was removed.
- **Checked the direction of the label** (see the next section) - this changes what the app should tell the user.
- Rebuilt the app with proper input widgets, a probability output and a disclaimer, and removed the hard-coded path to a model file on another computer.
- Added tests.

## The label direction

Descriptions of this file usually say `target = 1` means heart disease, but the data itself says otherwise. Patients with `target = 1` have **much less** exercise-induced angina, **lower** ST depression, **fewer** blocked vessels and a **higher** maximum heart rate than patients with `target = 0` - the opposite of what those indicators mean clinically (table under *Results*). This project therefore treats `target = 0` as the *disease-like* group (`DISEASE_CLASS = 0` in `heart/config.py`) and reports every metric for that class. A test (`tests/test_data.py`) fails if a different copy of the data contradicts this. If you obtain the data from a source where the coding differs, change `DISEASE_CLASS`.

## Data

Heart Disease dataset (Cleveland subset, 303 patients, 13 features) from the UCI Machine Learning Repository: Janosi, Steinbrunn, Pfisterer, Detrano.

<!-- DATA:START -->
- **Rows:** 303 in the CSV, 1 exact duplicate and 6 rows with invalid category codes (`ca` outside 0-3 or `thal` outside 1-3) removed -> **296** patients.
- **Class balance:** about 54% of patients are in the larger class, so a model that always guesses it would already score 54.1%.
<!-- DATA:END -->

Features: age, sex, chest pain type (`cp`), resting blood pressure (`trestbps`), cholesterol (`chol`), fasting blood sugar > 120 mg/dl (`fbs`), resting ECG (`restecg`), maximum heart rate (`thalach`), exercise-induced angina (`exang`), ST depression (`oldpeak`), slope of the ST segment (`slope`), number of major vessels coloured by fluoroscopy (`ca`) and thalassemia (`thal`).

## Method

1. Numeric features are standardised, `cp`, `restecg`, `slope` and `thal` are one-hot encoded, the rest pass through (all inside a scikit-learn `Pipeline`, so nothing leaks from the test folds).
2. Four models are compared with **repeated stratified 5-fold cross-validation** (25 fits each).
3. The best model by ROC-AUC is evaluated **once** on a held-out 20 % test set, with a confidence interval on accuracy.
4. The deployed model is then re-fitted on all the data.

## Results

<!-- RESULTS:START -->
**Model comparison** - repeated stratified 5-fold cross-validation (5 repeats) on all 296 patients; the positive class is the *disease-like profile*. Mean ± standard deviation over the 25 folds:

| Model | Accuracy | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| **Logistic regression** | 0.849 ± 0.043 | 0.911 ± 0.036 | 0.803 ± 0.073 | 0.865 ± 0.065 | 0.830 ± 0.049 |
| SVM (RBF) | 0.830 ± 0.047 | 0.898 ± 0.035 | 0.773 ± 0.081 | 0.849 ± 0.064 | 0.806 ± 0.056 |
| Random forest | 0.836 ± 0.039 | 0.908 ± 0.035 | 0.801 ± 0.060 | 0.839 ± 0.061 | 0.818 ± 0.043 |
| Gradient boosting | 0.796 ± 0.047 | 0.876 ± 0.042 | 0.763 ± 0.082 | 0.791 ± 0.065 | 0.774 ± 0.055 |

The best model by ROC-AUC (**Logistic regression**) was then evaluated once on a held-out 20 % test set of **60 patients** it had not seen:

| Metric | Value |
|---|---|
| Accuracy | 86.7% (95 % CI 76%-93%) |
| ROC-AUC | 0.955 |
| Sensitivity (disease-like found) | 82.1% |
| Specificity | 90.6% |
| Precision | 88.5% |

With so few test patients the confidence interval is wide: treat the hold-out figure as approximate and prefer the cross-validated numbers above.

| Confusion matrix | ROC curve | Model comparison |
|---|---|---|
| ![cm](results/confusion_matrix.png) | ![roc](results/roc_curve.png) | ![cmp](results/model_comparison.png) |

**Label check** - mean value of four clinical indicators per `target` value in the cleaned data:

| Group | Exercise angina | ST depression | Blocked vessels | Max heart rate |
|---|---|---|---|---|
| `target = 0` | 0.54 | 1.60 | 1.15 | 139 |
| `target = 1` | 0.14 | 0.60 | 0.28 | 159 |
<!-- RESULTS:END -->

## Limitations

- **Tiny dataset:** about 300 patients from one clinic and one period. Estimates are uncertain (see the confidence interval) and will not necessarily hold for other populations.
- **Not a diagnosis:** the model estimates similarity to a labelled group, not whether a person has or will get heart disease. It ignores symptoms, history and everything else a clinician considers.
- **Label coding:** the label direction had to be inferred from the data (see above), and the numeric codes of several categorical features (`cp`, `restecg`, `slope`, `thal`) are documented inconsistently between copies of this dataset, so the app shows them as codes.
- **Data quality:** the public file contains a duplicate row and a few invalid codes (removed).
- **No external validation:** the model was never tested on patients from a different source.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python train.py                # trains, evaluates, saves the model, fills in this README
streamlit run app.py           # starts the web app
pytest                         # (optional) pip install -r requirements-dev.txt first
```

If `models/heart_model.joblib` is missing or was saved with a different scikit-learn version, the app quietly re-trains a quick model, so it also runs on a fresh clone.

## Deploying

The easiest free option is [Streamlit Community Cloud](https://streamlit.io/cloud): push this repository to GitHub, create a new app, choose `app.py` as the main file.

## Project structure

```
.
├── app.py                  # Streamlit web app
├── train.py                # model comparison, evaluation, README update
├── heart/
│   ├── config.py           # features, paths, label direction
│   ├── data.py             # loading, cleaning, label check
│   ├── model.py            # pipeline, candidates, cross-validation
│   └── predict.py          # loading the model, predicting
├── .github/workflows/      # runs the tests on every push
├── data/heart_disease_data.csv
├── models/                 # saved model (created by train.py)
├── results/                # metrics.json and plots
├── notebooks/original_training.ipynb   # the original notebook, kept for reference
└── tests/
```

## Authors

Built as a team project by:

- **YOUR NAME** - [@YOUR-USERNAME](https://github.com/YOUR-USERNAME) - (your role, e.g. model comparison, Streamlit app, testing)
- **TEAMMATE NAME** - [@TEAMMATE-USERNAME](https://github.com/TEAMMATE-USERNAME) - (their role)

The original version of this project lives at [TEAMMATE-USERNAME/REPO-NAME](https://github.com/TEAMMATE-USERNAME/REPO-NAME); this repository is my continued version of it.

## License

MIT - see [LICENSE](LICENSE).

## Credits

Dataset: UCI Machine Learning Repository, Heart Disease (Cleveland). The original notebook and a first version of the app are kept in `notebooks/` for reference.
