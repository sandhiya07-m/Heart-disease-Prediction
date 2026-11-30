"""Train, compare and evaluate the models; save the best one and update the README.

    python train.py              # full run (about 30-60 seconds)
    python train.py --no-readme  # do not touch README.md
"""
import argparse
import json
import re
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split

from heart import config, data
from heart import model as ml


def replace_block(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}:START -->)(.*?)(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"README.md is missing the <!-- {tag}:START/END --> markers.")
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def plot_comparison(cv, best, path):
    names = list(cv)
    means = [cv[n]["roc_auc"][0] for n in names]
    stds = [cv[n]["roc_auc"][1] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    colors = ["#2b6cb0" if n == best else "#a0aec0" for n in names]
    ax.barh(names, means, xerr=stds, color=colors, capsize=3)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC (5x5-fold cross-validation, mean ± std)")
    ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_holdout(yte, proba, pred, auc, path_cm, path_roc):
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["no disease", "disease-like"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Hold-out confusion matrix")
    plt.tight_layout(); plt.savefig(path_cm, dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(yte, proba)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Hold-out ROC curve"); ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path_roc, dpi=150); plt.close()


def main(update_readme=True):
    t0 = time.time()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    df, report = data.clean(data.load_raw())
    evidence = data.label_evidence(df)
    X, y = data.make_xy(df)
    majority = float(max(y.mean(), 1 - y.mean()))
    print(f"Rows: {report['rows_raw']} raw -> {report['rows_clean']} clean "
          f"({report['duplicates_removed']} duplicate, {report['invalid_codes_removed']} invalid codes)")
    print(f"Disease-like profile: {int(y.sum())} of {len(y)} patients "
          f"(always predicting the majority class gives {majority:.1%})\n")

    print("Cross-validating 4 models (5-fold x 5 repeats)...")
    cv = ml.cross_validate_all(X, y)
    best = max(cv, key=lambda n: cv[n]["roc_auc"][0])
    for n, m in cv.items():
        flag = "  <- best" if n == best else ""
        print(f"  {n:<20} acc {m['accuracy'][0]:.3f}  AUC {m['roc_auc'][0]:.3f}  "
              f"recall {m['recall'][0]:.3f}{flag}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                          random_state=config.SEED)
    pipe = ml.build_pipeline(ml.candidates()[best]).fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    n_te, correct = len(yte), int(tn + tp)
    auc = float(roc_auc_score(yte, proba))
    lo, hi = ml.wilson_interval(correct, n_te)
    hold = {"n_test": n_te, "accuracy": correct / n_te, "accuracy_ci95": [lo, hi],
            "roc_auc": auc, "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
    print(f"\nHold-out ({n_te} patients, best model = {best}): accuracy {hold['accuracy']:.1%} "
          f"(95% CI {lo:.0%}-{hi:.0%}), AUC {auc:.3f}, sensitivity {hold['sensitivity']:.1%}, "
          f"specificity {hold['specificity']:.1%}")

    plot_comparison(cv, best, config.RESULTS_DIR / "model_comparison.png")
    plot_holdout(yte, proba, pred, auc, config.RESULTS_DIR / "confusion_matrix.png",
                 config.RESULTS_DIR / "roc_curve.png")

    final = ml.build_pipeline(ml.candidates()[best]).fit(X, y)     # deployed model: all data
    joblib.dump(final, config.MODEL_PATH)

    metrics = {"cleaning": report, "label_evidence": evidence, "majority_baseline": majority,
               "cv": {n: {k: list(v) for k, v in m.items()} for n, m in cv.items()},
               "best_model": best, "holdout": hold,
               "sklearn_version": sklearn.__version__, "train_seconds": round(time.time() - t0, 1)}
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved models/heart_model.joblib and results/ ({time.time() - t0:.0f} s)")

    if update_readme and config.README.exists():
        update_readme_file(metrics)
        print("README.md updated with your results.")


def update_readme_file(m):
    c, ev = m["cleaning"], m["label_evidence"]
    data_md = (f"- **Rows:** {c['rows_raw']} in the CSV, {c['duplicates_removed']} exact duplicate "
               f"and {c['invalid_codes_removed']} rows with invalid category codes "
               f"(`ca` outside 0-3 or `thal` outside 1-3) removed -> **{c['rows_clean']}** patients.\n"
               f"- **Class balance:** about {m['majority_baseline']:.0%} of patients are in the larger "
               f"class, so a model that always guesses it would already score {m['majority_baseline']:.1%}.")
    rows = []
    for n, s in m["cv"].items():
        cell = lambda k: f"{s[k][0]:.3f} ± {s[k][1]:.3f}"
        name = f"**{n}**" if n == m["best_model"] else n
        rows.append(f"| {name} | {cell('accuracy')} | {cell('roc_auc')} | {cell('recall')} | "
                    f"{cell('precision')} | {cell('f1')} |")
    h = m["holdout"]
    evid = "\n".join(f"| `target = {t}` | {v['exang']:.2f} | {v['oldpeak']:.2f} | {v['ca']:.2f} | "
                     f"{v['thalach']:.0f} |" for t, v in ev.items())
    results_md = (
        "**Model comparison** - repeated stratified 5-fold cross-validation (5 repeats) on all "
        f"{c['rows_clean']} patients; the positive class is the *disease-like profile*. "
        "Mean ± standard deviation over the 25 folds:\n\n"
        "| Model | Accuracy | ROC-AUC | Recall | Precision | F1 |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) +
        f"\n\nThe best model by ROC-AUC (**{m['best_model']}**) was then evaluated once on a "
        f"held-out 20 % test set of **{h['n_test']} patients** it had not seen:\n\n"
        "| Metric | Value |\n|---|---|\n"
        f"| Accuracy | {h['accuracy']:.1%} (95 % CI {h['accuracy_ci95'][0]:.0%}-{h['accuracy_ci95'][1]:.0%}) |\n"
        f"| ROC-AUC | {h['roc_auc']:.3f} |\n"
        f"| Sensitivity (disease-like found) | {h['sensitivity']:.1%} |\n"
        f"| Specificity | {h['specificity']:.1%} |\n"
        f"| Precision | {h['precision']:.1%} |\n\n"
        "With so few test patients the confidence interval is wide: treat the hold-out figure as "
        "approximate and prefer the cross-validated numbers above.\n\n"
        "| Confusion matrix | ROC curve | Model comparison |\n|---|---|---|\n"
        "| ![cm](results/confusion_matrix.png) | ![roc](results/roc_curve.png) | "
        "![cmp](results/model_comparison.png) |\n\n"
        "**Label check** - mean value of four clinical indicators per `target` value in the cleaned data:\n\n"
        "| Group | Exercise angina | ST depression | Blocked vessels | Max heart rate |\n"
        "|---|---|---|---|---|\n" + evid)
    text = config.README.read_text(encoding="utf-8")
    text = replace_block(text, "DATA", data_md)
    text = replace_block(text, "RESULTS", results_md)
    config.README.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-readme", action="store_true")
    main(update_readme=not ap.parse_args().no_readme)
