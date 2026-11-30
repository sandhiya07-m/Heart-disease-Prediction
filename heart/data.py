"""Loading, cleaning and sanity-checking the heart disease CSV."""
import pandas as pd

from . import config


def load_raw(path=config.DATA_CSV):
    return pd.read_csv(path, encoding="utf-8-sig")        # the file starts with a BOM


def clean(df):
    """Remove exact duplicate rows and rows with invalid category codes.

    Returns (clean dataframe, report dict) so the README can state what was removed.
    """
    n_raw = len(df)
    df = df.drop_duplicates()
    n_dupes = n_raw - len(df)
    bad = pd.Series(False, index=df.index)
    for col, (lo, hi) in config.VALID_RANGES.items():
        bad |= ~df[col].between(lo, hi)
    n_invalid = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    return df, {"rows_raw": n_raw, "duplicates_removed": n_dupes,
                "invalid_codes_removed": n_invalid, "rows_clean": len(df)}


def make_xy(df):
    """X (13 features) and y where 1 = disease-like profile."""
    X = df[config.FEATURES].copy()
    y = (df[config.TARGET] == config.DISEASE_CLASS).astype(int)
    return X, y


def label_evidence(df):
    """Mean of clinically meaningful features per `target` value.

    Used to document (and test) which value of `target` marks disease.
    """
    cols = ["exang", "oldpeak", "ca", "thalach", "age"]
    means = df.groupby(config.TARGET)[cols].mean().round(2)
    return {int(t): means.loc[t].to_dict() for t in means.index}
