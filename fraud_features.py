"""Shared helpers for the credit-card project (used by the training scripts AND by app.py).

WHY a separate file: the saved model.pkl contains our custom transformers (FraudFeatureEngineer, ColumnSelector).
Python can only load that pickle if these classes can be imported again, so app.py must `import fraud_features`
and this file must be deployed next to app.py.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))

V_COLS = [f"v{i}" for i in range(1, 29)]                      # anonymised PCA features
RAW_FEATURES = ["time"] + V_COLS + ["amount_log"]             # model INPUT columns (Sprint 1 output)
TARGET = "class"

# The 10 features chosen by feature selection in Sprint 3
SELECTED_FEATURES = ["v3", "v4", "v10", "v12", "v14",
                     "v_abs_sum", "v_l2_norm", "neg_group_mean", "pos_group_mean", "pos_minus_neg"]

# Optuna can only choose between simple values (strings/numbers), so class weights are chosen by NAME and mapped here.
CLASS_WEIGHTS = {"none": None, "balanced": "balanced", "w10": {0: 1, 1: 10}, "w50": {0: 1, 1: 50}}

RANDOM_STATE = 42


# ------------------------------------------------------------------ data loading ------------------------------
def load_data(path=None):
    """Load creditcard_cleaned.csv (Sprint 1 output). The original Kaggle creditcard.csv also works (it is cleaned here)."""
    if path is None:
        for folder in (HERE, os.getcwd()):
            for pattern in ("creditcard_cleaned*.csv", "creditcard.csv"):
                hits = sorted(glob.glob(os.path.join(folder, pattern)))
                if hits:
                    path = hits[0]
                    break
            if path:
                break
    if path is None:
        raise FileNotFoundError("Put creditcard_cleaned.csv (Sprint 1 output) in the same folder as this script.")
    print("Loading data from:", path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    if "amount_log" not in df.columns:                         # raw Kaggle file -> repeat the Sprint 1 cleaning
        df = df.drop_duplicates().reset_index(drop=True)
        df["amount_log"] = np.log1p(df["amount"])
        df = df.drop(columns="amount")
    df[TARGET] = df[TARGET].astype("int8")
    return df


def split_data(df):
    """Same stratified 80/20 split as Sprints 1-3 (stratify keeps the 0.17% fraud share in both parts)."""
    X, y = df[RAW_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def tuning_sample(X_train, y_train, fraction):
    """A stratified part of the TRAINING data used only for hyper-parameter search (keeps tuning fast)."""
    if fraction >= 1.0:
        return X_train, y_train
    X_s, _, y_s, _ = train_test_split(X_train, y_train, train_size=fraction, stratify=y_train, random_state=RANDOM_STATE)
    return X_s, y_s


def prepare_input(df):
    """Validate NEW data (from the app): accepts `amount` or `amount_log`, any column-name case."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    if "amount_log" not in df.columns and "amount" in df.columns:
        df["amount_log"] = np.log1p(pd.to_numeric(df["amount"], errors="coerce").clip(lower=0))
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Expected: time, v1..v28 and amount (or amount_log).")
    out = df[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    if out.isnull().any().any():
        raise ValueError(f"Non-numeric or empty values in: {out.columns[out.isnull().any()].tolist()}")
    return out


# ------------------------------------------------------------------ pipeline steps ----------------------------
class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sprint 3 feature engineering as a pipeline step.

    fit()      learns the most fraud-related V columns from TRAINING data only (no leakage, also inside cross-validation)
    transform() adds the 12 engineered columns to any data
    """

    def __init__(self, n_neg=4, n_pos=3):
        self.n_neg = n_neg
        self.n_pos = n_pos

    def fit(self, X, y):
        corr = X[V_COLS].corrwith(pd.Series(np.asarray(y), index=X.index))
        self.neg_group_ = corr.nsmallest(self.n_neg).index.tolist()
        self.pos_group_ = corr.nlargest(self.n_pos).index.tolist()
        return self

    def transform(self, X):
        out = X.copy()
        v = out[V_COLS]
        out["hour"] = ((out["time"] // 3600) % 24).astype(int)
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
        out["is_night"] = (out["hour"] <= 6).astype(int)
        out["amount_raw"] = np.expm1(out["amount_log"])
        out["is_zero_amount"] = (out["amount_raw"] < 0.005).astype(int)
        out["is_round_amount"] = ((out["amount_raw"] - out["amount_raw"].round()).abs() < 0.005).astype(int)
        out["v_abs_sum"] = v.abs().sum(axis=1)
        out["v_l2_norm"] = np.sqrt((v ** 2).sum(axis=1))
        out["neg_group_mean"] = out[self.neg_group_].mean(axis=1)
        out["pos_group_mean"] = out[self.pos_group_].mean(axis=1)
        out["pos_minus_neg"] = out["pos_group_mean"] - out["neg_group_mean"]
        out["amount_to_norm_ratio"] = out["amount_log"] / (out["v_l2_norm"] + 1)
        return out


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keeps only the columns selected in Sprint 3."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)]


# ------------------------------------------------------------------ evaluation --------------------------------
def fraud_scores(model, X):
    """Continuous fraud score: probability if available, otherwise the SVM decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
