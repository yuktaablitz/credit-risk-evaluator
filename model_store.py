"""Loads the trained model, or builds it the first time the app starts.

On a fresh machine (for example Streamlit Community Cloud) there is no model/ folder, so the app downloads the UCI
"Default of Credit Card Clients" dataset, applies the same cleaning as prepare_data.py, and trains the same XGBoost
model as train_model.py. Training takes well under a minute and is cached for the life of the app.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

UCI_ZIP = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
LOCAL_XLS = "data/default of credit card clients.xls"
FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def load_dataset() -> pd.DataFrame:
    """The raw UCI table: from data/ if it's there, otherwise downloaded."""
    if os.path.exists(LOCAL_XLS):
        return pd.read_excel(LOCAL_XLS, header=1)
    with urllib.request.urlopen(UCI_ZIP, timeout=60) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in archive.namelist() if n.endswith(".xls"))
    return pd.read_excel(io.BytesIO(archive.read(name)), header=1)


def train(df: pd.DataFrame) -> dict:
    """Same cleaning and model as prepare_data.py + train_model.py. Returns model, scaler and test metrics."""
    df = df.rename(columns={"default payment next month": "default"}).drop(columns=["ID"], errors="ignore")
    X = df[FEATURES].copy()
    y = df["default"]
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_train.values)  # fitted on plain arrays, as the app passes them
    model = XGBClassifier(eval_metric="logloss", random_state=42)
    model.fit(scaler.transform(X_train.values), y_train)
    auc = roc_auc_score(y_test, model.predict_proba(scaler.transform(X_test.values))[:, 1])
    return {
        "model": model,
        "scaler": scaler,
        "roc_auc": float(auc),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "default_rate": float(y.mean()),
        # Background sample for SHAP, in scaled units.
        "background": scaler.transform(X_train.sample(200, random_state=0).values),
    }


def load_or_train() -> dict:
    """Use saved artifacts from train_model.py if present; otherwise download the data and train."""
    if os.path.exists("model/credit_risk_model.pkl") and os.path.exists("model/scaler.pkl"):
        df = load_dataset() if os.path.exists(LOCAL_XLS) else None
        bundle = {"model": joblib.load("model/credit_risk_model.pkl"), "scaler": joblib.load("model/scaler.pkl"),
                  "roc_auc": None, "n_train": None, "n_test": None, "default_rate": None, "background": None}
        if df is not None:  # metrics for the header, from the same split
            fresh = train(df)
            bundle.update({k: fresh[k] for k in ("roc_auc", "n_train", "n_test", "default_rate", "background")})
        return bundle
    return train(load_dataset())
