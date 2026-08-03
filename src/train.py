#Train and validate the freight rate model on data/train_test.csv.

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from features import CATEGORICAL_COLS, NUMERIC_COLS, engineer_features, get_X

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLIT_DATE = "2025-09-01"


def load_train_test() -> pd.DataFrame:
    df = pd.read_csv(DATA / "train_test.csv")
    return engineer_features(df, dayfirst=False)  # train_test.csv is YYYY-MM-DD


def chronological_split(df: pd.DataFrame):
    train = df[df["date"] < SPLIT_DATE].copy()
    holdout = df[df["date"] >= SPLIT_DATE].copy()
    return train, holdout


def report_metrics(name: str, y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = mean_absolute_percentage_error(y_true, y_pred)
    print(f"{name:>22s} | MAE ${mae:,.2f} | RMSE ${rmse:,.2f} | MAPE {mape * 100:.2f}%")
    return {"mae": mae, "rmse": rmse, "mape": mape}


def build_hgb() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        max_depth=None,
        max_iter=400,
        learning_rate=0.06,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )


def build_ridge_baseline():
    # A simple linear baseline for comparison.
    from sklearn.impute import SimpleImputer

    numeric_pipe = make_pipeline(SimpleImputer(strategy="median"))
    pre = ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return make_pipeline(pre, Ridge(alpha=1.0))


def main():
    df = load_train_test()
    train, holdout = chronological_split(df)
    print(f"train rows: {len(train):,} (through {train.date.max().date()})")
    print(f"holdout rows: {len(holdout):,} ({holdout.date.min().date()} to {holdout.date.max().date()})")
    print()

    X_train, y_train = get_X(train), train["posted_rate"]
    X_holdout, y_holdout = get_X(holdout), holdout["posted_rate"]

    print("--- Holdout performance (Sep-Oct 2025, unseen during training) ---")
    metrics = {}

    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    metrics["mean_baseline"] = report_metrics("Mean baseline", y_holdout, dummy.predict(X_holdout))

    ridge = build_ridge_baseline().fit(X_train, y_train)
    metrics["ridge"] = report_metrics("Ridge (linear)", y_holdout, ridge.predict(X_holdout))

    hgb = build_hgb().fit(X_train, y_train)
    metrics["hist_gradient_boosting"] = report_metrics("HistGradientBoosting", y_holdout, hgb.predict(X_holdout))

    from sklearn.inspection import permutation_importance

    perm = permutation_importance(hgb, X_holdout, y_holdout, n_repeats=5, random_state=42, n_jobs=-1)
    importances = sorted(zip(X_holdout.columns, perm.importances_mean), key=lambda t: -t[1])
    print("\n--- Permutation importance (HGB, holdout set) ---")
    for name, imp in importances:
        print(f"{name:>20s}: {imp:.4f}")

    final_model = build_hgb().fit(get_X(df), df["posted_rate"])

    joblib.dump(final_model, ROOT / "model.joblib")

    metrics["chosen_model"] = "hist_gradient_boosting"
    metrics["split_date"] = SPLIT_DATE
    with open(ROOT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(f"\nSaved final model -> {ROOT / 'model.joblib'}")
    print(f"Saved metrics -> {ROOT / 'metrics.json'}")


if __name__ == "__main__":
    main()
