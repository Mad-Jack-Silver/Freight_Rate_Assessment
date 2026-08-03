#Load the trained model and produce the two required prediction outputs:

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from features import engineer_features, get_X

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def predict_validation(model) -> None:
    val = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")

    feat = engineer_features(val, dayfirst=True)
    preds = model.predict(get_X(feat))

    out = template.copy()
    out = out.drop(columns=["predicted_rate"]).merge(
        pd.DataFrame({"load_id": val["load_id"], "predicted_rate": preds}),
        on="load_id",
        how="left",
    )
    out = template[["load_id"]].merge(out, on="load_id", how="left")

    save_path = ROOT / "validation_predictions.csv"
    out.to_csv(save_path, index=False)
    print(f"Wrote {len(out):,} predictions -> {save_path}")
    print(out["predicted_rate"].describe())


def predict_december(model) -> None:
    path = DATA / "december_chart_inputs.csv"
    dec = pd.read_csv(path)

    feat = engineer_features(dec, dayfirst=False)
    preds = model.predict(get_X(feat))

    dec["predicted_rate"] = preds
    dec.to_csv(path, index=False)
    print(f"\nFilled predicted_rate for {len(dec)} December rows -> {path}")
    print(dec[["date", "predicted_rate"]])


def main():
    model = joblib.load(ROOT / "model.joblib")
    predict_validation(model)
    predict_december(model)


if __name__ == "__main__":
    main()
