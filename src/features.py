#Feature engineering for the freight rate model.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CATEGORICAL_COLS = ["equipment"]

NUMERIC_COLS = [
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine_distance",
    "route_circuity",
    "day_of_week",
    "doy_sin",
    "doy_cos",
]

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def parse_dates(date_series: pd.Series, dayfirst: bool) -> pd.Series:
    #Parse a date column with an explicit, source-specific format.

    return pd.to_datetime(date_series, dayfirst=dayfirst)


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def attach_coords_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    if "pickup_lat" in df.columns and "delivery_lat" in df.columns:
        return df

    coords = pd.read_csv(DATA_DIR / "city_coords.csv").set_index("city")
    out = df.copy()
    missing_pickup = set(out["pickup"]) - set(coords.index)
    missing_delivery = set(out["delivery"]) - set(coords.index)
    if missing_pickup or missing_delivery:
        raise ValueError(
            f"No coordinates on file for: {missing_pickup | missing_delivery}. "
            "Update data/city_coords.csv."
        )
    out["pickup_lat"] = out["pickup"].map(coords["lat"])
    out["pickup_lon"] = out["pickup"].map(coords["lon"])
    out["delivery_lat"] = out["delivery"].map(coords["lat"])
    out["delivery_lon"] = out["delivery"].map(coords["lon"])
    return out


def engineer_features(df: pd.DataFrame, dayfirst: bool) -> pd.DataFrame:
    #Clean raw columns and add engineered features. Returns a new DataFrame.
    out = attach_coords_if_missing(df)

    for col in ("market_index", "quote_signal"):
        if col not in out.columns:
            out[col] = np.nan

    out["weight"] = out["weight"].abs()

    out["date"] = parse_dates(out["date"], dayfirst=dayfirst)
    out["day_of_week"] = out["date"].dt.dayofweek
    doy = out["date"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    out["haversine_distance"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["route_circuity"] = out["distance"] / out["haversine_distance"].clip(lower=1)

    out["equipment"] = out["equipment"].astype("category")

    return out


def get_X(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLS]
