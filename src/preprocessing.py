from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
TARGET = "posted_rate"
CATEGORICAL = ["pickup", "delivery", "equipment"]
NUMERIC = ["distance", "weight", "weekday_sin", "weekday_cos", "year_sin", "year_cos"]

def input_path(name):
    for directory in (ROOT / "data", ROOT):
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)

def engineer(frame):
    result = frame[CATEGORICAL + ["distance", "weight"]].copy()
    result["weight"] = result["weight"].where(result["weight"] > 0)
    date = pd.to_datetime(frame["date"], errors="coerce")
    for label, values, period in (
        ("weekday", date.dt.dayofweek, 7),
        ("year", date.dt.dayofyear - 1, 365.25),
    ):
        result[label + "_sin"] = np.sin(2 * np.pi * values / period)
        result[label + "_cos"] = np.cos(2 * np.pi * values / period)
    return result

def make_pipeline(model):
    numeric = SimpleImputer(strategy="median", add_indicator=True)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    transform = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineer)),
        ("preprocess", transform),
        ("model", model),
    ])
