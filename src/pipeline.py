"""Features and sklearn pipeline shared by training, tests and the API."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Profit"
INPUTS = ["Order Date", "Product Name", "Category", "Region", "Quantity", "Sales"]
CATEGORICAL = ["Product Name", "Category", "Region"]
NUMERIC = ["Sales", "Quantity", "price_per_unit", "month", "day_of_week", "year"]


def add_features(df):
    """Row-wise features from inputs only: never reads Profit."""
    out = df[INPUTS].copy()
    date = pd.to_datetime(out.pop("Order Date"))
    out["price_per_unit"] = out["Sales"] / out["Quantity"]
    out["month"], out["day_of_week"], out["year"] = date.dt.month, date.dt.dayofweek, date.dt.year
    return out


def sales_only(model):
    select = ColumnTransformer([("sales", "passthrough", ["Sales"])])
    return Pipeline([("select", select), ("model", model)])


def all_features(model):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])
