"""Compare models by CV on the training set, then score the chosen one on the test set."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from src.data_ingestion import DataIngestion
from src.pipeline import INPUTS, TARGET, all_features, sales_only
from src.utils import load_config

TOLERANCE = 0.01  # a simpler model wins if within 1% of the best CV RMSE


def candidates():
    """Ordered simplest first."""
    return {
        "sales_only_linear": sales_only(LinearRegression()),
        "ridge": all_features(Ridge()),
        "random_forest": all_features(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=42)),
        "hist_gradient_boosting": all_features(HistGradientBoostingRegressor(
            learning_rate=0.05, max_depth=3, random_state=42)),
    }


def split():
    ingestion = DataIngestion(load_config("config/config.yaml"))
    df = ingestion.load_data()
    if not ingestion.validate_data(df):
        raise ValueError("Data validation failed")
    return date_split(df)


def date_split(df, test_share=0.2):
    """Train on earlier orders, test on later ones. A date is never in both."""
    df = df.assign(**{"Order Date": pd.to_datetime(df["Order Date"])})
    df = df.sort_values("Order Date", kind="stable")
    cutoff = df["Order Date"].iloc[int(len(df) * (1 - test_share))]
    return df[df["Order Date"] < cutoff], df[df["Order Date"] >= cutoff]


def scores(y, pred):
    return {"rmse": round(float(root_mean_squared_error(y, pred)), 2),
            "mae": round(float(mean_absolute_error(y, pred)), 2),
            "r2": round(float(r2_score(y, pred)), 4)}


def main(out="models"):
    train, test = split()
    X, y = train[INPUTS], train[TARGET]
    cv = TimeSeriesSplit(5)  # each fold validates on later rows than it trains on
    metrics = {"n_train": len(train), "n_test": len(test), "cv": {},
               "train_end": str(train["Order Date"].max().date()),
               "test_start": str(test["Order Date"].min().date())}
    for name, model in candidates().items():
        r = cross_validate(model, X, y, cv=cv, scoring=(
            "neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"))
        rmse = -r["test_neg_root_mean_squared_error"]
        metrics["cv"][name] = {
            "rmse": round(float(rmse.mean()), 2), "rmse_std": round(float(rmse.std()), 2),
            "mae": round(float(-r["test_neg_mean_absolute_error"].mean()), 2),
            "r2": round(float(r["test_r2"].mean()), 4)}
    best = min(m["rmse"] for m in metrics["cv"].values())
    chosen = next(n for n, m in metrics["cv"].items() if m["rmse"] <= best * (1 + TOLERANCE))
    model = candidates()[chosen].fit(X, y)
    metrics["selected"] = chosen
    metrics["test"] = scores(test[TARGET], model.predict(test[INPUTS]))
    ranges = {c: [float(train[c].min()), float(train[c].max())] for c in ("Sales", "Quantity")}
    products = dict(zip(train["Product Name"], train["Category"]))
    Path(out).mkdir(exist_ok=True)
    joblib.dump({"model": model, "ranges": ranges, "products": products,
                 "regions": sorted(train["Region"].unique()),
                 "reference": train[INPUTS]}, Path(out) / "model.joblib")
    (Path(out) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
