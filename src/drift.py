"""Check whether new orders still resemble the training data.

Usage: python -m src.drift new_orders.csv
"""
import sys

import joblib
import numpy as np
import pandas as pd

NUMERIC = ["Sales", "Quantity"]
CATEGORICAL = ["Product Name", "Region"]
THRESHOLD = 0.2  # common rule of thumb for the population stability index


def psi(expected, actual):
    """Population stability index between two arrays of bin shares."""
    e, a = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference, new):
    if new.empty:
        raise ValueError("No rows to check")
    report = {}
    for col in NUMERIC:
        edges = np.unique(np.quantile(reference[col], np.linspace(0, 1, 11)))[1:-1]
        shares = [np.bincount(np.searchsorted(edges, d[col]), minlength=len(edges) + 1) / len(d)
                  for d in (reference, new)]
        report[col] = psi(*shares)
    for col in CATEGORICAL:
        ref, cur = (d[col].value_counts(normalize=True) for d in (reference, new))
        keys = ref.index.union(cur.index)
        report[col] = psi(ref.reindex(keys, fill_value=0), cur.reindex(keys, fill_value=0))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    report = drift_report(joblib.load("models/model.joblib")["reference"], pd.read_csv(sys.argv[1]))
    for col, value in report.items():
        print(f"{col:14} PSI={value:.3f} {'DRIFT' if value > THRESHOLD else 'ok'}")
