# E-commerce Profit Prediction Service

Predicts the profit of an order from its details (not including profit) and serves it with FastAPI.

## About the data
`data/ecommerce_sales_data.csv` has 3,500 rows and **appears to be synthetic**: the profit/sales
ratio lies between 5% and 30% and averages about the same for every product. Treat the results as a
demonstration of the engineering, not as business insight.

## Results
Split by date: 2,799 training orders (up to 2024-05-30) and 701 later test orders (from 2024-05-31).
Models were compared with 5-fold time-series cross-validation on the training period.

| Model | CV RMSE (± std) | CV MAE | CV R² |
|---|---|---|---|
| **Linear, Sales only (selected)** | 282.21 ± 12.07 | 188.28 | 0.696 |
| Ridge, all features | 284.88 ± 12.60 | 193.56 | 0.691 |
| Hist gradient boosting | 296.47 ± 14.64 | 196.29 | 0.665 |
| Random forest | 299.40 ± 15.11 | 196.83 | 0.659 |

**Later-period test set (selected model): RMSE 279.40, MAE 189.50, R² 0.667.**

Rule: pick the simplest model within 1% of the best CV RMSE. Models used fixed hyperparameters
(no tuning search). The extra features did not improve on Sales alone, so the served model uses
only `sales`. The API still validates the other order fields, but they do not change the prediction.

Earlier versions reported much higher scores. Those features were computed from Profit (target
leakage), so they are not comparable.

## Run
Python 3.12.

    pip install -r requirements-dev.txt
    python -m pytest
    ./run.sh                      # trains, then serves on http://127.0.0.1:8000 (docs at /docs)

    docker build -t profit-api .
    docker run -p 8000:8000 profit-api

## Predict
Open http://127.0.0.1:8000 for the web form, or call the API:

    curl -X POST localhost:8000/predict -H 'content-type: application/json' \
      -d '{"order_date":"2024-05-01","product_name":"Mouse","category":"Accessories","region":"North","quantity":2,"sales":800}'

Response: `{"predicted_profit":137.03,"warnings":[]}`. Inputs outside the training range get a warning.

## Drift check
After training, compare a CSV of new orders (same columns) with the training data:

    python -m src.drift new_orders.csv

It reports the population stability index for Sales, Quantity, Product Name and Region, and flags values
above 0.2. The later-period test orders showed no drift (all below 0.02).

## Limitations
The drift check is run by hand and looks only at inputs, not accuracy. There is no authentication, rate
limiting or automatic monitoring.
