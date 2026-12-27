# E-commerce Profit Prediction Service

Predicts the profit of an order from its details (not including profit) and serves it with FastAPI.

## About the data
`data/ecommerce_sales_data.csv` has 3,500 rows and **appears to be synthetic**: the profit/sales
ratio lies between 5% and 30% and averages about the same for every product. Treat the results as a
demonstration of the engineering, not as business insight.

## Results
2,800 training rows (5-fold cross-validation) and 700 held-out test rows, seed 42.

| Model | CV RMSE (± std) | CV MAE | CV R² |
|---|---|---|---|
| **Linear, Sales only (selected)** | 274.99 ± 10.51 | 183.84 | 0.700 |
| Ridge, all features | 276.38 ± 11.02 | 186.02 | 0.697 |
| Hist gradient boosting | 283.35 ± 13.68 | 188.21 | 0.682 |
| Random forest | 291.12 ± 14.36 | 191.55 | 0.664 |

**Test set (selected model): RMSE 296.26, MAE 199.30, R² 0.654.**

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

## Limitations
The split is random, not time-based. There is no authentication, rate limiting or monitoring.
