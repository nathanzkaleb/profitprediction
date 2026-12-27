import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from src import train as T
from src.drift import drift_report
from src.pipeline import INPUTS, NUMERIC, add_features, all_features


@pytest.fixture(scope="module")
def data():
    return T.split()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    T.main(out)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_PATH", str(out / "model.joblib"))
        from src.api import app
        with TestClient(app) as c:
            yield c


ORDER = {"order_date": "2024-05-01", "product_name": "Mouse", "category": "Accessories",
         "region": "North", "quantity": 2, "sales": 800}


def test_features_ignore_profit(data):
    train, _ = data
    changed = train.assign(Profit=-1.0)
    assert add_features(train).equals(add_features(changed))
    assert not [c for c in add_features(train) if "profit" in c.lower()]


def test_preprocessing_is_fit_on_train_only(data):
    train, test = data
    model = all_features(Ridge()).fit(train[INPUTS], train["Profit"])
    scaler = model["prep"].named_transformers_["num"][-1]
    expected = add_features(train)[NUMERIC].mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, expected)
    model.predict(test[INPUTS])
    np.testing.assert_allclose(scaler.mean_, expected)


def test_single_row_matches_batch_and_unknown_category_works(data):
    train, test = data
    model = all_features(Ridge()).fit(train[INPUTS], train["Profit"])
    batch = model.predict(test[INPUTS])
    assert model.predict(test[INPUTS].iloc[[3]])[0] == pytest.approx(batch[3])
    new = test[INPUTS].iloc[[0]].assign(Region="Unseen")
    assert np.isfinite(model.predict(new)).all()


def test_predict(client):
    r = client.post("/predict", json=ORDER)
    assert r.status_code == 200
    assert np.isfinite(r.json()["predicted_profit"])
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("change", [
    {"quantity": 0}, {"sales": -5}, {"region": "Mars"}, {"product_name": "Car"},
    {"category": "Office"}, {"order_date": "nope"}, {"Profit": 10}])
def test_rejects_bad_input(client, change):
    assert client.post("/predict", json={**ORDER, **change}).status_code == 422


def test_web_page_and_options(client):
    assert "Order profit estimator" in client.get("/").text
    options = client.get("/options").json()
    assert options["products"]["Mouse"] == "Accessories"
    assert "North" in options["regions"]


def test_date_split_has_no_overlap(data):
    train, test = data
    assert train["Order Date"].max() < test["Order Date"].min()


def test_drift_check(data):
    train, _ = data
    assert max(drift_report(train, train).values()) == pytest.approx(0)
    shifted = train.assign(Sales=train["Sales"] * 2)
    assert drift_report(train, shifted)["Sales"] > 0.2
