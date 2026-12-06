import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from modeldock import create_app, load, pack
from modeldock.examples import build


@pytest.fixture(scope="session")
def wine_path(tmp_path_factory):
    path, _ = build("wine", tmp_path_factory.mktemp("bundles") / "wine")
    return path


@pytest.fixture(scope="session")
def diabetes_path(tmp_path_factory):
    path, _ = build("diabetes", tmp_path_factory.mktemp("bundles") / "diabetes")
    return path


def invoice_frame(n: int = 200) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic invoices with every supported dtype, for schema edge cases."""
    rng = np.random.default_rng(0)
    amount = rng.uniform(50, 5000, n).round(2)
    days = rng.integers(0, 90, n)
    region = rng.choice(["west", "east", "central"], n)
    recurring = rng.random(n) > 0.5
    discount = np.where(rng.random(n) > 0.8, np.nan, rng.uniform(0, 0.2, n).round(3))
    late = ((days > 45) & (amount > 1000)).astype(int)
    frame = pd.DataFrame(
        {
            "amount": amount,
            "days_open": days.astype("int64"),
            "region": region.astype(object),
            "recurring": recurring,
            "discount rate": discount,
        }
    )
    return frame, pd.Series(late, name="late")


@pytest.fixture(scope="session")
def invoice_model():
    frame, target = invoice_frame()
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
            ("num", SimpleImputer(), ["amount", "days_open", "discount rate"]),
            ("flag", "passthrough", ["recurring"]),
        ]
    )
    model = make_pipeline(pre, LogisticRegression(max_iter=1000))
    model.fit(frame, target)
    return model, frame


@pytest.fixture(scope="session")
def invoice_path(tmp_path_factory, invoice_model):
    model, frame = invoice_model
    return pack(
        model,
        frame,
        name="invoice-late",
        version="0.1.0",
        out_dir=tmp_path_factory.mktemp("bundles") / "invoice",
    )


@pytest.fixture(scope="session")
def wine_client(wine_path):
    return TestClient(create_app(load(wine_path), max_batch=50))


@pytest.fixture(scope="session")
def invoice_client(invoice_path):
    return TestClient(create_app(load(invoice_path)))
