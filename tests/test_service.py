import logging

import pytest
from fastapi.testclient import TestClient

from modeldock import create_app, load
from modeldock.service import app_from_env, configure_logging


def example(client):
    return client.get("/v1/model").json()["example"]


def test_health_and_ready(wine_client):
    assert wine_client.get("/healthz").json() == {"status": "ok"}
    ready = wine_client.get("/readyz").json()
    assert ready == {"status": "ready", "model": "wine", "version": "1.0.0"}


def test_model_metadata(wine_client):
    info = wine_client.get("/v1/model").json()
    assert info["task"] == "classification"
    assert info["classes"] == [0, 1, 2]
    assert info["max_batch"] == 50
    assert len(info["sha256"]) == 64
    names = [f["name"] for f in info["features"]]
    assert "od280/od315_of_diluted_wines" in names
    assert set(info["example"]) == set(names)


def test_predict_single_and_batch(wine_client):
    row = example(wine_client)
    one = wine_client.post("/v1/predict", json={"instances": [row]})
    assert one.status_code == 200
    body = one.json()
    assert body["model"] == "wine"
    assert len(body["predictions"]) == 1
    assert body["probabilities"] is None
    assert body["warnings"] == []

    with_probs = wine_client.post("/v1/predict", json={"instances": [row], "probabilities": True})
    assert sum(with_probs.json()["probabilities"][0].values()) == pytest.approx(1.0)

    many = wine_client.post("/v1/predict", json={"instances": [row] * 50})
    assert many.status_code == 200
    assert many.json()["predictions"] == body["predictions"] * 50


def test_out_of_range_input_is_served_with_a_warning(wine_client):
    row = {**example(wine_client), "alcohol": 30.0}
    body = wine_client.post("/v1/predict", json={"instances": [row]}).json()
    assert body["warnings"] == [
        {"index": 0, "feature": "alcohol", "value": 30.0, "min": 11.03, "max": 14.75}
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"instances": []},
        {"instances": "x"},
        {},
        {"instances": [{}]},
        {"rows": []},
    ],
)
def test_rejects_malformed_bodies(wine_client, payload):
    response = wine_client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert "request_id" in response.json()


def test_rejects_batches_over_the_limit(wine_client):
    row = example(wine_client)
    response = wine_client.post("/v1/predict", json={"instances": [row] * 51})
    assert response.status_code == 422


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_get_a_422_not_a_500(wine_client, literal):
    row = example(wine_client)
    raw = (
        '{"instances": ['
        + str(row)
        .replace("'", '"')
        .replace(f'"alcohol": {row["alcohol"]}', f'"alcohol": {literal}')
        + "]}"
    )
    response = wine_client.post(
        "/v1/predict", content=raw, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["loc"] == ["body", "instances", 0, "alcohol"]
    assert "input" not in detail[0]


def test_wrong_types_are_named_in_errors(wine_client):
    row = {**example(wine_client), "proline": "845"}
    detail = wine_client.post("/v1/predict", json={"instances": [row]}).json()["detail"]
    assert detail[0]["loc"][-1] == "proline"
    assert "expected a number" in detail[0]["msg"]


def test_categorical_bundle(invoice_client):
    row = {
        "amount": 4000.0,
        "days_open": 80,
        "region": "east",
        "recurring": False,
        "discount rate": None,
    }
    ok = invoice_client.post("/v1/predict", json={"instances": [row]})
    assert ok.status_code == 200
    assert ok.json()["predictions"] == [1]
    bad = invoice_client.post("/v1/predict", json={"instances": [{**row, "region": "mars"}]})
    assert bad.status_code == 422


def test_request_id_is_echoed_or_generated(wine_client):
    given = wine_client.get("/healthz", headers={"X-Request-ID": "abc-123"})
    assert given.headers["x-request-id"] == "abc-123"
    generated = wine_client.get("/healthz", headers={"X-Request-ID": "bad id\n"})
    assert generated.headers["x-request-id"] != "bad id\n"
    assert len(generated.headers["x-request-id"]) == 32


def test_metrics(wine_path):
    client = TestClient(create_app(load(wine_path)))
    row = {**example(client), "alcohol": 30.0}
    client.post("/v1/predict", json={"instances": [row, row]})
    client.post("/v1/predict", json={"instances": []})
    text = client.get("/metrics").text
    assert 'modeldock_requests_total{path="/v1/predict",status="200"} 1' in text
    assert 'modeldock_requests_total{path="/v1/predict",status="422"} 1' in text
    assert "modeldock_predictions_total 2" in text
    assert "modeldock_range_warnings_total 2" in text


def test_model_errors_return_500_with_request_id(wine_path, caplog):
    bundle = load(wine_path)

    class Broken:
        classes_ = bundle.model.classes_

        def predict(self, frame):
            raise RuntimeError("boom")

    bundle.model = Broken()
    client = TestClient(create_app(bundle))
    with caplog.at_level(logging.ERROR, logger="modeldock"):
        response = client.post("/v1/predict", json={"instances": [bundle.samples[0]]})
    assert response.status_code == 500
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert "boom" not in response.text


def test_rejects_bad_limits(wine_path):
    with pytest.raises(ValueError, match="max_batch"):
        create_app(load(wine_path), max_batch=0)
    with pytest.raises(ValueError, match="inference_threads"):
        create_app(load(wine_path), inference_threads=0)


def test_inference_lane_caps_concurrent_predictions(wine_path):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    bundle = load(wine_path)
    real = bundle.model
    state = {"now": 0, "peak": 0}
    guard = threading.Lock()

    class Slow:
        classes_ = real.classes_

        def predict(self, frame):
            with guard:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.02)
            with guard:
                state["now"] -= 1
            return real.predict(frame)

    bundle.model = Slow()
    client = TestClient(create_app(bundle, inference_threads=2))
    body = {"instances": [bundle.samples[0]]}
    with ThreadPoolExecutor(8) as pool:
        codes = list(
            pool.map(lambda _: client.post("/v1/predict", json=body).status_code, range(16))
        )
    assert codes == [200] * 16
    assert state["peak"] == 2


def test_app_from_env(monkeypatch, wine_path):
    monkeypatch.delenv("MODELDOCK_BUNDLE", raising=False)
    with pytest.raises(RuntimeError, match="MODELDOCK_BUNDLE"):
        app_from_env()
    monkeypatch.setenv("MODELDOCK_BUNDLE", str(wine_path))
    monkeypatch.setenv("MODELDOCK_MAX_BATCH", "7")
    monkeypatch.setenv("MODELDOCK_INFERENCE_THREADS", "3")
    info = TestClient(app_from_env()).get("/v1/model").json()
    assert info["max_batch"] == 7
    assert info["inference_threads"] == 3


def test_json_logs(capsys):
    configure_logging("info")
    logging.getLogger("modeldock").info("hello", extra={"fields": {"request_id": "r1"}})
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert '"msg": "hello"' in line
    assert '"request_id": "r1"' in line
