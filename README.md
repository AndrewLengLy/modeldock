# modeldock

modeldock takes a trained scikit-learn model from a notebook to a running REST API. You pack the model once. The bundle records the input schema, a checksum and a few reference predictions. The `modeldock serve` command validates every request against that schema before the model sees it.

It came out of a common handoff problem. A data scientist has a model that works in a notebook, and an engineer has to answer the same questions every time: what inputs does it take, what happens with bad input, how do we know the file in production is the one that was tested, and how fast is it under load. modeldock answers those once, in a library.

- Python 3.11+, FastAPI, pydantic v2, scikit-learn, pandas
- 87 pytest tests, 99% line coverage
- Docker image runs as a non-root user with a read-only root filesystem
- GitHub Actions: lint, tests on Python 3.11 to 3.13, image build, smoke test, and a load test that fails the build on slow p95

## Quickstart

```bash
uv venv && uv pip install -e ".[dev]"

# Train and pack a demo model (UCI wine data ships with scikit-learn)
modeldock example wine bundles/wine
modeldock inspect bundles/wine
modeldock verify bundles/wine
modeldock serve bundles/wine --port 8080
```

```bash
curl -s localhost:8080/v1/model | jq .example     # one valid instance
curl -s localhost:8080/v1/predict \
  -H 'content-type: application/json' \
  -d '{"instances": [{"alcohol": 13.6, "malic_acid": 3.1, ...}], "probabilities": true}'
```

### Pack your own model

```python
from modeldock import pack

model.fit(X_train, y_train)            # X_train must be a pandas DataFrame
pack(model, X_train, name="invoice-late", version="1.0.0", out_dir="bundles/invoice-late")
```

Pipelines work as long as they take a DataFrame, including `ColumnTransformer` with one-hot encoding and imputation. The test suite packs one with float, int, bool, categorical and nullable columns.

### Docker

```bash
docker compose up --build             # serves the baked-in wine demo on :8080
```

To serve your own bundle, mount it and point `MODELDOCK_BUNDLE` at it (see `docker-compose.yml`).

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/healthz` | Liveness. The process is up. |
| GET | `/readyz` | Readiness. The bundle loaded and passed its checks. |
| GET | `/v1/model` | Name, version, SHA-256, feature schema, and one example instance |
| POST | `/v1/predict` | `{"instances": [...], "probabilities": false}` returns predictions and range warnings |
| GET | `/metrics` | Prometheus counters: requests by route and status, latency, predictions, range warnings |

Every response carries an `X-Request-ID` header. A valid incoming ID is echoed back. Otherwise one is generated. Logs are JSON lines with the same ID.

## What gets rejected

Requests fail with a 422 that names the field and the reason:

- missing features, or features the model was not trained on
- `true` or `"13.6"` where a number is expected (no silent coercion)
- `NaN` and `Infinity` (Python's JSON parser accepts these literals; the model should not see them)
- a decimal where the training column was an integer
- a category value the model never saw
- `null` for a feature that had no nulls in training
- an empty batch, or more than `MODELDOCK_MAX_BATCH` instances

Values outside the training range are served. The response includes a warning for each one with the training min and max, and the `/metrics` counter tracks them, so drifting inputs show up on a dashboard before they show up as bad predictions.

The 422 body lists the location and message of each error. It does not echo the input back. FastAPI's default handler does echo it, and a `NaN` input made that handler crash with a 500. A test covers the case.

## Bundles

```
bundles/wine/
  model.joblib      fitted estimator
  manifest.json     name, version, task, schema, runtime versions, SHA-256, sample predictions
  samples.json      five training rows
```

`pack` writes into a temporary sibling directory and renames it into place, so a crash cannot leave a half-written bundle where a service might load it.

`load` runs three checks before the service accepts traffic:

1. The artifact's SHA-256 matches the manifest.
2. The scikit-learn major.minor version matches the one used to pack. A mismatch warns by default and fails with `--strict`.
3. The model reproduces its stored predictions on `samples.json`. A library upgrade that quietly changes outputs fails at startup.

Only load bundles you trust. joblib files can run code when loaded. The checksum proves the file has not changed since it was packed. It says nothing about who packed it.

## Performance

Measured with [loadline](https://github.com/AndrewLengLy/loadline), 16 concurrent clients, 15 to 20 second runs, wine demo (random forest, 200 trees), on a 2 vCPU Linux machine:

| | Throughput | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| First version | 28.6 req/s | 549 ms | 662 ms | 725 ms |
| After fixes | 198.9 req/s | 76 ms | 117 ms | 174 ms |

What the load test found:

- **Concurrency made it slower.** One client got 60 req/s. Four clients got 29 req/s. scikit-learn holds the GIL for most of a predict, so FastAPI's thread pool ran many predictions at once and spent the time switching between them. Each process now runs one prediction at a time (`MODELDOCK_INFERENCE_THREADS`). More throughput comes from more processes (`MODELDOCK_WORKERS`).
- **Every request did the work twice.** The first version always returned class probabilities, and for a random forest `predict_proba` costs as much as `predict`. Probabilities are now opt-in per request.
- **Thread oversubscription.** The image sets `OMP_NUM_THREADS=1` so each worker process uses one core for numeric libraries.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODELDOCK_BUNDLE` | (required) | Bundle directory |
| `MODELDOCK_WORKERS` | 1 (2 in the image) | Server processes, each with its own copy of the model |
| `MODELDOCK_INFERENCE_THREADS` | 1 | Predictions that may run at once per process |
| `MODELDOCK_MAX_BATCH` | 1000 | Largest batch accepted |
| `MODELDOCK_STRICT_VERSIONS` | off | Refuse to start on a scikit-learn version mismatch |
| `MODELDOCK_LOG_LEVEL` | info | Log level |

## Development

```bash
make install    # uv venv and editable install with dev extras
make lint       # ruff check and format check
make test       # pytest with coverage
make docker-build docker-run smoke bench
```

CI (`.github/workflows/ci.yml`) runs on every push:

1. ruff and pytest on Python 3.11, 3.12 and 3.13, failing under 95% coverage
2. builds the image, starts it with `--read-only --cap-drop ALL`, and runs `scripts/smoke.py`
3. load tests the container with loadline and fails if p95 is over 250 ms or more than 0.1% of requests fail
4. on a version tag, pushes the image to GitHub Container Registry

## Layout

```
src/modeldock/
  schema.py     infer the schema from a DataFrame, build request validators, range checks
  bundle.py     pack and load bundles with checksum and sample checks
  service.py    FastAPI app, inference lane, request IDs, JSON logs, metrics
  cli.py        inspect, verify, serve, example
  examples.py   wine and diabetes demo bundles
tests/          87 tests across schema, bundle, service and CLI
scripts/smoke.py
Dockerfile, docker-compose.yml, Makefile
```

## License

MIT
