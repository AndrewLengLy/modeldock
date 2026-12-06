"""FastAPI service that serves one bundle."""

import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .bundle import Bundle, load

DEFAULT_MAX_BATCH = 1000
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

log = logging.getLogger("modeldock")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname.lower(),
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.handlers[:] = [handler]
    log.setLevel(level.upper())
    log.propagate = False


class Metrics:
    """Request counters in Prometheus text format, with no extra dependency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, int], int] = defaultdict(int)
        self.latency_sum: dict[str, float] = defaultdict(float)
        self.latency_count: dict[str, int] = defaultdict(int)
        self.predictions = 0
        self.range_warnings = 0

    def observe(self, path: str, status: int, seconds: float) -> None:
        with self._lock:
            self.requests[(path, status)] += 1
            self.latency_sum[path] += seconds
            self.latency_count[path] += 1

    def add_predictions(self, count: int, warnings: int) -> None:
        with self._lock:
            self.predictions += count
            self.range_warnings += warnings

    def render(self) -> str:
        with self._lock:
            lines = [
                "# TYPE modeldock_requests_total counter",
                *(
                    f'modeldock_requests_total{{path="{p}",status="{s}"}} {n}'
                    for (p, s), n in sorted(self.requests.items())
                ),
                "# TYPE modeldock_request_seconds summary",
                *(
                    f'modeldock_request_seconds_sum{{path="{p}"}} {v:.6f}'
                    for p, v in sorted(self.latency_sum.items())
                ),
                *(
                    f'modeldock_request_seconds_count{{path="{p}"}} {n}'
                    for p, n in sorted(self.latency_count.items())
                ),
                "# TYPE modeldock_predictions_total counter",
                f"modeldock_predictions_total {self.predictions}",
                "# TYPE modeldock_range_warnings_total counter",
                f"modeldock_range_warnings_total {self.range_warnings}",
            ]
        return "\n".join(lines) + "\n"


def create_app(
    bundle: Bundle, *, max_batch: int = DEFAULT_MAX_BATCH, inference_threads: int = 1
) -> FastAPI:
    """Build the API for one bundle.

    inference_threads caps how many predictions run at once in this process.
    Model code holds the GIL for most of a scikit-learn predict, so running
    many at once in threads only adds switching. Load tests showed throughput
    halving at 4+ concurrent requests without the cap. Add processes
    (``modeldock serve --workers``) for more throughput.
    """
    if max_batch < 1:
        raise ValueError("max_batch must be at least 1")
    if inference_threads < 1:
        raise ValueError("inference_threads must be at least 1")
    lane = threading.BoundedSemaphore(inference_threads)

    Instance = bundle.schema.row_model()

    class PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        instances: list[Instance] = Field(min_length=1, max_length=max_batch)  # type: ignore[valid-type]
        probabilities: bool = False

    class Warning_(BaseModel):
        index: int
        feature: str
        value: float
        min: float
        max: float

    class PredictResponse(BaseModel):
        model: str
        version: str
        predictions: list[Any]
        probabilities: list[dict[str, float]] | None
        warnings: list[Warning_]

    app = FastAPI(
        title=f"modeldock: {bundle.name}",
        version=bundle.version,
        description=bundle.manifest.get("description") or None,
    )
    app.state.bundle = bundle
    app.state.metrics = metrics = Metrics()

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes each bad input back. A NaN or
        # Infinity input cannot be written as JSON, which turned a 422 into a
        # 500, and echoing a 1,000-row batch is noisy. Return where and why only.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return JSONResponse(
            {"detail": errors, "request_id": getattr(request.state, "request_id", None)},
            status_code=422,
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            log.exception(
                "unhandled error",
                extra={"fields": {"request_id": request_id, "path": request.url.path}},
            )
            response = JSONResponse(
                {"detail": "internal error", "request_id": request_id}, status_code=500
            )
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.observe(path, status, elapsed)
        response.headers["X-Request-ID"] = request_id
        log.info(
            "request",
            extra={
                "fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "ms": round(elapsed * 1000, 2),
                }
            },
        )
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        return {"status": "ready", "model": bundle.name, "version": bundle.version}

    @app.get("/v1/model")
    def model_info() -> dict[str, Any]:
        m = bundle.manifest
        return {
            "name": m["name"],
            "version": m["version"],
            "description": m.get("description", ""),
            "task": m["task"],
            "estimator": m.get("estimator"),
            "classes": m.get("classes"),
            "created_at": m.get("created_at"),
            "sha256": m["artifact"]["sha256"],
            "runtime": m.get("runtime"),
            "max_batch": max_batch,
            "inference_threads": inference_threads,
            "features": bundle.schema.to_dict()["features"],
            "example": bundle.samples[0] if bundle.samples else None,
        }

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(body: PredictRequest) -> dict[str, Any]:
        # A sync endpoint runs in FastAPI's thread pool, so a slow model does
        # not block the event loop for health checks.
        rows = [inst.model_dump(by_alias=True) for inst in body.instances]
        with lane:
            result = bundle.predict(rows, probabilities=body.probabilities)
        metrics.add_predictions(len(rows), len(result["warnings"]))
        return {"model": bundle.name, "version": bundle.version, **result}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus() -> str:
        return metrics.render()

    return app


def app_from_env() -> FastAPI:
    """Factory for ``uvicorn --factory``. Reads MODELDOCK_* environment variables."""
    configure_logging(os.environ.get("MODELDOCK_LOG_LEVEL", "INFO"))
    path = os.environ.get("MODELDOCK_BUNDLE")
    if not path:
        raise RuntimeError("set MODELDOCK_BUNDLE to the bundle directory")
    max_batch = int(os.environ.get("MODELDOCK_MAX_BATCH", DEFAULT_MAX_BATCH))
    threads = int(os.environ.get("MODELDOCK_INFERENCE_THREADS", 1))
    strict = os.environ.get("MODELDOCK_STRICT_VERSIONS", "").lower() in ("1", "true", "yes")
    bundle = load(path, strict_versions=strict)
    log.info(
        "bundle loaded",
        extra={
            "fields": {
                "model": bundle.name,
                "version": bundle.version,
                "sha256": bundle.manifest["artifact"]["sha256"][:12],
            }
        },
    )
    return create_app(bundle, max_batch=max_batch, inference_threads=threads)
