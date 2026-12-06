"""Write and read model bundles.

A bundle is a directory with three files:

* ``model.joblib``: the fitted estimator.
* ``manifest.json``: name, version, task, input schema, runtime versions, the
  SHA-256 of the artifact, and predictions on a few training rows.
* ``samples.json``: those training rows, used as a smoke test on load.

Loading checks the checksum and re-runs the stored samples. A bundle whose
predictions changed (for example after a scikit-learn upgrade) fails loudly
at startup, before any caller sees a different answer.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import is_classifier, is_regressor

from .errors import BundleError, BundleIntegrityError
from .schema import Schema, to_builtin

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
ARTIFACT = "model.joblib"
SAMPLES = "samples.json"

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")
FLOAT_TOLERANCE = 1e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def _major_minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: to_builtin(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def _task(model: Any) -> str:
    if is_classifier(model):
        return "classification"
    if is_regressor(model):
        return "regression"
    return "other"


def _same(expected: Any, actual: Any) -> bool:
    if isinstance(expected, float) or isinstance(actual, float):
        return math.isclose(float(expected), float(actual), rel_tol=1e-7, abs_tol=FLOAT_TOLERANCE)
    return expected == actual


@dataclass
class Bundle:
    path: Path
    manifest: dict[str, Any]
    model: Any
    schema: Schema
    samples: list[dict[str, Any]]

    @property
    def name(self) -> str:
        return self.manifest["name"]

    @property
    def version(self) -> str:
        return self.manifest["version"]

    @property
    def task(self) -> str:
        return self.manifest["task"]

    def predict(self, rows: list[dict[str, Any]], *, probabilities: bool = False) -> dict[str, Any]:
        """Predict for already-validated rows keyed by feature name.

        Class probabilities are opt-in. For tree ensembles predict_proba costs
        about as much as predict, so computing both doubled the time per
        request in load tests.
        """
        frame = self.schema.to_frame(rows)
        predictions = [to_builtin(p) for p in np.asarray(self.model.predict(frame)).tolist()]
        probs = None
        if probabilities and self.task == "classification" and hasattr(self.model, "predict_proba"):
            classes = [to_builtin(c) for c in self.model.classes_]
            probs = [
                {str(c): float(p) for c, p in zip(classes, row, strict=True)}
                for row in self.model.predict_proba(frame)
            ]
        return {
            "predictions": predictions,
            "probabilities": probs,
            "warnings": self.schema.range_warnings(rows),
        }


def pack(
    model: Any,
    frame: pd.DataFrame,
    *,
    name: str,
    version: str,
    out_dir: str | os.PathLike[str],
    description: str = "",
    n_samples: int = 5,
    overwrite: bool = False,
    max_categories: int = 50,
) -> Path:
    """Save a fitted model and its input schema as a bundle directory."""
    if not NAME_RE.match(name):
        raise BundleError(
            f"name {name!r} must use lowercase letters, digits, '-' or '_' "
            "and start with a letter or digit"
        )
    if not VERSION_RE.match(version):
        raise BundleError(f"version {version!r} must look like 1.2.3")
    if not hasattr(model, "predict"):
        raise BundleError("model has no predict method")
    if n_samples < 1:
        raise BundleError("n_samples must be at least 1")

    schema = Schema.infer(frame, max_categories=max_categories)
    samples = _records(frame.head(n_samples))
    sample_frame = schema.to_frame(samples)
    try:
        expected = [to_builtin(p) for p in np.asarray(model.predict(sample_frame)).tolist()]
    except Exception as exc:
        raise BundleError(
            f"model could not predict on rows rebuilt from its own schema: {exc}"
        ) from exc

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise BundleError(
            f"{out} already exists and is not empty; pass overwrite=True to replace it"
        )
    out.parent.mkdir(parents=True, exist_ok=True)

    # Build in a sibling temp directory, then swap it in, so a crash halfway
    # never leaves a half-written bundle where a service might load it.
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        artifact = tmp / ARTIFACT
        joblib.dump(model, artifact)
        classes = [to_builtin(c) for c in model.classes_] if hasattr(model, "classes_") else None
        manifest = {
            "format_version": FORMAT_VERSION,
            "name": name,
            "version": version,
            "description": description,
            "task": _task(model),
            "estimator": type(model).__name__,
            "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "artifact": {
                "file": ARTIFACT,
                "sha256": _sha256(artifact),
                "bytes": artifact.stat().st_size,
            },
            "runtime": _runtime(),
            "schema": schema.to_dict(),
            "classes": classes,
            "sample_predictions": expected,
        }
        (tmp / SAMPLES).write_text(json.dumps(samples, indent=2) + "\n")
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def read_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    manifest_path = Path(path) / MANIFEST
    if not manifest_path.is_file():
        raise BundleError(f"{manifest_path} not found")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise BundleError(f"{manifest_path} is not valid JSON: {exc}") from exc
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BundleError(
            f"bundle format {manifest.get('format_version')!r} is not supported "
            f"(this modeldock reads format {FORMAT_VERSION})"
        )
    for key in ("name", "version", "task", "artifact", "schema", "sample_predictions"):
        if key not in manifest:
            raise BundleError(f"manifest is missing {key!r}")
    return manifest


def load(
    path: str | os.PathLike[str], *, verify: bool = True, strict_versions: bool = False
) -> Bundle:
    """Load a bundle, checking its checksum and stored sample predictions.

    Only load bundles you trust. joblib files can run code when they are
    loaded; the checksum proves the file was not changed since packing, not
    who packed it.
    """
    root = Path(path)
    manifest = read_manifest(root)
    artifact = root / manifest["artifact"]["file"]
    if not artifact.is_file():
        raise BundleError(f"{artifact} not found")
    if verify and _sha256(artifact) != manifest["artifact"]["sha256"]:
        raise BundleIntegrityError(f"{artifact} does not match the SHA-256 in the manifest")

    packed = manifest.get("runtime", {}).get("sklearn", "")
    if packed and _major_minor(packed) != _major_minor(sklearn.__version__):
        message = f"bundle was packed with scikit-learn {packed}, running {sklearn.__version__}"
        if strict_versions:
            raise BundleError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    schema = Schema.from_dict(manifest["schema"])
    samples_path = root / SAMPLES
    samples = json.loads(samples_path.read_text()) if samples_path.is_file() else []
    model = joblib.load(artifact)
    bundle = Bundle(root, manifest, model, schema, samples)

    if verify:
        if not samples:
            raise BundleIntegrityError(f"{samples_path} is missing or empty")
        actual = bundle.predict(samples)["predictions"]
        expected = manifest["sample_predictions"]
        if len(actual) != len(expected) or not all(
            _same(e, a) for e, a in zip(expected, actual, strict=True)
        ):
            raise BundleIntegrityError(
                "predictions on the stored samples changed since packing; "
                f"expected {expected}, got {actual}"
            )
    return bundle
