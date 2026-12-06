"""Demo bundles built from datasets that ship with scikit-learn (no download needed)."""

from __future__ import annotations

from pathlib import Path

from sklearn.datasets import load_diabetes, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bundle import pack

EXAMPLES = ("wine", "diabetes")


def build(name: str, out_dir: str | Path, *, overwrite: bool = False) -> tuple[Path, float]:
    """Train a demo model, pack it, and return the bundle path and holdout score."""
    if name == "wine":
        data = load_wine(as_frame=True)
        model = RandomForestClassifier(n_estimators=200, random_state=0)
        description = "Wine cultivar classifier (UCI wine data). Score is holdout accuracy."
    elif name == "diabetes":
        data = load_diabetes(as_frame=True)
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        description = (
            "Diabetes progression regressor (sklearn diabetes data). Score is holdout R^2."
        )
    else:
        raise ValueError(f"unknown example {name!r}; choose from {', '.join(EXAMPLES)}")

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, random_state=0
    )
    model.fit(X_train, y_train)
    score = float(model.score(X_test, y_test))
    path = pack(
        model,
        X_train,
        name=name,
        version="1.0.0",
        out_dir=out_dir,
        description=description,
        overwrite=overwrite,
    )
    return path, score
