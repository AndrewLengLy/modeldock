import json
import shutil

import joblib
import pytest
from sklearn.dummy import DummyClassifier

from modeldock import BundleError, BundleIntegrityError, load, pack
from modeldock.bundle import ARTIFACT, MANIFEST, SAMPLES, _sha256

from .conftest import invoice_frame


def test_round_trip(invoice_path, invoice_model):
    model, frame = invoice_model
    bundle = load(invoice_path)
    assert bundle.name == "invoice-late"
    assert bundle.version == "0.1.0"
    assert bundle.task == "classification"
    assert bundle.manifest["classes"] == [0, 1]
    assert len(bundle.samples) == 5
    rows = bundle.samples
    expected = model.predict(frame.head(5)).tolist()
    assert bundle.predict(rows)["predictions"] == expected


def test_regression_bundle_has_no_probabilities(diabetes_path):
    bundle = load(diabetes_path)
    result = bundle.predict(bundle.samples, probabilities=True)
    assert bundle.task == "regression"
    assert result["probabilities"] is None
    assert all(isinstance(p, float) for p in result["predictions"])


def test_probabilities_sum_to_one(wine_path):
    bundle = load(wine_path)
    assert bundle.predict(bundle.samples)["probabilities"] is None
    for row in bundle.predict(bundle.samples, probabilities=True)["probabilities"]:
        assert sum(row.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["Invoice", "-x", "a b", "x" * 64, ""])
def test_rejects_bad_names(tmp_path, invoice_model, name):
    model, frame = invoice_model
    with pytest.raises(BundleError, match="name"):
        pack(model, frame, name=name, version="1.0.0", out_dir=tmp_path / "b")


@pytest.mark.parametrize("version", ["1", "1.0", "v1.0.0", "1.0.0.0"])
def test_rejects_bad_versions(tmp_path, invoice_model, version):
    model, frame = invoice_model
    with pytest.raises(BundleError, match="version"):
        pack(model, frame, name="m", version=version, out_dir=tmp_path / "b")


def test_accepts_prerelease_version(tmp_path, invoice_model):
    model, frame = invoice_model
    pack(model, frame, name="m", version="1.0.0-rc.1", out_dir=tmp_path / "b")


def test_rejects_objects_without_predict(tmp_path):
    frame, _ = invoice_frame()
    with pytest.raises(BundleError, match="predict"):
        pack(object(), frame, name="m", version="1.0.0", out_dir=tmp_path / "b")


def test_rejects_zero_samples(tmp_path, invoice_model):
    model, frame = invoice_model
    with pytest.raises(BundleError, match="n_samples"):
        pack(model, frame, name="m", version="1.0.0", out_dir=tmp_path / "b", n_samples=0)


def test_rejects_model_that_fails_on_its_own_schema(tmp_path):
    frame, _ = invoice_frame()
    unfitted = DummyClassifier()
    with pytest.raises(BundleError, match="could not predict"):
        pack(unfitted, frame, name="m", version="1.0.0", out_dir=tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_refuses_to_overwrite_without_flag(tmp_path, invoice_model):
    model, frame = invoice_model
    out = tmp_path / "b"
    pack(model, frame, name="m", version="1.0.0", out_dir=out)
    with pytest.raises(BundleError, match="already exists"):
        pack(model, frame, name="m", version="1.0.1", out_dir=out)
    pack(model, frame, name="m", version="1.0.1", out_dir=out, overwrite=True)
    assert json.loads((out / MANIFEST).read_text())["version"] == "1.0.1"
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def copy_bundle(src, tmp_path):
    dst = tmp_path / "copy"
    shutil.copytree(src, dst)
    return dst


def test_detects_tampered_artifact(tmp_path, wine_path):
    path = copy_bundle(wine_path, tmp_path)
    with (path / ARTIFACT).open("ab") as fh:
        fh.write(b"\0")
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load(path)


def test_detects_swapped_model(tmp_path, wine_path, invoice_model):
    # A different model with a correct checksum still fails, because the stored
    # samples no longer reproduce.
    path = copy_bundle(wine_path, tmp_path)
    swapped = DummyClassifier(strategy="constant", constant=2)
    swapped.fit(load(wine_path).schema.to_frame(load(wine_path).samples), [0, 1, 2, 0, 1])
    joblib.dump(swapped, path / ARTIFACT)
    manifest = json.loads((path / MANIFEST).read_text())
    manifest["artifact"]["sha256"] = _sha256(path / ARTIFACT)
    (path / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="stored samples changed"):
        load(path)
    assert load(path, verify=False).name == "wine"


def test_requires_samples_when_verifying(tmp_path, wine_path):
    path = copy_bundle(wine_path, tmp_path)
    (path / SAMPLES).unlink()
    with pytest.raises(BundleIntegrityError, match="missing or empty"):
        load(path)


def edit_manifest(path, **changes):
    manifest = json.loads((path / MANIFEST).read_text())
    for key, value in changes.items():
        if value is None:
            manifest.pop(key)
        else:
            manifest[key] = value
    (path / MANIFEST).write_text(json.dumps(manifest))


def test_warns_on_sklearn_version_mismatch(tmp_path, wine_path):
    path = copy_bundle(wine_path, tmp_path)
    manifest = json.loads((path / MANIFEST).read_text())
    edit_manifest(path, runtime={**manifest["runtime"], "sklearn": "0.24.2"})
    with pytest.warns(RuntimeWarning, match=r"0\.24\.2"):
        load(path)
    with pytest.raises(BundleError, match=r"0\.24\.2"):
        load(path, strict_versions=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format_version": 99}, "not supported"),
        ({"schema": None}, "missing 'schema'"),
    ],
)
def test_rejects_bad_manifests(tmp_path, wine_path, change, message):
    path = copy_bundle(wine_path, tmp_path)
    edit_manifest(path, **change)
    with pytest.raises(BundleError, match=message):
        load(path)


def test_rejects_missing_or_corrupt_files(tmp_path, wine_path):
    with pytest.raises(BundleError, match="not found"):
        load(tmp_path / "nope")
    path = copy_bundle(wine_path, tmp_path)
    (path / ARTIFACT).unlink()
    with pytest.raises(BundleError, match="not found"):
        load(path)
    (path / MANIFEST).write_text("{")
    with pytest.raises(BundleError, match="not valid JSON"):
        load(path)
