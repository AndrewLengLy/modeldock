import json

import pytest

from modeldock import cli
from modeldock.bundle import ARTIFACT


def test_inspect(wine_path, capsys):
    assert cli.main(["inspect", str(wine_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("wine 1.0.0")
    assert "od280/od315_of_diluted_wines" in out


def test_inspect_categorical(invoice_path, capsys):
    assert cli.main(["inspect", str(invoice_path)]) == 0
    out = capsys.readouterr().out
    assert "{central, east, west}" in out
    assert "nullable" in out


def test_inspect_json(wine_path, capsys):
    assert cli.main(["inspect", "--json", str(wine_path)]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "wine"


def test_verify_ok_and_failure(wine_path, tmp_path, capsys):
    assert cli.main(["verify", str(wine_path)]) == 0
    assert "ok: wine 1.0.0" in capsys.readouterr().out

    import shutil

    broken = tmp_path / "broken"
    shutil.copytree(wine_path, broken)
    (broken / ARTIFACT).write_bytes(b"not a model")
    assert cli.main(["verify", str(broken)]) == 1
    assert "SHA-256" in capsys.readouterr().err


def test_example(tmp_path, capsys):
    assert cli.main(["example", "diabetes", str(tmp_path / "d")]) == 0
    assert "holdout score" in capsys.readouterr().out
    assert cli.main(["example", "diabetes", str(tmp_path / "d")]) == 1
    assert cli.main(["example", "diabetes", str(tmp_path / "d"), "--overwrite"]) == 0


def test_example_rejects_unknown_name():
    from modeldock.examples import build

    with pytest.raises(ValueError, match="unknown example"):
        build("titanic", "/tmp/x")


def test_serve_requires_a_bundle(monkeypatch, capsys):
    monkeypatch.delenv("MODELDOCK_BUNDLE", raising=False)
    assert cli.main(["serve"]) == 2
    assert "MODELDOCK_BUNDLE" in capsys.readouterr().err


def test_serve_passes_settings_to_uvicorn(monkeypatch, wine_path):
    calls = {}

    def fake_run(target, **kwargs):
        calls["target"] = target
        calls.update(kwargs)

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.delenv("MODELDOCK_STRICT_VERSIONS", raising=False)
    assert (
        cli.main(["serve", str(wine_path), "--port", "9000", "--max-batch", "10", "--strict"]) == 0
    )
    assert calls["target"] == "modeldock.service:app_from_env"
    assert calls["factory"] is True
    assert calls["port"] == 9000
    import os

    assert os.environ["MODELDOCK_MAX_BATCH"] == "10"
    assert os.environ["MODELDOCK_STRICT_VERSIONS"] == "1"
