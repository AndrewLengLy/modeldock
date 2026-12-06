"""Smoke test a running modeldock service. Used by CI against the Docker container.

python scripts/smoke.py http://localhost:8080
"""

import json
import sys
import time
import urllib.error
import urllib.request


def call(base: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base + path,
        data=data,
        headers={"content-type": "application/json"},
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def wait_until_ready(base: str, seconds: int = 60) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if call(base, "/readyz")[0] == 200:
                return
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(1)
    raise SystemExit(f"{base} was not ready after {seconds}s")


def main(base: str) -> None:
    wait_until_ready(base)
    status, info = call(base, "/v1/model")
    assert status == 200, info
    row = info["example"]

    status, body = call(base, "/v1/predict", {"instances": [row, row]})
    assert status == 200, body
    assert len(body["predictions"]) == 2, body

    bad = dict(row)
    bad[next(iter(bad))] = "not a number"
    status, body = call(base, "/v1/predict", {"instances": [bad]})
    assert status == 422, body

    print(f"smoke ok: {info['name']} {info['version']} answered and rejected bad input")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080")
