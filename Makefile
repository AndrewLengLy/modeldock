.PHONY: install lint test docker-build docker-run smoke bench clean

install:
	uv venv .venv && uv pip install -e ".[dev]"

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

test:
	pytest --cov=modeldock --cov-report=term-missing

docker-build:
	docker build -t modeldock:local .

docker-run:
	docker run --rm -p 8080:8080 --read-only --tmpfs /tmp --cap-drop ALL modeldock:local

smoke:
	python3 scripts/smoke.py http://localhost:8080

# Needs loadline on your PATH: go install github.com/AndrewLengLy/loadline@latest
bench:
	curl -fsS localhost:8080/v1/model \
	  | python3 -c 'import json,sys; print(json.dumps({"instances":[json.load(sys.stdin)["example"]]}))' > /tmp/body.json
	loadline -url http://localhost:8080/v1/predict -method POST -body @/tmp/body.json -c 16 -d 20s -warmup 50

clean:
	rm -rf .venv .pytest_cache .coverage build dist bundles
