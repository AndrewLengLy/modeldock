"""Command line entry point: ``modeldock inspect | verify | serve | example``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from .bundle import load, read_manifest
from .errors import ModeldockError


def _inspect(args: argparse.Namespace) -> int:
    m = read_manifest(args.bundle)
    if args.json:
        print(json.dumps(m, indent=2))
        return 0
    print(f"{m['name']} {m['version']}  ({m['task']}, {m.get('estimator', '?')})")
    if m.get("description"):
        print(m["description"])
    print(f"sha256   {m['artifact']['sha256']}")
    print(f"packed   {m.get('created_at', '?')} with {m.get('runtime', {})}")
    print("features:")
    for f in m["schema"]["features"]:
        extra = ""
        if f["dtype"] in ("float", "int"):
            extra = f"[{f['min']}, {f['max']}]"
        elif f["dtype"] == "category":
            extra = (
                "{"
                + ", ".join(f["categories"][:5])
                + (", ..." if len(f["categories"]) > 5 else "")
                + "}"
            )
        null = " nullable" if f["nullable"] else ""
        print(f"  {f['name']:<32} {f['dtype']:<8} {extra}{null}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    bundle = load(args.bundle, strict_versions=args.strict)
    print(
        f"ok: {bundle.name} {bundle.version}, checksum matches, "
        f"{len(bundle.samples)} stored samples reproduce"
    )
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    path = args.bundle or os.environ.get("MODELDOCK_BUNDLE")
    if not path:
        print("error: pass a bundle path or set MODELDOCK_BUNDLE", file=sys.stderr)
        return 2
    os.environ["MODELDOCK_BUNDLE"] = path
    os.environ["MODELDOCK_MAX_BATCH"] = str(args.max_batch)
    if args.strict:
        os.environ["MODELDOCK_STRICT_VERSIONS"] = "1"
    uvicorn.run(
        "modeldock.service:app_from_env",
        factory=True,
        host=args.host,
        port=args.port,
        workers=args.workers,
        access_log=False,
        log_config=None,
    )
    return 0


def _example(args: argparse.Namespace) -> int:
    from .examples import build

    path, score = build(args.name, args.out, overwrite=args.overwrite)
    print(f"packed {args.name} example to {path} (holdout score {score:.3f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modeldock", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="print a bundle's manifest")
    p.add_argument("bundle")
    p.add_argument("--json", action="store_true", help="print the raw manifest")
    p.set_defaults(func=_inspect)

    p = sub.add_parser("verify", help="check checksum and stored sample predictions")
    p.add_argument("bundle")
    p.add_argument("--strict", action="store_true", help="fail on scikit-learn version mismatch")
    p.set_defaults(func=_verify)

    p = sub.add_parser("serve", help="serve a bundle over HTTP")
    p.add_argument("bundle", nargs="?", help="bundle path (default: $MODELDOCK_BUNDLE)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("MODELDOCK_WORKERS", 1)),
        help="server processes, one model copy each (default: $MODELDOCK_WORKERS or 1)",
    )
    p.add_argument(
        "--max-batch", type=int, default=int(os.environ.get("MODELDOCK_MAX_BATCH", 1000))
    )
    p.add_argument("--strict", action="store_true", help="fail on scikit-learn version mismatch")
    p.set_defaults(func=_serve)

    p = sub.add_parser("example", help="train and pack a demo bundle")
    p.add_argument("name", choices=["wine", "diabetes"])
    p.add_argument("out")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_example)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ModeldockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
