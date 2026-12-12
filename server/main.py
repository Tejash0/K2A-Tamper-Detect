"""Verification server: chain indexer, edge backups, file verification, live alerts.

Usage:  uv run python -m server.main --config server.toml
"""

import argparse
import logging
import os
import tempfile

import uvicorn

from .api import Config, create_app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config.load(args.config)
    app = create_app(cfg)
    # Multipart parsing spools large uploads to the temp dir: keep them in data_dir/tmp,
    # which create_app empties at start, instead of /tmp (often RAM-backed).
    tempfile.tempdir = os.path.join(cfg.data_dir, "tmp")
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
