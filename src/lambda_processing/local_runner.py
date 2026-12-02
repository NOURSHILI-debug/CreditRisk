"""Run the Lambda raw -> processed logic on the local lake (offline mode).

In AWS, S3 ObjectCreated events under ``raw/`` trigger
``credit-risk-lambda-parquet``. When the demo runs without AWS, this runner
applies the *same* ``_process_record`` code to ``local_lake/raw`` through a
small S3-compatible adapter, so processed Parquet and rejections are identical.

    python src/lambda_processing/local_runner.py
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lambda_processing.handler import _process_record  # noqa: E402
from project_paths import PROJECT_ROOT  # noqa: E402

DEFAULT_LAKE = PROJECT_ROOT / "local_lake"
LOCAL_BUCKET = "local-lake"


class LocalObjectMissing(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(f"{key} not found")
        self.response = {
            "Error": {"Code": "404"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        }


class LocalS3Client:
    """Just enough of the boto3 S3 client API for the Lambda handler."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def _path(self, key: str) -> Path:
        return self.base_dir / key

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        path = self._path(Key)
        if not path.exists():
            raise LocalObjectMissing(Key)
        return {"Body": io.BytesIO(path.read_bytes())}

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        if not self._path(Key).exists():
            raise LocalObjectMissing(Key)
        return {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_: Any) -> dict[str, Any]:  # noqa: N803
        path = self._path(Key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body)
        return {}


def s3_record(key: str) -> dict[str, Any]:
    return {
        "eventSource": "aws:s3",
        "eventName": "ObjectCreated:Put",
        "s3": {"object": {"key": key}},
    }


def process_local_lake(base_dir: Path = DEFAULT_LAKE) -> dict[str, int]:
    client = LocalS3Client(base_dir)
    counts: dict[str, int] = {}
    raw_root = Path(base_dir) / "raw"
    if not raw_root.exists():
        return counts
    for path in sorted(raw_root.rglob("*.json")):
        key = str(path.relative_to(base_dir)).replace("\\", "/")
        status = _process_record(s3_record(key), client, LOCAL_BUCKET)
        counts[status] = counts.get(status, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lake", type=Path, default=DEFAULT_LAKE)
    args = parser.parse_args(argv)
    counts = process_local_lake(args.lake)
    print("Summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
