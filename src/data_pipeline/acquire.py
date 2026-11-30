from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.common.config import (
    CELL2CELL_CANDIDATE_URLS,
    CELL2CELL_RAW_FILENAME,
    DATA_RAW_DIR,
    IBM_CANDIDATE_URLS,
    IBM_RAW_FILENAME,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_first_working(urls: Iterable[str], dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                content = resp.read()
            if len(content) < 10_000:
                raise RuntimeError(f"Downloaded payload too small ({len(content)} bytes) from {url}")
            dest.write_bytes(content)
            return url
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All candidate URLs failed for {dest.name}: {last_err}")


def acquire_datasets(force: bool = False) -> dict[str, dict[str, object]]:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ibm_path = DATA_RAW_DIR / IBM_RAW_FILENAME
    c2c_path = DATA_RAW_DIR / CELL2CELL_RAW_FILENAME

    manifest: dict[str, dict[str, object]] = {}

    if force or not ibm_path.exists():
        ibm_url = _download_first_working(IBM_CANDIDATE_URLS, ibm_path)
    else:
        ibm_url = "existing_local_raw_copy"

    if force or not c2c_path.exists():
        c2c_url = _download_first_working(CELL2CELL_CANDIDATE_URLS, c2c_path)
    else:
        c2c_url = "existing_local_raw_copy"

    ibm_df = pd.read_csv(ibm_path)
    c2c_df = pd.read_csv(c2c_path)

    if "customerID" not in ibm_df.columns or "Churn" not in ibm_df.columns:
        raise ValueError(f"Unexpected IBM Telco schema: {ibm_df.columns.tolist()[:10]}")
    if "CustomerID" not in c2c_df.columns or "Churn" not in c2c_df.columns:
        raise ValueError(f"Unexpected Cell2Cell schema: {c2c_df.columns.tolist()[:10]}")

    manifest["ibm_telco"] = {
        "path": str(ibm_path),
        "source_url": ibm_url,
        "sha256": _sha256(ibm_path),
        "rows": int(ibm_df.shape[0]),
        "columns": int(ibm_df.shape[1]),
        "churn_distribution": ibm_df["Churn"].value_counts(dropna=False).to_dict(),
    }
    manifest["cell2cell"] = {
        "path": str(c2c_path),
        "source_url": c2c_url,
        "sha256": _sha256(c2c_path),
        "rows": int(c2c_df.shape[0]),
        "columns": int(c2c_df.shape[1]),
        "churn_distribution": c2c_df["Churn"].value_counts(dropna=False).to_dict(),
    }

    manifest_path = DATA_RAW_DIR / "raw_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = acquire_datasets()
    print(json.dumps(info, indent=2))
