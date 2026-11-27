"""Small read and write helpers. Every writer creates the parent folder first.

Text files are written as UTF-8 with LF line endings on every OS, so outputs and their md5s are the
same on Windows, macOS and Linux.
"""
import json
from pathlib import Path

import pandas as pd


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_parquet(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)
    return path


def write_csv(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def write_json(obj, path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_parquet(path, columns=None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def read_csv(path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)
