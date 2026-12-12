#!/usr/bin/env python3
"""Transparent JSON reader for gzip-compacted processed data.

Compacted files keep their original `.json`/`.jsonl` names, so every existing
glob and path check keeps working. `read_json` detects the gzip magic bytes and
decompresses on the fly; plain files are read as usual.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

GZIP_MAGIC = b"\x1f\x8b"


def read_text_compact(path: Path | str) -> str:
    path = Path(path)
    data = path.read_bytes()
    if data.startswith(GZIP_MAGIC):
        return gzip.decompress(data).decode("utf-8")
    sibling = Path(str(path) + ".gz")
    if sibling.is_file():
        return gzip.decompress(sibling.read_bytes()).decode("utf-8")
    return data.decode("utf-8")


def read_json(path: Path | str):
    return json.loads(read_text_compact(path))


def read_jsonl(path: Path | str):
    return [json.loads(line) for line in read_text_compact(path).splitlines() if line.strip()]
