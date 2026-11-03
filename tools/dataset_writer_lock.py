#!/usr/bin/env python3
"""Shared exclusive lock for all local writers of the dataset Git worktree."""
from __future__ import annotations
import fcntl
from contextlib import contextmanager
from pathlib import Path
LOCK_PATH = Path.home() / ".local" / "state" / "osu-replay-collector" / "dataset-writer.lock"
@contextmanager
def dataset_writer_lock():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+", encoding="utf-8") as handle:
        print("Ожидание общей блокировки репозитория…", flush=True)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            print("Блокировка получена.", flush=True)
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
