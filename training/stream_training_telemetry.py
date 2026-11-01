#!/usr/bin/env python3
"""Forward local epoch events to the Cloudflare telemetry Worker."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

def send(url: str, token: str, payload: dict) -> bool:
    request = urllib.request.Request(
        url.rstrip("/") + "/api/workflow",
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                response.read()
            return True
        except urllib.error.HTTPError as exc:
            detail = exc.read(1200).decode("utf-8", errors="replace")
            if attempt == 2:
                print(f"Telemetry event not delivered; training continues: HTTP {exc.code}: {detail}", file=sys.stderr)
            else:
                time.sleep(1.0 * (attempt + 1))
        except Exception as exc:
            if attempt == 2:
                print(f"Telemetry event not delivered; training continues: {type(exc).__name__}: {exc}", file=sys.stderr)
            else:
                time.sleep(1.0 * (attempt + 1))
    return False

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--url", default=os.environ.get("TELEMETRY_URL", ""))
    args = parser.parse_args()
    token = os.environ.get("TELEMETRY_INGEST_TOKEN", "")
    if not args.url or not token:
        print("Live telemetry disabled: endpoint or ingest secret is missing.")
        return 0
    offset = 0
    started = time.monotonic()
    completed = False
    while not completed and time.monotonic() - started < 24 * 60 * 60:
        if args.log.exists():
            with args.log.open("r", encoding="utf-8") as stream:
                stream.seek(offset)
                while True:
                    line = stream.readline()
                    if not line:
                        break
                    offset = stream.tell()
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    send(args.url, token, payload)
                    if payload.get("event") in ("completed", "failed"):
                        completed = True
                        break
        if not completed:
            time.sleep(0.4)
    if not completed:
        print("Telemetry stream ended without a completion marker; final static telemetry remains available.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
