#!/usr/bin/env python3
"""Forward local epoch events to the Cloudflare telemetry Worker."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import subprocess
from pathlib import Path

def send(url: str, token: str, payload: dict) -> bool:
    script = r"""
const fs = require("fs");
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
fetch(process.env.TELEMETRY_POST_URL, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer " + process.env.TELEMETRY_POST_TOKEN
  },
  body: JSON.stringify(payload)
}).then(async response => {
  const body = await response.text();
  if (!response.ok) {
    console.error("HTTP " + response.status + ": " + body);
    process.exitCode = 1;
  } else {
    console.log(body);
  }
}).catch(error => {
  console.error(String(error));
  process.exitCode = 1;
});
"""
    env = dict(os.environ)
    env["TELEMETRY_POST_URL"] = url.rstrip("/") + "/api/workflow"
    env["TELEMETRY_POST_TOKEN"] = token
    for attempt in range(3):
        try:
            result = subprocess.run(
                ["node", "-e", script],
                input=json.dumps(payload, separators=(",", ":")),
                text=True, capture_output=True, env=env, timeout=20
            )
            if result.returncode == 0:
                return True
            detail = (result.stderr or result.stdout).strip()
            if attempt == 2:
                print(f"Telemetry event not delivered; training continues: {detail}", file=sys.stderr)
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
