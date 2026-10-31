#!/usr/bin/env python3
"""Resolve replay beatmap MD5 hashes through the official osu! API v2."""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API = "https://osu.ppy.sh/api/v2"


def request_json(url, data=None, headers=None):
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(
        url, data=body, headers=headers or {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def access_token(client_id, client_secret):
    payload = {
        "client_id": int(client_id),
        "client_secret": client_secret,
        "grant_type": "client_credentials",
        "scope": "public",
    }
    result = request_json(
        "https://osu.ppy.sh/oauth/token", payload,
        {"Content-Type": "application/json", "Accept": "application/json"},
    )
    token = result.get("access_token")
    if not token:
        raise RuntimeError("osu! OAuth response did not include an access token.")
    return token


def lookup_checksum(checksum, token):
    query = urllib.parse.urlencode({"checksum": checksum})
    url = f"{API}/beatmaps/lookup?{query}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        result = request_json(url, headers=headers)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    fields = (
        "id", "beatmapset_id", "mode", "version", "difficulty_rating",
        "total_length", "hit_length", "bpm", "cs", "ar", "accuracy",
        "drain", "count_circles", "count_sliders", "count_spinners",
    )
    return {key: result.get(key) for key in fields}


def collect_checksums(index):
    result = set()
    for entry in index.get("entries", []):
        value = entry.get("beatmap_md5")
        if isinstance(value, str) and len(value) == 32:
            result.add(value.lower())
    return sorted(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("models/replay-reference-index.json"))
    parser.add_argument("--output", type=Path, default=Path("metadata/beatmap_lookup.json"))
    parser.add_argument("--delay", type=float, default=0.25)
    args = parser.parse_args()

    client_id = os.environ.get("OSU_CLIENT_ID", "").strip()
    client_secret = os.environ.get("OSU_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise SystemExit(
            "Set OSU_CLIENT_ID and OSU_CLIENT_SECRET as environment variables; "
            "never put credentials in the repository."
        )
    index = json.loads(args.index.read_text(encoding="utf-8"))
    checksums = collect_checksums(index)
    token = access_token(client_id, client_secret)
    existing = {}
    if args.output.exists():
        try:
            existing = json.loads(args.output.read_text(encoding="utf-8")).get("beatmaps", {})
        except (OSError, json.JSONDecodeError):
            existing = {}

    resolved, missing = 0, 0
    for checksum in checksums:
        if checksum not in existing:
            try:
                existing[checksum] = lookup_checksum(checksum, token)
            except urllib.error.HTTPError as error:
                raise RuntimeError(f"osu! API lookup failed for {checksum}: HTTP {error.code}") from error
            time.sleep(max(0.0, args.delay))
        if existing[checksum] is None:
            missing += 1
        else:
            resolved += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "source": "official_osu_api_v2",
        "lookup_key": "beatmap_md5",
        "requested_unique_checksums": len(checksums),
        "resolved": resolved,
        "not_found": missing,
        "beatmaps": existing,
        "limitations": [
            "API metadata does not replace the original .osu hitobject data.",
            "Skill analysis still requires the exact .osu file whose MD5 matches the replay.",
        ],
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("requested_unique_checksums", "resolved", "not_found", "source")}, indent=2))


if __name__ == "__main__":
    main()
