#!/usr/bin/env python3
"""Fetch .osu files by replay MD5; save only byte-for-byte checksum matches."""
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

ROOT = Path(".")
EVENTS = ROOT / "processed/events"
OUT = ROOT / "beatmaps"
META = ROOT / "metadata/beatmap_files.json"


def get(url, data=None, headers=None):
    request_headers = {"User-Agent": "Osu-Replay-Dataset/1.0", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=request_headers)
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read()


def json_get(url, data=None, headers=None):
    return json.loads(get(url, data, headers).decode("utf-8"))


def oauth():
    cid = os.environ.get("OSU_CLIENT_ID", "").strip()
    secret = os.environ.get("OSU_CLIENT_SECRET", "").strip()
    if not cid or not cid.isdigit() or not secret:
        raise RuntimeError("OSU_CLIENT_ID and OSU_CLIENT_SECRET are required")
    body = urllib.parse.urlencode({
        "client_id": cid, "client_secret": secret,
        "grant_type": "client_credentials", "scope": "public"
    }).encode()
    result = json_get("https://osu.ppy.sh/oauth/token", body, {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json"
    })
    return result["access_token"]


def checksums():
    found = set()
    for path in sorted(EVENTS.glob("std_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        value = data.get("beatmap_md5")
        if isinstance(value, str) and len(value) == 32:
            found.add(value.lower())
    return sorted(found)


def lookup(md5, token):
    url = "https://osu.ppy.sh/api/v2/beatmaps/lookup?" + urllib.parse.urlencode({"checksum": md5})
    try:
        result = json_get(url, headers={
            "Authorization": "Bearer " + token, "Accept": "application/json"
        })
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return result if result.get("beatmapset_id") else None


def get_osz(set_id, token):
    candidates = [
        ("https://osu.ppy.sh/beatmapsets/%s/download?noVideo=1" % set_id,
         {"Authorization": "Bearer " + token, "Accept": "application/octet-stream"}),
        ("https://catboy.best/d/%s" % set_id, {"Accept": "application/octet-stream"}),
        ("https://beatconnect.io/b/%s" % set_id, {"Accept": "application/octet-stream"}),
    ]
    errors = []
    for url, headers in candidates:
        try:
            raw = get(url, headers=headers)
            if zipfile.is_zipfile(BytesIO(raw)):
                return raw
            errors.append(url + ": response is not a valid ZIP")
        except Exception as exc:
            errors.append(url + ": " + str(exc))
        time.sleep(1.0)
    raise RuntimeError("; ".join(errors))


def exact_entry(osz, md5):
    with zipfile.ZipFile(BytesIO(osz)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".osu"):
                raw = archive.read(name)
                if hashlib.md5(raw).hexdigest() == md5:
                    return name, raw
    return None


def save_metadata(beatmaps):
    META.parent.mkdir(parents=True, exist_ok=True)
    verified = sum(1 for item in beatmaps.values() if item.get("status") == "verified")
    META.write_text(json.dumps({
        "schema_version": 1, "lookup_key": "replay_beatmap_md5",
        "verified_files": verified,
        "not_found_or_unverified": len(beatmaps) - verified,
        "beatmaps": beatmaps
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = {}
    if META.exists():
        old = json.loads(META.read_text(encoding="utf-8")).get("beatmaps", {})
    hashes = checksums()
    todo = []
    for md5 in hashes:
        path = OUT / (md5 + ".osu")
        if path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            old[md5] = {**old.get(md5, {}), "status": "verified", "md5": md5}
        else:
            todo.append(md5)
    save_metadata(old)
    print("unique Standard MD5:", len(hashes), "files to fetch:", len(todo))
    if not todo:
        return

    token = oauth()
    for index, md5 in enumerate(todo, 1):
        try:
            beatmap = lookup(md5, token)
            if not beatmap:
                old[md5] = {"status": "not_found"}
                print("NOT FOUND", md5)
                save_metadata(old)
                continue

            osz = get_osz(int(beatmap["beatmapset_id"]), token)
            match = exact_entry(osz, md5)
            if not match:
                old[md5] = {
                    "status": "checksum_mismatch",
                    "beatmap_id": beatmap.get("id"),
                    "beatmapset_id": beatmap.get("beatmapset_id")
                }
                print("HASH MISMATCH", md5)
                save_metadata(old)
                continue

            name, raw = match
            (OUT / (md5 + ".osu")).write_bytes(raw)
            old[md5] = {
                "status": "verified", "md5": hashlib.md5(raw).hexdigest(),
                "archive_entry": name, "beatmap_id": beatmap.get("id"),
                "beatmapset_id": beatmap.get("beatmapset_id"),
                "mode": beatmap.get("mode"), "version": beatmap.get("version"),
                "bpm": beatmap.get("bpm"), "cs": beatmap.get("cs"),
                "ar": beatmap.get("ar"), "od": beatmap.get("accuracy")
            }
            print("VERIFIED", md5, name)
        except Exception as exc:
            old[md5] = {"status": "download_error", "error": str(exc)[:1000]}
            print("DOWNLOAD ERROR", md5, str(exc))
        save_metadata(old)
        time.sleep(1.0)

    verified = sum(1 for item in old.values() if item.get("status") == "verified")
    print(json.dumps({
        "total_standard_md5": len(hashes),
        "verified_total": verified,
        "unverified_total": len(hashes) - verified
    }))


if __name__ == "__main__":
    main()
