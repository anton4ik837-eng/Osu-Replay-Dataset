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
    req = urllib.request.Request(url, data=data, headers=headers or {})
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
        result = json_get(url, headers={"Authorization": "Bearer " + token, "Accept": "application/json"})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return result if result.get("beatmapset_id") else None


def get_osz(set_id, token):
    candidates = [
        ("https://osu.ppy.sh/beatmapsets/%s/download" % set_id,
         {"Authorization": "Bearer " + token, "Accept": "application/octet-stream"}),
        ("https://catboy.best/d/%s" % set_id, {"Accept": "application/octet-stream"}),
        ("https://beatconnect.io/b/%s" % set_id, {"Accept": "application/octet-stream"}),
    ]
    errors = []
    for url, headers in candidates:
        try:
            raw = get(url, headers=headers)
            if raw[:2] == b"PK":
                return raw
            errors.append(url + ": not a ZIP")
        except Exception as exc:
            errors.append(url + ": " + str(exc))
    raise RuntimeError("; ".join(errors))


def exact_entry(osz, md5):
    with zipfile.ZipFile(BytesIO(osz)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".osu"):
                raw = archive.read(name)
                if hashlib.md5(raw).hexdigest() == md5:
                    return name, raw
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    META.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if META.exists():
        old = json.loads(META.read_text(encoding="utf-8")).get("beatmaps", {})
    todo = [h for h in checksums() if not (OUT / (h + ".osu")).is_file()]
    print("unique Standard MD5:", len(checksums()), "files to fetch:", len(todo))
    if not todo:
        return
    token = oauth()
    saved = missing = 0
    for md5 in todo:
        beatmap = lookup(md5, token)
        if not beatmap:
            old[md5] = {"status": "not_found"}
            missing += 1
            continue
        osz = get_osz(int(beatmap["beatmapset_id"]), token)
        match = exact_entry(osz, md5)
        if not match:
            old[md5] = {"status": "checksum_mismatch", "beatmap_id": beatmap.get("id")}
            missing += 1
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
        saved += 1
        print("VERIFIED", md5, name)
        time.sleep(0.25)
    META.write_text(json.dumps({
        "schema_version": 1, "lookup_key": "replay_beatmap_md5",
        "verified_files": saved, "not_found_or_unverified": missing,
        "beatmaps": old
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved_exact": saved, "not_found_or_unverified": missing}))


if __name__ == "__main__":
    main()
