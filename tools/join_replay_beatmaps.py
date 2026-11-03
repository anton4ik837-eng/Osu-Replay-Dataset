#!/usr/bin/env python3
"""Join privacy-minimised replay events to the exact .osu difficulty via replay MD5.

Downloads public .osz archives temporarily, verifies the raw .osu bytes against the
checksum embedded in the .osr, and commits only parsed numeric beatmap data.
No player-identifying replay fields or copyrighted audio/maps are stored.
"""
import argparse
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

API = "https://osu.ppy.sh/api/v2"
APP_BEATMAP_PROXY = "https://osu-daily-tracker-oauth.anton4ik837.workers.dev/api/me/beatmapset-by-checksum"
DOWNLOADS = (
    lambda set_id: (f"https://osu.ppy.sh/beatmapsets/{set_id}/download", True),
    lambda set_id: (f"https://catboy.best/d/{set_id}", False),
    lambda set_id: (f"https://beatconnect.io/b/{set_id}", False),
)


def request(url, headers=None, data=None, timeout=45, retries=None):
    if retries is None:
        try:
            retries = max(0, min(6, int(os.environ.get("OSU_HTTP_RETRIES", "4"))))
        except ValueError:
            retries = 4
    request_headers = dict(headers or {})
    last_error = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=request_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            last_error = error
            # Retry only transient upstream throttling/outages. Authentication
            # failures are configuration errors and should fail immediately.
            if error.code not in (429, 500, 502, 503, 504) or attempt >= retries:
                raise
            retry_after = error.headers.get("Retry-After")
            try:
                wait = min(90.0, max(2.0, float(retry_after))) if retry_after else min(60.0, 3.0 * (2 ** attempt))
            except (TypeError, ValueError):
                wait = min(60.0, 3.0 * (2 ** attempt))
            print(f"RETRY_HTTP: {error.code}; waiting {wait:.0f}s ({attempt + 1}/{retries})", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
            if attempt >= retries:
                raise
            wait = min(60.0, 3.0 * (2 ** attempt))
            print(f"RETRY_NETWORK: waiting {wait:.0f}s ({attempt + 1}/{retries}): {error}", flush=True)
            time.sleep(wait)
    raise last_error or RuntimeError("request failed without a response")


def oauth_token(client_id, client_secret):
    body = urllib.parse.urlencode({
        "client_id": client_id, "client_secret": client_secret,
        "grant_type": "client_credentials", "scope": "public",
    }).encode()
    raw, _ = request("https://osu.ppy.sh/oauth/token", {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }, body)
    token = json.loads(raw).get("access_token")
    if not token:
        raise RuntimeError("osu! OAuth returned no access token")
    return token


def lookup(checksum, token):
    url = API + "/beatmaps/lookup?" + urllib.parse.urlencode({"checksum": checksum})
    try:
        raw, _ = request(url, {"Authorization": "Bearer " + token, "Accept": "application/json"})
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    return json.loads(raw)


def download_osz(set_id, token):
    errors = []
    for make in DOWNLOADS:
        url, authenticated = make(set_id)
        headers = {"User-Agent": "OsuReplayDataset/1.0", "Accept": "application/octet-stream"}
        if authenticated:
            headers["Authorization"] = "Bearer " + token
        try:
            raw, _ = request(url, headers)
            if raw[:2] == b"PK":
                return raw
            errors.append(url.split("/")[2] + ": response was not ZIP")
        except Exception as error:
            errors.append(url.split("/")[2] + ": " + str(error)[:160])
    raise RuntimeError("could not download beatmapset archive: " + "; ".join(errors))


def parse_osu(raw, filename):
    text = raw.decode("utf-8-sig")
    sections = {}
    current = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, [])
        elif current and line and not line.startswith("//"):
            sections[current].append(line)

    def key_values(section):
        result = {}
        for line in sections.get(section, []):
            if ":" in line:
                key, value = line.split(":", 1)
                result[key.strip()] = value.strip()
        return result

    general = key_values("General")
    metadata = key_values("Metadata")
    difficulty = key_values("Difficulty")
    mode = int(general.get("Mode", "0") or 0)
    if mode not in (0, 3):
        raise ValueError("unsupported beatmap mode " + str(mode))
    slider_multiplier = float(difficulty.get("SliderMultiplier", "1.4") or 1.4)
    keys = int(float(difficulty.get("CircleSize", "4") or 4)) if mode == 3 else 0

    timing = []
    for line in sections.get("TimingPoints", []):
        p = line.split(",")
        if len(p) < 2:
            continue
        try:
            at, beat = float(p[0]), float(p[1])
            uninherited = int(p[6]) if len(p) > 6 else 1
            if beat > 0 and uninherited:
                timing.append((at, beat, 1.0))
            elif beat < 0:
                timing.append((at, None, max(0.1, min(10.0, -100.0 / beat))))
        except (ValueError, IndexError):
            continue
    timing.sort(key=lambda item: item[0])

    def timing_at(at):
        beat, sv = 500.0, 1.0
        for point_at, point_beat, point_sv in timing:
            if point_at > at:
                break
            if point_beat is not None:
                beat = point_beat
                sv = 1.0
            else:
                sv = point_sv
        return beat, sv

    objects = []
    for line in sections.get("HitObjects", []):
        p = line.split(",")
        if len(p) < 5:
            continue
        try:
            x, y, at, kind = int(p[0]), int(p[1]), int(p[2]), int(p[3])
            item = {"time": at, "x": x, "y": y}
            if mode == 3 and kind & 128:
                item["type"] = "hold"
                item["end_time"] = int((p[5] or str(at)).split(":")[0])
            elif kind & 1:
                item["type"] = "circle"
                item["end_time"] = at
            elif kind & 2:
                if len(p) < 8:
                    continue
                repeats = max(1, int(p[6]))
                pixel_length = max(0.0, float(p[7]))
                beat, sv = timing_at(at)
                span_ms = pixel_length * beat / max(1e-6, slider_multiplier * 100.0 * sv)
                item.update({
                    "type": "slider", "repeats": repeats,
                    "pixel_length": pixel_length,
                    "end_time": round(at + span_ms * repeats, 3),
                })
            elif kind & 8:
                if len(p) < 6:
                    continue
                item["type"] = "spinner"
                item["end_time"] = int(p[5])
            else:
                continue
            if mode == 3 and keys:
                item["column"] = min(keys - 1, max(0, int(x * keys / 512)))
            objects.append(item)
        except (ValueError, IndexError):
            continue
    objects.sort(key=lambda item: item["time"])
    if not objects:
        raise ValueError("no supported hit objects")
    return {
        "schema_version": 1,
        "beatmap_md5": hashlib.md5(raw).hexdigest(),
        "filename": Path(filename).name,
        "mode": "standard" if mode == 0 else "mania",
        "beatmap_id": int(metadata.get("BeatmapID", "0") or 0) or None,
        "beatmapset_id": int(metadata.get("BeatmapSetID", "0") or 0) or None,
        "title": metadata.get("Title", ""),
        "artist": metadata.get("Artist", ""),
        "creator": metadata.get("Creator", ""),
        "version": metadata.get("Version", ""),
        "bpm_base": next((round(60000 / p[1], 4) for p in timing if p[1]), None),
        "circle_size": float(difficulty.get("CircleSize", "0") or 0),
        "approach_rate": float(difficulty.get("ApproachRate", "0") or 0),
        "overall_difficulty": float(difficulty.get("OverallDifficulty", "0") or 0),
        "slider_multiplier": slider_multiplier,
        "keys": keys or None,
        "object_count": len(objects),
        "objects": objects,
    }


def download_osz_by_checksum(checksum, token=None):
    if token:
        try:
            beatmap = lookup(checksum, token)
            if beatmap and beatmap.get("beatmapset_id"):
                return download_osz(beatmap["beatmapset_id"], token)
        except Exception as error:
            print("NOTICE: direct osu! download failed; trying Replay Lab proxy:", str(error)[:160])
    url = APP_BEATMAP_PROXY + "?" + urllib.parse.urlencode({"checksum": checksum})
    try:
        raw, _ = request(url, {"Accept": "application/octet-stream", "User-Agent": "OsuReplayDataset/1.0"})
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:240]
        raise RuntimeError(f"app beatmap proxy HTTP {error.code}: {detail}") from error
    if raw[:2] != b"PK":
        raise RuntimeError("app beatmap proxy did not return an .osz archive: " + raw[:240].decode("utf-8", "replace"))
    return raw


def load_local_maps(map_dir):
    if not map_dir or not map_dir.exists():
        return {}
    result = {}
    for path in sorted(map_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".osu":
            raw = path.read_bytes()
            result[hashlib.md5(raw).hexdigest()] = (raw, path.name)
        elif path.is_file() and path.suffix.lower() == ".osz":
            try:
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        if name.lower().endswith(".osu"):
                            raw = archive.read(name)
                            result[hashlib.md5(raw).hexdigest()] = (raw, name)
            except zipfile.BadZipFile:
                print("SKIP invalid archive", path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--map-dir", type=Path, default=None,
                        help="Optional directory containing user-supplied .osu/.osz files.")
    parser.add_argument("--delay", type=float, default=0.25)
    args = parser.parse_args()
    root = args.data_root
    events_dir = root / "processed" / "events"
    output_dir = root / "processed" / "beatmaps"
    output_dir.mkdir(parents=True, exist_ok=True)

    local = load_local_maps(args.map_dir)
    events = sorted(events_dir.glob("*.json"))
    checksums = {}
    for path in events:
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            checksum = str(event.get("beatmap_md5") or "").lower()
            if len(checksum) == 32 and all(c in "0123456789abcdef" for c in checksum):
                checksums.setdefault(checksum, []).append((path, event))
        except (OSError, json.JSONDecodeError):
            continue

    missing = [checksum for checksum in checksums if checksum not in local
               and not (output_dir / (checksum + ".json")).exists()]
    token = None
    client_id = os.environ.get("OSU_CLIENT_ID", "").strip()
    client_secret = os.environ.get("OSU_CLIENT_SECRET", "").strip()
    if missing and client_id and client_secret:
        try:
            token = oauth_token(client_id, client_secret)
        except Exception as error:
            token = None
            print("NOTICE: osu! OAuth authentication failed; falling back to checksum-download proxy:", str(error)[:200])
    elif missing:
        print("NOTICE: osu! OAuth secrets are not configured; will use the same checksum-download proxy as Replay Lab.")

    joined = already = not_found = failed = download_failed = 0
    for checksum, replay_rows in checksums.items():
        output = output_dir / (checksum + ".json")
        if output.exists():
            already += 1
            continue
        source = local.get(checksum)
        if source is None:
            try:
                archive_bytes = download_osz_by_checksum(checksum, token)
                if archive_bytes is None:
                    not_found += 1
                    print("NOT_FOUND", checksum)
                    continue
                with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                    for name in archive.namelist():
                        if not name.lower().endswith(".osu"):
                            continue
                        raw = archive.read(name)
                        if hashlib.md5(raw).hexdigest() == checksum:
                            source = (raw, name)
                            break
                if source is None:
                    raise RuntimeError("downloaded .osz contains no .osu with exact replay MD5")
                time.sleep(max(0.0, args.delay))
            except Exception as error:
                download_failed += 1
                print("DOWNLOAD_FAILED", checksum, str(error)[:240])
                continue
        if source is None:
            not_found += 1
            print("NO_LOCAL_MATCH", checksum)
            continue
        try:
            raw, filename = source
            parsed = parse_osu(raw, filename)
            if parsed["beatmap_md5"] != checksum:
                raise ValueError("checksum changed during parsing")
            parsed["matched_replay_count"] = len(replay_rows)
            parsed["match_method"] = "exact_osr_md5"
            output.write_text(json.dumps(parsed, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            joined += 1
            print("JOINED", checksum, "objects=" + str(parsed["object_count"]), "replays=" + str(len(replay_rows)))
        except Exception as error:
            failed += 1
            print("FAIL_PARSE", checksum, str(error)[:240])

    summary = {"unique_replay_checksums": len(checksums), "joined": joined, "already_present": already,
               "not_found": not_found, "download_failed": download_failed, "parse_failed": failed,
               "local_maps": len(local)}
    print(json.dumps(summary, indent=2))
    if failed:
        print("NOTICE: some beatmaps failed parsing; valid downloaded maps were retained.")


if __name__ == "__main__":
    main()
