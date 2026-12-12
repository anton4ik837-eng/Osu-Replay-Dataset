#!/usr/bin/env python3
"""Collect osu! replays only from players who explicitly opted in.

The consent registry and collector state are local/private files and must never
be committed. Discovery is dry-run by default; pass --download to save .osr files.
"""
import argparse
import email.utils
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def read_json(path):
    path = Path(path)
    try:
        from compact_io import read_json as _read_json
        return _read_json(path)
    except Exception:
        training = Path(__file__).resolve().parents[1] / "training"
        if str(training) not in sys.path:
            sys.path.insert(0, str(training))
        try:
            from compact_io import read_json as _read_json
            return _read_json(path)
        except Exception:
            return json.loads(path.read_text(encoding="utf-8"))

API = "https://osu.ppy.sh/api/v2"
TOKEN_URL = "https://osu.ppy.sh/oauth/token"
MODES = {"osu": ("standard", "std_", 0), "mania": ("mania", "mania_", 3)}


def request(url, token=None, data=None, binary=False, api_version=None):
    body = json.dumps(data).encode() if data is not None else None
    headers = {
        "Accept": "application/octet-stream" if binary else "application/json",
        # Cloudflare Browser Integrity checks can reject urllib's default
        # Python signature. Identify this server-side collector explicitly.
        "User-Agent": "OsuReplayDatasetCollector/1.0 (+https://github.com/anton4ik837-eng/Osu-Replay-Dataset)",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    if api_version:
        headers["x-api-version"] = str(api_version)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers,
                                 method="POST" if body is not None else "GET")
    server_attempt = 0
    rate_limit_attempt = 0
    network_attempt = 0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                return response.read() if binary else json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # A score can retain has_replay=true after its replay becomes unavailable.
            # Let the download loop classify 404 as unavailable and continue.
            if exc.code == 404:
                raise
            if exc.code == 429:
                # Keep the collector alive: honor Retry-After, then use bounded
                # exponential backoff if osu! does not provide a usable value.
                retry_after = exc.headers.get("Retry-After")
                wait = None
                if retry_after:
                    try:
                        wait = float(retry_after)
                    except ValueError:
                        try:
                            wait = email.utils.parsedate_to_datetime(retry_after).timestamp() - time.time()
                        except (TypeError, ValueError, OverflowError):
                            wait = None
                if wait is None:
                    wait = min(900.0, 30.0 * (2 ** min(rate_limit_attempt, 5)))
                wait = max(1.0, min(900.0, wait))
                rate_limit_attempt += 1
                print(
                    f"RATE_LIMIT_WAIT: osu! HTTP 429; пауза {wait:.0f} сек. "
                    f"(повтор №{rate_limit_attempt})",
                    flush=True,
                )
                time.sleep(wait)
                continue
            if exc.code not in (500, 502, 503, 504) or server_attempt >= 3:
                # Surface safe upstream diagnostics in Actions logs. Never print
                # request headers or credentials; redact the bearer token from body.
                raw_error = exc.read(1200).decode("utf-8", errors="replace")
                if token:
                    raw_error = raw_error.replace(token, "[REDACTED]")
                server = exc.headers.get("Server", "unknown")
                ray_id = exc.headers.get("CF-Ray", "unavailable")
                request_id = exc.headers.get("X-Request-Id", "unavailable")
                detail = " ".join(raw_error.split())[:700]
                raise RuntimeError(
                    f"HTTP {exc.code} {exc.reason}; server={server}; "
                    f"cf_ray={ray_id}; request_id={request_id}; "
                    f"response={detail or '[empty]'}"
                ) from None
            retry_after = exc.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else 2 ** server_attempt
            except ValueError:
                wait = 2 ** server_attempt
            server_attempt += 1
            time.sleep(min(60.0, max(1.0, wait)))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if network_attempt >= 5:
                raise RuntimeError(f"Network error after retries: {exc}") from exc
            wait = min(60.0, 2 ** network_attempt)
            network_attempt += 1
            print(f"NETWORK_RETRY: {exc}; пауза {wait:.0f} сек. (повтор №{network_attempt})", flush=True)
            time.sleep(wait)


def get_token(client_id, client_secret):
    result = request(TOKEN_URL, data={
        "client_id": int(client_id), "client_secret": client_secret,
        "grant_type": "client_credentials", "scope": "public",
    })
    token = result.get("access_token")
    if not token:
        raise RuntimeError("osu! OAuth did not return an access token")
    return token


def load_consent(path):
    data = read_json(path)
    users = data.get("players", [])
    result = []
    for row in users:
        uid = row.get("user_id")
        if not isinstance(uid, int) or uid <= 0:
            continue
        if (row.get("consent") is not True or not row.get("consent_date")
                or row.get("consent_scope") != "replay_download_private_storage_and_ml_training"
                or row.get("consent_withdrawn") is True):
            continue
        modes = [m for m in row.get("modes", ["osu", "mania"]) if m in MODES]
        if modes:
            result.append({"user_id": uid, "modes": modes})
    return result


def get_scores(user_id, mode, score_type, token, limit, offset=0):
    params = urllib.parse.urlencode({
        "mode": mode, "limit": limit, "offset": offset, "legacy_only": 0,
        "include_fails": 1 if score_type == "recent" else 0,
    })
    url = f"{API}/users/{user_id}/scores/{score_type}?{params}"
    # Version 0 returns the legacy `replay` field; 20220705+ returns `has_replay`.
    return request(url, token=token, api_version="20220705")


def safe_download(score_id, mode, token, legacy_score_id=None):
    # Stable scores expose a separate legacy_score_id. The ruleset-qualified
    # endpoint must receive that ID; lazer scores use their regular score ID.
    # See the osu! API v2 Score schema for the legacy_score_id distinction.
    if legacy_score_id:
        url = f"{API}/scores/{mode}/{urllib.parse.quote(str(legacy_score_id), safe='')}/download"
    else:
        url = f"{API}/scores/{urllib.parse.quote(str(score_id), safe='')}/download"
    return request(url, token=token, binary=True)


def replay_filename(prefix, digest):
    """Use the repository's established 32-hex replay ID format."""
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Replay digest must be a full SHA-256 hex string")
    return f"{prefix}{digest[:32]}.osr"


def scan_existing_replay_hashes(root=Path("replays")):
    """Hash replay contents, independent of filenames, to catch cross-ingestion duplicates."""
    hashes = set()
    if not root.exists():
        return hashes
    for path in root.rglob("*.osr"):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise RuntimeError(f"Cannot inspect existing replay {path}: {exc}") from exc
        hashes.add(digest.hexdigest())
    return hashes



def commit_and_push_replays(paths, score_ids=()):
    """Commit only collector-created replay files and push the commit to origin/main."""
    clean_paths = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("replays",):
            raise RuntimeError(f"Refusing to publish a path outside replays/: {raw_path}")
        if path.suffix.lower() == ".osr" and path.is_file():
            clean_paths.append(path.as_posix())
    clean_paths = sorted(set(clean_paths))
    # Persist score IDs even when the replay bytes are already in the dataset.
    # This prevents old score listings from being downloaded again after a
    # collector state reset or on another collector instance.
    blacklist_path = Path("metadata/replay_score_blacklist.json")
    blacklist_path.parent.mkdir(parents=True, exist_ok=True)
    if blacklist_path.exists():
        try:
            blacklist_data = read_json(blacklist_path)
        except (OSError, json.JSONDecodeError):
            raise RuntimeError("Replay score blacklist is invalid; refusing collection.")
    else:
        blacklist_data = {"schema_version": 1, "score_ids": []}
    known_ids = {str(value) for value in blacklist_data.get("score_ids", []) if str(value)}
    new_ids = {str(value) for value in score_ids if str(value)} - known_ids
    blacklist_changed = bool(new_ids)
    known_ids.update(new_ids)
    blacklist_data = {"schema_version": 1, "score_ids": sorted(known_ids, key=lambda value: (len(value), value))}
    temp_blacklist = blacklist_path.with_suffix(".json.tmp")
    temp_blacklist.write_text(json.dumps(blacklist_data, indent=2) + "\n", encoding="utf-8")
    temp_blacklist.replace(blacklist_path)
    if not clean_paths and not blacklist_changed:
        print("GIT_PUSH: no new replay files or score IDs to publish", flush=True)
        return

    def git(*args):
        result = subprocess.run(["git", *args], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Git {' '.join(args)} failed: {result.stdout.strip()}")
        return result

    git("rev-parse", "--show-toplevel")
    branch = git("branch", "--show-current").stdout.strip()
    if branch != "main":
        raise RuntimeError(f"Refusing to publish from branch '{branch}'; switch to main first.")
    git("add", "--", *clean_paths, blacklist_path.as_posix())
    staged = git("diff", "--cached", "--name-only").stdout.splitlines()
    allowed = set(clean_paths) | {blacklist_path.as_posix()}
    unexpected = [p for p in staged if p not in allowed]
    if unexpected:
        git("reset", "--", *clean_paths, blacklist_path.as_posix())
        raise RuntimeError("Refusing to commit because unrelated files are already staged.")
    if not staged:
        print("GIT_PUSH: replay files are already committed", flush=True)
        return
    git("-c", "user.name=anton4ik837-eng", "-c", "user.email=278468595+anton4ik837-eng@users.noreply.github.com", "commit", "-m", f"Add {len(staged)} collected replay(s)")
    print(f"GIT_PUSH: committed {len(staged)} replay file(s); pushing origin/main", flush=True)
    git("push", "origin", "HEAD:main")
    print("GIT_PUSH: origin/main updated successfully", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--consent-file", type=Path,
                    default=Path("metadata/consented_players.local.json"))
    ap.add_argument("--state-file", type=Path,
                    default=Path("metadata/replay_collector_state.local.json"))
    ap.add_argument("--consent-url", default=os.environ.get("REPLAY_CONSENT_URL", "").strip(),
                    help="Protected server endpoint returning the active consent registry")
    ap.add_argument("--consent-token", default=os.environ.get("REPLAY_CONSENT_TOKEN", "").strip(),
                    help="Bearer token for protected collector endpoints")
    ap.add_argument("--files-url", default=os.environ.get("REPLAY_FILES_URL", "").strip(),
                    help="Protected endpoint for registering downloaded files")
    ap.add_argument("--manifest-file", type=Path,
                    default=Path("metadata/replay_collector_manifest.local.json"))
    ap.add_argument("--limit", type=int, default=30,
                    help="scores to inspect per player and mode (1-100)")
    ap.add_argument("--types", nargs="+", choices=["best", "recent"],
                    default=["best", "recent"])
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--download", action="store_true",
                    help="actually download replay files; otherwise discovery-only")
    ap.add_argument("--target-new", "--max-downloads", dest="target_new", type=int, default=30,
                    help="stop after saving this many new unique replays")
    ap.add_argument("--queue-file", type=Path, default=Path("metadata/replay_download_queue.json"))
    ap.add_argument("--queue-target", type=int, default=120)
    ap.add_argument("--queue-refill-threshold", type=int, default=30)
    ap.add_argument("--skip-git-push", action="store_true",
                    help="do not commit/push replay files from inside the collector (caller handles publishing)")
    args = ap.parse_args()

    if not args.files_url and args.consent_url.endswith("/api/internal/replay-consents"):
        args.files_url = args.consent_url[:-len("/api/internal/replay-consents")] + "/api/internal/replay-files"

    if (not 1 <= args.limit <= 100 or args.target_new < 1
            or args.queue_target < 1 or args.queue_refill_threshold < 0
            or args.queue_refill_threshold > args.queue_target):
        raise SystemExit("Invalid collector or queue limits")
    if args.files_url and not args.consent_token:
        raise SystemExit("Set REPLAY_CONSENT_TOKEN when REPLAY_FILES_URL is configured.")
    print("STAGE: fetching consent registry", flush=True)
    if args.consent_url:
        if not args.consent_token:
            raise SystemExit("Set REPLAY_CONSENT_TOKEN for the protected consent endpoint.")
        consent_data = request(args.consent_url, token=args.consent_token)
        print("STAGE: consent registry received", flush=True)
        consent_path = args.consent_file
        consent_path.parent.mkdir(parents=True, exist_ok=True)
        consent_path.write_text(json.dumps(consent_data, indent=2) + "\n", encoding="utf-8")
    else:
        if not args.consent_file.exists():
            raise SystemExit(
                f"Consent file not found: {args.consent_file}. Copy the example template, "
                "record explicit opt-in, and keep the local file out of Git."
            )
    client_id = os.environ.get("OSU_CLIENT_ID", "").strip()
    client_secret = os.environ.get("OSU_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise SystemExit("Set OSU_CLIENT_ID and OSU_CLIENT_SECRET as environment variables.")

    players = load_consent(args.consent_file)
    print(f"STAGE: active consented players={len(players)}", flush=True)
    if args.files_url and players and args.manifest_file.exists():
        # Retry registrations left pending by an interrupted run. The Worker
        # operation is idempotent because records are keyed by replay path.
        try:
            previous_manifest = read_json(args.manifest_file)
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Replay manifest is invalid; inspect it before continuing.")
        active_ids = {player["user_id"] for player in players}
        pending = [
            item for item in previous_manifest.get("files", [])
            if item.get("registered") is not True
            and item.get("user_id") in active_ids
            and item.get("path") and (item.get("sha") or item.get("sha256"))
        ]
        for item in pending:
            response = request(args.files_url, token=args.consent_token, data={
                "files": [{
                    "user_id": item["user_id"], "path": item["path"],
                    "sha": item.get("sha") or item.get("sha256"),
                }]
            })
            if response.get("skipped", 0) or response.get("registered", 0) != 1:
                raise SystemExit("Worker did not confirm a pending replay registration.")
            item["registered"] = True
        if pending:
            temp_path = args.manifest_file.with_suffix(args.manifest_file.suffix + ".tmp")
            temp_path.write_text(json.dumps(previous_manifest, indent=2) + "\n", encoding="utf-8")
            temp_path.replace(args.manifest_file)
            print(f"STAGE: previous file registrations reconciled={len(pending)}", flush=True)
    if not players:
        # The registry was fetched successfully and contains no active opt-ins.
        # Write an empty manifest and exit successfully so the daemon can
        # reconcile locally owned files after consent withdrawal.
        args.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_file.write_text(
            json.dumps({"schema_version": 1, "files": []}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("No active consented players; collection skipped.", flush=True)
        return
    state = {}
    if args.state_file.exists():
        try:
            state = read_json(args.state_file)
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Collector state is invalid; inspect it before continuing.")
    state_seen_scores = set(str(x) for x in state.get("seen_score_ids", []))
    repository_blacklist = set()
    blacklist_path = Path("metadata/replay_score_blacklist.json")
    if blacklist_path.exists():
        try:
            blacklist_data = read_json(blacklist_path)
            repository_blacklist = {str(x) for x in blacklist_data.get("score_ids", []) if str(x)}
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Repository replay score blacklist is invalid; inspect it before continuing.")
        print(f"STAGE: repository blacklist score IDs={len(repository_blacklist)}", flush=True)
    else:
        print("STAGE: repository blacklist not found; it will be created on first successful publish", flush=True)
    seen_hashes = set(state.get("sha256", []))
    unavailable_until = {
        str(k): int(v) for k, v in state.get("unavailable_until", {}).items()
    }
    active_ids = {player["user_id"] for player in players}
    manifest_seen_scores = set()
    manifest = []
    if args.manifest_file.exists():
        try:
            saved_manifest = read_json(args.manifest_file)
            manifest = saved_manifest.get("files", [])
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Replay manifest is invalid; inspect it before continuing.")

    # The manifest is a second durable source of processed score IDs. Load it
    # before discovery so already-saved replays are never downloaded again,
    # even if the state file was interrupted or restored from an older backup.
    for item in manifest:
        rel = Path(str(item.get("path", "")))
        sid = str(item.get("score_id", ""))
        if (item.get("user_id") in active_ids and sid and not rel.is_absolute()
                and ".." not in rel.parts and rel.parts[:1] == ("replays",)
                and rel.suffix.lower() == ".osr" and rel.is_file()):
            manifest_seen_scores.add(sid)

    # Only repository blacklist and valid local manifest entries are authoritative
    # processed records. State-only IDs are retried; content hashes below prevent
    # duplicate files if a replay was downloaded locally before an interrupted publish.
    state_only_seen_scores = state_seen_scores - repository_blacklist - manifest_seen_scores
    seen_scores = repository_blacklist | manifest_seen_scores
    # Load durable candidates, retaining only scores covered by current consent.
    queue_data = {"schema_version": 1, "scores": []}
    if args.queue_file.exists():
        try:
            queue_data = read_json(args.queue_file)
        except (OSError, json.JSONDecodeError):
            raise SystemExit("Replay download queue is invalid; refusing collection.")
    queue_by_id = {}
    for item in queue_data.get("scores", []):
        sid = str(item.get("score_id", ""))
        uid, mode = item.get("user_id"), item.get("mode")
        if (sid and isinstance(uid, int) and uid in active_ids and mode in MODES
                and sid not in seen_scores and unavailable_until.get(sid, 0) <= int(time.time())):
            queue_by_id[sid] = (sid, mode, str(item.get("source", "queued")), uid,
                                str(item.get("legacy_score_id") or ""))
    download_queue = list(queue_by_id.values())[:args.queue_target]
    print(f"QUEUE: loaded={len(download_queue)} target={args.queue_target} refill_below={args.queue_refill_threshold}", flush=True)

    print(
        f"STAGE: state-only score IDs eligible for safe recheck={len(state_only_seen_scores)}",
        flush=True,
    )

    def save_state():
        args.state_file.parent.mkdir(parents=True, exist_ok=True)
        temp_state = args.state_file.with_suffix(args.state_file.suffix + ".tmp")
        temp_state.write_text(json.dumps({
            "schema_version": 2,
            "seen_score_ids": sorted(seen_scores),
            "sha256": sorted(seen_hashes),
            "unavailable_until": unavailable_until,
        }, indent=2) + "\n", encoding="utf-8")
        temp_state.replace(args.state_file)

    # Persist the manifest-derived IDs immediately before requesting more scores.
    save_state()

    # Rebuild the content index from every local .osr file. This catches
    # duplicates uploaded by the app under sequential filenames as well.
    existing_hashes = scan_existing_replay_hashes()
    seen_hashes.update(existing_hashes)
    print(f"STAGE: existing replay content hashes={len(existing_hashes)}", flush=True)
    print("STAGE: requesting osu! API token", flush=True)
    token = get_token(client_id, client_secret)
    print("STAGE: osu! API token acquired", flush=True)

    candidates, errors = [], 0
    discovery_stats = {
        "api_score_rows": 0,
        "missing_score_id": 0,
        "has_replay_false": 0,
        "already_seen": 0,
        "temporarily_unavailable": 0,
        "eligible_before_dedup": 0,
        "already_seen_state": 0,
        "already_seen_blacklist": 0,
        "already_seen_manifest": 0,
        "already_seen_multiple_sources": 0,
        "state_only_recheck_candidates": 0,
    }
    total_queries = sum(len(player["modes"]) * len(args.types) for player in players)
    query_number = 0
    should_refill = len(download_queue) < args.queue_refill_threshold
    if should_refill:
        print(f"QUEUE_REFILL: current={len(download_queue)} threshold={args.queue_refill_threshold}", flush=True)
    else:
        print(f"QUEUE_READY: skipping osu! discovery; {len(download_queue)} score(s) buffered", flush=True)
    for player in (players if should_refill else []):
        for mode in player["modes"]:
            for score_type in args.types:
                query_number += 1
                print(
                    f"DISCOVERY {query_number}/{total_queries}: "
                    f"user_id={player['user_id']} mode={mode} type={score_type}",
                    flush=True,
                )
                offset = 0
                while True:
                    try:
                        scores = get_scores(player["user_id"], mode, score_type, token, args.limit, offset)
                        page = scores if isinstance(scores, list) else []
                        print(f"DISCOVERY_PAGE {query_number}/{total_queries}: user_id={player['user_id']} mode={mode} type={score_type} offset={offset} scores={len(page)}", flush=True)
                        time.sleep(max(0.5, args.delay))
                    except urllib.error.HTTPError as exc:
                        print(f"API_ERROR user_id={player['user_id']} mode={mode} type={score_type} HTTP={exc.code}", flush=True)
                        errors += 1
                        if exc.code in (401, 403):
                            print("AUTH_STOP: osu! API access denied; следующий цикл повторит проверку.", flush=True)
                        break
                    for score in page:
                        discovery_stats["api_score_rows"] += 1
                        sid = str(score.get("id", ""))
                        legacy_sid = str(score.get("legacy_score_id") or "")
                        if not sid:
                            discovery_stats["missing_score_id"] += 1
                            continue
                        if not score.get("has_replay", False):
                            discovery_stats["has_replay_false"] += 1
                            continue
                        if sid in seen_scores:
                            discovery_stats["already_seen"] += 1
                            sources = sum((
                                sid in state_seen_scores,
                                sid in repository_blacklist,
                                sid in manifest_seen_scores,
                            ))
                            if sid in state_seen_scores:
                                discovery_stats["already_seen_state"] += 1
                            if sid in state_only_seen_scores:
                                discovery_stats["already_seen_state_only"] += 1
                            if sid in repository_blacklist:
                                discovery_stats["already_seen_blacklist"] += 1
                            if sid in manifest_seen_scores:
                                discovery_stats["already_seen_manifest"] += 1
                            if sources > 1:
                                discovery_stats["already_seen_multiple_sources"] += 1
                            continue
                        if unavailable_until.get(sid, 0) > int(time.time()):
                            discovery_stats["temporarily_unavailable"] += 1
                            continue
                        discovery_stats["eligible_before_dedup"] += 1
                        if sid in state_only_seen_scores:
                            discovery_stats["state_only_recheck_candidates"] += 1
                        candidates.append((sid, mode, score_type, player["user_id"], legacy_sid))
                    if len(page) < args.limit:
                        break
                    offset += len(page)

    print(f"STAGE: discovery complete raw_candidates={len(candidates)}", flush=True)
    print("DISCOVERY_FILTER_STATS " + json.dumps(discovery_stats, sort_keys=True), flush=True)
    unique = {item[0]: item for item in download_queue}
    for item in candidates:
        if item[0] not in seen_scores:
            unique.setdefault(item[0], item)
    candidates = list(unique.values())[:args.queue_target]
    args.queue_file.parent.mkdir(parents=True, exist_ok=True)
    def persist_queue(items):
        args.queue_file.write_text(json.dumps({
            "schema_version": 1, "target_size": args.queue_target,
            "scores": [{"score_id": sid, "mode": mode, "source": source,
                        "user_id": uid, "legacy_score_id": legacy}
                       for sid, mode, source, uid, legacy in items],
        }, indent=2) + "\n", encoding="utf-8")
    persist_queue(candidates)
    print(f"QUEUE: stored={len(candidates)} newly_discovered={max(0, len(candidates)-len(queue_by_id))}", flush=True)
    print(json.dumps({
        "consented_players": len(players), "candidate_scores": len(candidates),
        "download_mode": args.download, "target_new": args.target_new,
        "api_errors": errors,
        "discovery_filter_stats": discovery_stats,
    }, indent=2))

    if not args.download:
        for sid, mode, source, user_id, legacy_sid in candidates[:50]:
            print(f"CANDIDATE score={sid} mode={mode} source={source}")
        print("Dry run only. Re-run with --download after reviewing the candidate count.")
        return

    downloaded = download_attempts = duplicates = unavailable = failures = 0
    newly_downloaded_paths = []
    duplicate_score_ids = []
    def save_manifest():
        args.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        temp_path = args.manifest_file.with_suffix(args.manifest_file.suffix + ".tmp")
        temp_path.write_text(
            json.dumps({"schema_version": 1, "files": manifest}, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(args.manifest_file)
    queue_remaining = []
    for candidate_index, (sid, mode, source, user_id, legacy_sid) in enumerate(candidates):
        if downloaded >= args.target_new:
            print(f"TARGET_REACHED: new_replays={downloaded} target={args.target_new}", flush=True)
            queue_remaining.extend(candidates[candidate_index:])
            break
        folder, prefix, mode_byte = MODES[mode]
        try:
            download_attempts += 1
            print(f"DOWNLOAD_START {download_attempts} score={sid} legacy_score_id={legacy_sid or '-'} mode={mode} user_id={user_id}", flush=True)
            payload = safe_download(sid, mode, token, legacy_score_id=legacy_sid or None)
            if len(payload) < 16 or payload[0] != mode_byte:
                raise ValueError("Downloaded file is empty, truncated, or has wrong mode byte")
            digest = hashlib.sha256(payload).hexdigest()
            seen_scores.add(sid)
            # Save the score ID immediately, including content duplicates. This
            # prevents the same score from being downloaded again next cycle.
            save_state()
            if digest in seen_hashes:
                duplicates += 1
                duplicate_score_ids.append(sid)
                time.sleep(max(0.5, args.delay))
                continue
            directory = Path("replays") / folder
            directory.mkdir(parents=True, exist_ok=True)
            # Content-addressed names match the parallel ingestion service and
            # avoid sequential ID races between independent collectors.
            destination = directory / replay_filename(prefix, digest)
            if destination.exists():
                existing_digest = hashlib.sha256(destination.read_bytes()).hexdigest()
                if existing_digest != digest:
                    raise RuntimeError(
                        f"SHA filename collision with different content; refusing to overwrite: {destination}"
                    )
                duplicates += 1
                duplicate_score_ids.append(sid)
                seen_hashes.add(digest)
                save_state()
                time.sleep(max(0.5, args.delay))
                continue
            # Exclusive creation is a final guard against a concurrent writer.
            with destination.open("xb") as stream:
                stream.write(payload)
            seen_hashes.add(digest)
            downloaded += 1
            newly_downloaded_paths.append(destination.as_posix())
            file_record = {
                "user_id": user_id, "score_id": sid,
                "path": str(destination).replace("\\", "/"),
                "sha": digest, "sha256": digest,
            }
            manifest.append(file_record)
            save_manifest()
            print(f"DOWNLOADED {destination.name} bytes={len(payload)} sha256={digest[:12]}", flush=True)
            if args.files_url:
                # Register immediately so an interruption cannot leave an
                # untracked consented contribution in the private dataset.
                registration = request(args.files_url, token=args.consent_token, data={
                    "files": [{"user_id": user_id, "path": file_record["path"], "sha": digest}]
                })
                if registration.get("skipped", 0) or registration.get("registered", 0) != 1:
                    raise RuntimeError("Worker did not confirm this replay registration; stopping collection.")
                file_record["registered"] = True
                save_manifest()
                print(f"REGISTERED score={sid} sha256={digest[:12]}", flush=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                unavailable += 1
                unavailable_until[sid] = int(time.time()) + 86400
                save_state()
                detail = exc.read(500).decode("utf-8", errors="replace")
                print(f"REPLAY_404 score={sid} mode={mode} response={' '.join(detail.split())[:300]}", flush=True)
            else:
                failures += 1
                queue_remaining.append((sid, mode, source, user_id, legacy_sid))
                print(f"DOWNLOAD_ERROR score={sid} HTTP={exc.code}")
                if exc.code == 429:
                    # request() normally retries 429 internally; keep this
                    # defensive path non-fatal if an upstream wrapper raises it.
                    print("RATE_LIMIT_DEFER: score will be retried on the next pass.", flush=True)
        except (OSError, ValueError) as exc:
            failures += 1
            queue_remaining.append((sid, mode, source, user_id, legacy_sid))
            print(f"DOWNLOAD_ERROR score={sid} reason={exc}")
        time.sleep(max(0.5, args.delay))

    args.manifest_file.parent.mkdir(parents=True, exist_ok=True)
    persist_queue(queue_remaining)
    print(f"QUEUE: remaining={len(queue_remaining)} after this run", flush=True)
    args.manifest_file.write_text(json.dumps({"schema_version": 1, "files": manifest}, indent=2) + "\n", encoding="utf-8")
    save_state()
    # Publish every locally saved replay owned by this collector and still
    # covered by an active opt-in, not only files downloaded in this run.
    # This also flushes a previous batch when osu! returns HTTP 429 before
    # the current run downloads anything new.
    active_ids = {player["user_id"] for player in players}
    publishable_paths = []
    for item in manifest:
        if item.get("user_id") not in active_ids:
            continue
        raw_path = item.get("path", "")
        expected_sha = item.get("sha") or item.get("sha256")
        path = Path(raw_path)
        if (not expected_sha or path.is_absolute() or ".." in path.parts
                or path.parts[:1] != ("replays",) or path.suffix.lower() != ".osr"
                or not path.is_file()):
            continue
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            print(f"PUBLISH_SKIP: manifest hash mismatch for {path}", flush=True)
            continue
        publishable_paths.append(path.as_posix())
    if args.skip_git_push:
        print(f"PUBLISH_SKIP_GIT_PUSH: local files ready={len(set(publishable_paths))} duplicates={len(set(duplicate_score_ids))}", flush=True)
    elif publishable_paths:
        print(f"PUBLISH_BATCH: flushing {len(set(publishable_paths))} consented replay file(s)", flush=True)
        publishable_set = set(publishable_paths)
        publishable_score_ids = [
            str(item.get("score_id")) for item in manifest
            if item.get("user_id") in active_ids
            and str(item.get("path", "")).replace("\\", "/") in publishable_set
            and item.get("score_id")
        ]
        commit_and_push_replays(publishable_paths, [*publishable_score_ids, *duplicate_score_ids])
    elif duplicate_score_ids:
        print(f"PUBLISH_BLACKLIST: recording {len(set(duplicate_score_ids))} duplicate score ID(s)", flush=True)
        commit_and_push_replays([], duplicate_score_ids)
    else:
        print("PUBLISH_BATCH: no locally saved consented replay files to publish", flush=True)
    print(json.dumps({
        "download_attempts": download_attempts, "downloaded": downloaded, "target_new": args.target_new, "target_reached": downloaded >= args.target_new, "duplicates": duplicates,
        "replay_unavailable": unavailable, "failures": failures,
        "state_file": str(args.state_file),
    }, indent=2))


if __name__ == "__main__":
    main()

# One-shot live collection trigger marker; no runtime behavior change.
