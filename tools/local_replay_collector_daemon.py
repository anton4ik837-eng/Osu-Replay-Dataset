#!/usr/bin/env python3
"""Run the consent-only replay collector and publisher on the Android/Termux tablet.

Credentials and collector state stay outside the repository. Only active-consent
collector-owned .osr files are published; this daemon never starts model training.
"""
from __future__ import annotations

import argparse
import getpass
from dataset_writer_lock import dataset_writer_lock
import json
import os
import subprocess
import sys
import time
import uuid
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

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = ROOT / "tools" / "replay_collector.py"
CONFIG_PATH = Path.home() / ".config" / "osu-replay-collector" / "credentials.json"
STATE_DIR = Path.home() / ".local" / "state" / "osu-replay-collector"
DEFAULT_INTERVAL = 30 * 60


def save_config() -> None:
    print("Настройка локального сборщика. Значения не отправляются в чат.")
    client_id = input("OSU_CLIENT_ID: ").strip()
    if not client_id.isdigit():
        raise SystemExit("OSU_CLIENT_ID должен быть числом.")
    client_secret = getpass.getpass("OSU_CLIENT_SECRET (ввод скрыт): ").strip()
    consent_token = getpass.getpass("REPLAY_CONSENT_TOKEN (ввод скрыт): ").strip()
    if not client_secret or not consent_token:
        raise SystemExit("Секреты не могут быть пустыми.")
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = CONFIG_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps({
        "OSU_CLIENT_ID": client_id,
        "OSU_CLIENT_SECRET": client_secret,
        "REPLAY_CONSENT_TOKEN": consent_token,
    }, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(temp, 0o600)
    except OSError:
        pass
    temp.replace(CONFIG_PATH)
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass
    print(f"Секреты сохранены локально: {CONFIG_PATH}")
    print("Не отправляй этот файл и его содержимое никому.")


def load_config() -> dict[str, str]:
    try:
        data = read_json(CONFIG_PATH)
    except FileNotFoundError:
        raise SystemExit("Сначала настрой секреты: python tools/local_replay_collector_daemon.py --configure")
    except (OSError, json.JSONDecodeError):
        raise SystemExit("Файл локальных секретов повреждён. Повтори --configure.")
    required = ("OSU_CLIENT_ID", "OSU_CLIENT_SECRET", "REPLAY_CONSENT_TOKEN")
    config = {key: str(data.get(key, "")).strip() for key in required}
    if not config["OSU_CLIENT_ID"].isdigit() or any(not config[key] for key in required):
        raise SystemExit("В локальном файле секретов не хватает обязательных значений. Повтори --configure.")
    return config


def active_consent_ids() -> set[int]:
    consent_path = ROOT / "metadata" / "consented_players.local.json"
    try:
        data = read_json(consent_path)
    except (OSError, json.JSONDecodeError):
        raise RuntimeError("Не удалось прочитать актуальный реестр согласий; файлы не удалялись.")
    active = set()
    for row in data.get("players", []):
        uid = row.get("user_id")
        if (isinstance(uid, int) and uid > 0 and row.get("consent") is True
                and row.get("consent_date")
                and row.get("consent_scope") == "replay_download_private_storage_and_ml_training"
                and row.get("consent_withdrawn") is not True):
            active.add(uid)
    return active


def reconcile_consent_and_ownership() -> None:
    """Remember downloaded-file ownership and remove files after consent withdrawal."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    index_path = STATE_DIR / "file-owners.json"
    manifest_path = STATE_DIR / "last-manifest.json"
    state_path = STATE_DIR / "collector-state.json"
    index = {"schema_version": 1, "files": []}
    if index_path.exists():
        index = read_json(index_path)
    by_path = {item["path"]: item for item in index.get("files", [])}
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for item in manifest.get("files", []):
            path = str(item.get("path", ""))
            uid = item.get("user_id")
            if path.startswith("replays/") and path.endswith(".osr") and isinstance(uid, int):
                by_path[path] = {
                    "path": path, "user_id": uid,
                    "score_id": str(item.get("score_id", "")),
                    "sha256": str(item.get("sha256", "")),
                }

    active = active_consent_ids()
    removed_paths, removed_hashes, removed_scores, retained = [], set(), set(), []
    for item in by_path.values():
        uid = item.get("user_id")
        path = str(item.get("path", ""))
        if uid in active:
            retained.append(item)
            continue
        candidate = (ROOT / path).resolve()
        replay_root = (ROOT / "replays").resolve()
        if replay_root in candidate.parents and candidate.suffix == ".osr":
            try:
                candidate.unlink(missing_ok=True)
                removed_paths.append(path)
                if item.get("sha256"):
                    removed_hashes.add(str(item["sha256"]))
                if item.get("score_id"):
                    removed_scores.add(str(item["score_id"]))
            except OSError as exc:
                raise RuntimeError(f"Не удалось удалить локальный реплей после отзыва согласия: {path}: {exc}")
        else:
            raise RuntimeError("В ownership index обнаружен путь вне replays/; удаление остановлено.")

    if state_path.exists() and (removed_hashes or removed_scores):
        state = read_json(state_path)
        state["sha256"] = [x for x in state.get("sha256", []) if x not in removed_hashes]
        state["seen_score_ids"] = [x for x in state.get("seen_score_ids", []) if x not in removed_scores]
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    index_path.write_text(json.dumps({
        "schema_version": 1, "files": sorted(retained, key=lambda item: item["path"])
    }, indent=2) + "\n", encoding="utf-8")
    if removed_paths:
        print(f"Удалено локальных реплеев после отзыва согласия: {len(removed_paths)}", flush=True)


def git_run(*command: str, check: bool = True, capture: bool = True):
    return subprocess.run(
        ["git", *command], cwd=ROOT, check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )


def is_training_artifact_path(rel: str) -> bool:
    """Allow known local training outputs without ever staging or committing them."""
    if rel in {
        "models/replay-diagnostic-last-trained.json",
        "models/replay-diagnostic-model.json",
    }:
        return True
    parts = Path(rel).parts
    if len(parts) == 4 and parts[0] == "models" and parts[1] == "checkpoints":
        folder = parts[2]
        if folder.startswith("local-") and len(folder) == 42:
            try:
                uuid.UUID(folder[6:])
            except ValueError:
                return False
            return parts[3] in {
                "diagnostic_segments.jsonl", "manifest.json",
                "previous-last-trained.backup.json",
                "previous-active-model.backup.json",
                "quality-gate-report.json",
                "replay-diagnostic-model.candidate.json",
                "replay-diagnostic-model.merged.json",
                "telemetry.jsonl", "training.log",
            }
    # Local Node.js dependencies are installed on the tablet for replay event
    # extraction. They are intentionally ignored by collector sync and are
    # never staged or committed by this daemon.
    normalized = rel.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    path_parts = tuple(part for part in normalized.split("/") if part)
    if path_parts and path_parts[0] == "node_modules":
        return True
    if (
        len(path_parts) >= 3
        and path_parts[0] in {"tools", "training"}
        and path_parts[1] in {"pycache", "__pycache__"}
        and path_parts[-1].endswith(".pyc")
    ):
        return True
    return False


def unexpected_git_status_entries(status_lines: list[str], owned_paths: set[str]) -> list[dict[str, object]]:
    """Return actionable diagnostics for every dirty path not explicitly allowed."""
    rejected = []
    for raw in status_lines:
        rel = raw[3:].strip().strip('"') if len(raw) >= 4 else ""
        owned = rel in owned_paths
        training_artifact = is_training_artifact_path(rel)
        if not owned and not training_artifact:
            rejected.append({
                "raw": raw,
                "status": raw[:2],
                "parsed_path": rel,
                "owned": owned,
                "training_artifact": training_artifact,
            })
    return rejected


def format_git_status_error(action: str, rejected: list[dict[str, object]]) -> str:
    """Show raw porcelain data and each decision, without dumping the whole worktree."""
    details = []
    for item in rejected[:8]:
        details.append(
            "  - raw={raw!r}; status={status!r}; parsed_path={path!r}; "
            "owned={owned}; training_artifact={training}".format(
                raw=item["raw"], status=item["status"], path=item["parsed_path"],
                owned=item["owned"], training=item["training_artifact"],
            )
        )
    more = f"\n  ... ещё {len(rejected) - 8}" if len(rejected) > 8 else ""
    return (
        f"{action}: обнаружено {len(rejected)} неподдерживаемых изменений "
        f"(проверка выполняется в {ROOT}).\n"
        + "\n".join(details) + more
    )


def sync_remote_main_for_dedup() -> None:
    """Fast-forward the local dataset before hashing, so remote app uploads are included."""
    branch = git_run("branch", "--show-current").stdout.decode().strip()
    if branch != "main":
        raise RuntimeError(f"Сбор остановлен: checkout должен быть на main, сейчас {branch!r}.")
    index_path = STATE_DIR / "file-owners.json"
    owned_paths = set()
    if index_path.exists():
        index = read_json(index_path)
        owned_paths = {str(item.get("path", "")) for item in index.get("files", [])}
    status = git_run("status", "--porcelain", "--untracked-files=all").stdout.decode().splitlines()
    rejected = unexpected_git_status_entries(status, owned_paths)
    if rejected:
        raise RuntimeError(format_git_status_error("Сбор остановлен", rejected))
    git_run("fetch", "origin", "main")
    merged = git_run("merge", "--ff-only", "origin/main", check=False)
    if merged.returncode != 0:
        ahead = git_run("diff", "--name-only", "origin/main...HEAD").stdout.decode().splitlines()
        if not ahead or not set(ahead).issubset(owned_paths):
            raise RuntimeError(
                "Локальная ветка разошлась с GitHub и содержит не только ожидающие реплеи; "
                "автоматическое объединение остановлено."
            )
        rebased = git_run("rebase", "origin/main", check=False)
        if rebased.returncode != 0:
            git_run("rebase", "--abort", check=False)
            raise RuntimeError("Не удалось безопасно перенести ожидающий commit на свежий main.")


def push_pending_commit(owned_paths: set[str]) -> int:
    ahead = git_run("diff", "--name-only", "origin/main...HEAD").stdout.decode().splitlines()
    if not ahead:
        return 0
    if not set(ahead).issubset(owned_paths):
        raise RuntimeError("Локальный commit содержит файлы вне ownership index; push запрещён.")
    for attempt in range(3):
        pushed = git_run("push", "origin", "HEAD:main", check=False)
        if pushed.returncode == 0:
            print(f"Публикация завершена: commit с {len(ahead)} файлами отправлен.", flush=True)
            return len(ahead)
        if attempt == 2:
            detail = pushed.stderr.decode(errors="replace")[-1000:]
            raise RuntimeError(f"Git push не удался; commit сохранён для повтора: {detail}")
        rebased = git_run("pull", "--rebase", "origin", "main", check=False)
        if rebased.returncode != 0:
            git_run("rebase", "--abort", check=False)
            detail = rebased.stderr.decode(errors="replace")[-1000:]
            raise RuntimeError(f"Не удалось безопасно повторить push: {detail}")
    return 0


def publish_owned_replays() -> int:
    """Publish only consented collector-owned .osr files; never stage unrelated changes."""
    index_path = STATE_DIR / "file-owners.json"
    if not index_path.exists():
        print("Публикация: нет ownership index, пропуск.", flush=True)
        return 0

    active = active_consent_ids()
    index = read_json(index_path)
    owned = {}
    for item in index.get("files", []):
        rel = str(item.get("path", ""))
        uid = item.get("user_id")
        if uid not in active:
            continue
        candidate = (ROOT / rel).resolve()
        replay_root = (ROOT / "replays").resolve()
        if replay_root not in candidate.parents or candidate.suffix.lower() != ".osr":
            raise RuntimeError(f"Unsafe collector-owned replay path: {rel}")
        if not candidate.is_file():
            continue
        digest = __import__("hashlib").sha256(candidate.read_bytes()).hexdigest()
        if digest != str(item.get("sha256", "")):
            raise RuntimeError(f"Replay content changed after collection; refusing publish: {rel}")
        owned[rel] = digest

    if not owned:
        print("Публикация: нет файлов активных участников.", flush=True)
        return 0

    branch = git_run("branch", "--show-current").stdout.decode().strip()
    if branch != "main":
        raise RuntimeError(f"Публикация остановлена: checkout должен быть на main, сейчас {branch!r}.")
    status = git_run("status", "--porcelain", "--untracked-files=all").stdout.decode().splitlines()
    rejected = unexpected_git_status_entries(status, set(owned))
    if rejected:
        raise RuntimeError(format_git_status_error("Публикация остановлена", rejected))

    git_run("fetch", "origin", "main")
    merged = git_run("merge", "--ff-only", "origin/main", check=False)
    if merged.returncode != 0:
        ahead = git_run("diff", "--name-only", "origin/main...HEAD").stdout.decode().splitlines()
        if not ahead or not set(ahead).issubset(set(owned)):
            raise RuntimeError("Локальная ветка разошлась с main; push остановлен без перезаписи.")
        rebased = git_run("rebase", "origin/main", check=False)
        if rebased.returncode != 0:
            git_run("rebase", "--abort", check=False)
            raise RuntimeError("Конфликт rebase; локальный commit сохранён.")

    pending = push_pending_commit(set(owned))
    if pending:
        return pending

    to_add = []
    for rel, digest in owned.items():
        remote = git_run("cat-file", "-e", f"origin/main:{rel}", check=False)
        if remote.returncode == 0:
            blob = git_run("show", f"origin/main:{rel}").stdout
            remote_digest = __import__("hashlib").sha256(blob).hexdigest()
            if remote_digest != digest:
                raise RuntimeError(
                    f"Путь уже существует в GitHub с другим содержимым: {rel}. "
                    "Перезапись запрещена."
                )
            continue
        to_add.append(rel)

    if not to_add:
        print("Публикация: все файлы уже есть в GitHub; изменений нет.", flush=True)
        return 0

    git_run("add", "--", *to_add)
    staged = git_run("diff", "--cached", "--name-only").stdout.decode().splitlines()
    if set(staged) != set(to_add):
        raise RuntimeError("Проверка staged-файлов не прошла; commit отменён.")
    git_run(
        "-c", "user.name=Osu Replay Collector",
        "-c", "user.email=osu-replay-collector@users.noreply.github.com",
        "commit", "-m", f"Add {len(to_add)} consented tablet replay(s)",
        capture=False,
    )

    return push_pending_commit(set(owned))


def run_cycle(config: dict[str, str], args: argparse.Namespace) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(config)
    env["REPLAY_CONSENT_URL"] = (
        "https://osu-daily-tracker-oauth.anton4ik837.workers.dev/api/internal/replay-consents"
    )
    try:
        # Rebuild the ownership index from the durable collector manifest before
        # checking the worktree. Otherwise previously downloaded .osr files can
        # appear as unrelated untracked files after an interrupted cycle/restart.
        reconcile_consent_and_ownership()
        sync_remote_main_for_dedup()
    except Exception as exc:
        print(f"СИНХРОНИЗАЦИЯ ПЕРЕД ПРОВЕРКОЙ ДУБЛЕЙ НЕ УДАЛАСЬ: {exc}", flush=True)
        return 1
    command = [
        sys.executable, str(COLLECTOR),
        "--consent-url", env["REPLAY_CONSENT_URL"],
        "--state-file", str(STATE_DIR / "collector-state.json"),
        "--manifest-file", str(STATE_DIR / "last-manifest.json"),
        "--limit", str(args.limit),
        "--target-new", str(args.max_downloads),
        "--delay", str(args.delay),
        "--download",
        "--skip-git-push",
    ]
    print("\n" + "=" * 58, flush=True)
    print("ЛОКАЛЬНЫЙ СБОР РЕПЛЕЕВ · Termux", flush=True)
    print(f"Лимит скачиваний: {args.max_downloads} | интервал: {args.interval_minutes} мин.", flush=True)
    print("Обучение не запускается; GitHub Actions не используется.", flush=True)
    print("=" * 58, flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if result.returncode == 0 and (ROOT / "metadata" / "consented_players.local.json").exists():
        reconcile_consent_and_ownership()
        try:
            publish_owned_replays()
        except Exception as exc:
            print(f"ПУБЛИКАЦИЯ ОТЛОЖЕНА: {exc}", flush=True)
            # Keep downloaded files and ownership metadata; the next cycle retries.
    print(f"Цикл завершён: exit_code={result.returncode}", flush=True)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configure", action="store_true", help="Securely enter and save the required API secrets.")
    parser.add_argument("--once", action="store_true", help="Run one collection cycle and exit.")
    parser.add_argument("--interval-minutes", type=int, default=30)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--max-downloads", type=int, default=30)
    parser.add_argument("--delay", type=float, default=8.0)
    args = parser.parse_args()

    if args.configure:
        save_config()
        return 0
    if not COLLECTOR.is_file():
        raise SystemExit("Не найден tools/replay_collector.py. Запусти скрипт из Osu-Replay-Dataset.")
    if not 5 <= args.interval_minutes <= 1440:
        raise SystemExit("--interval-minutes должен быть от 5 до 1440.")
    if not 1 <= args.limit <= 100 or not 1 <= args.max_downloads <= 30:
        raise SystemExit("--limit: 1–100; --max-downloads: 1–30.")
    if not 0.5 <= args.delay <= 60:
        raise SystemExit("--delay должен быть от 0.5 до 60 секунд.")

    config = load_config()
    print("Локальный сборщик запущен. Ctrl+C — остановить.", flush=True)
    while True:
        started = time.monotonic()
        try:
            with dataset_writer_lock():
                cycle_result = run_cycle(config, args)
        except KeyboardInterrupt:
            print("\nСборщик остановлен.", flush=True)
            return 0
        elapsed = time.monotonic() - started
        if args.once:
            return cycle_result
        wait = max(0, args.interval_minutes * 60 - elapsed)
        print(f"Следующий цикл через {wait / 60:.1f} мин.", flush=True)
        try:
            time.sleep(wait)
        except KeyboardInterrupt:
            print("\nСборщик остановлен.", flush=True)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
