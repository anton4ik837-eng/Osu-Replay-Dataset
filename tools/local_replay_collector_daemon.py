#!/usr/bin/env python3
"""Run the consent-only replay collector locally on the Android/Termux tablet.

Credentials are stored outside the repository with owner-only permissions.
The collector writes replay files and state locally; this daemon never pushes
replays to GitHub and never starts model training.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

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
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit("Сначала настрой секреты: python tools/local_replay_collector_daemon.py --configure")
    except (OSError, json.JSONDecodeError):
        raise SystemExit("Файл локальных секретов повреждён. Повтори --configure.")
    required = ("OSU_CLIENT_ID", "OSU_CLIENT_SECRET", "REPLAY_CONSENT_TOKEN")
    config = {key: str(data.get(key, "")).strip() for key in required}
    if not config["OSU_CLIENT_ID"].isdigit() or any(not config[key] for key in required):
        raise SystemExit("В локальном файле секретов не хватает обязательных значений. Повтори --configure.")
    return config


def run_cycle(config: dict[str, str], args: argparse.Namespace) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(config)
    env["REPLAY_CONSENT_URL"] = (
        "https://osu-daily-tracker-oauth.anton4ik837.workers.dev/api/internal/replay-consents"
    )
    command = [
        sys.executable, str(COLLECTOR),
        "--consent-url", env["REPLAY_CONSENT_URL"],
        "--state-file", str(STATE_DIR / "collector-state.json"),
        "--manifest-file", str(STATE_DIR / "last-manifest.json"),
        "--limit", str(args.limit),
        "--max-downloads", str(args.max_downloads),
        "--delay", str(args.delay),
        "--download",
    ]
    print("\n" + "=" * 58, flush=True)
    print("ЛОКАЛЬНЫЙ СБОР РЕПЛЕЕВ · Termux", flush=True)
    print(f"Лимит скачиваний: {args.max_downloads} | интервал: {args.interval_minutes} мин.", flush=True)
    print("Обучение не запускается; GitHub Actions не используется.", flush=True)
    print("=" * 58, flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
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
            run_cycle(config, args)
        except KeyboardInterrupt:
            print("\nСборщик остановлен.", flush=True)
            return 0
        elapsed = time.monotonic() - started
        if args.once:
            return 0
        wait = max(0, args.interval_minutes * 60 - elapsed)
        print(f"Следующий цикл через {wait / 60:.1f} мин.", flush=True)
        try:
            time.sleep(wait)
        except KeyboardInterrupt:
            print("\nСборщик остановлен.", flush=True)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
