#!/usr/bin/env python3
"""Batch-sync osu! .osr exports from an Android/Termux inbox to GitHub.

Safe defaults: preview only. Use --push to commit and push.
Original inbox files are never modified or deleted.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "anton4ik837-eng/Osu-Replay-Dataset"
REMOTE = f"https://github.com/{REPO}.git"
BRANCH = "main"
MODE_BY_BYTE = {0: ("standard", "std"), 3: ("mania", "mania")}
PATTERNS = {
    "standard": re.compile(r"^std_(\d{6})\.osr$", re.I),
    "mania": re.compile(r"^mania_(\d{6})\.osr$", re.I),
}


def run(command: list[str], cwd: Path | None = None, capture: bool = True) -> str:
    result = subprocess.run(
        command, cwd=cwd, text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip() if capture else ""
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return (result.stdout or "").strip() if capture else ""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable(path: Path, seconds: float = 2.0) -> bool:
    try:
        first = path.stat().st_size
        time.sleep(seconds)
        second = path.stat().st_size
        return first == second and second > 0
    except OSError:
        return False


def ensure_repo(path: Path) -> None:
    if not shutil.which("git") or not shutil.which("gh"):
        raise RuntimeError("Нужны git и GitHub CLI (gh). Установи их в Termux.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Клонирую приватный репозиторий в: {path}")
        run(["gh", "repo", "clone", REPO, str(path)], capture=False)
    if not (path / ".git").exists():
        raise RuntimeError(f"Папка существует, но это не Git-репозиторий: {path}")
    origin = run(["git", "remote", "get-url", "origin"], cwd=path)
    if REPO.lower() not in origin.lower():
        raise RuntimeError(f"У origin неожиданная ссылка: {origin}")
    run(["git", "fetch", "origin", BRANCH], cwd=path)
    run(["git", "checkout", BRANCH], cwd=path)
    run(["git", "pull", "--ff-only", "origin", BRANCH], cwd=path)
    if run(["git", "status", "--porcelain"], cwd=path):
        raise RuntimeError("В локальном репозитории есть незакоммиченные изменения. Сначала сохрани их или очисти рабочую копию.")


def repo_index(repo: Path) -> tuple[set[str], dict[str, int]]:
    hashes: set[str] = set()
    counters = {"standard": 0, "mania": 0}
    root = repo / "replays"
    for mode in counters:
        folder = root / mode
        if not folder.exists():
            continue
        for p in folder.glob("*.osr"):
            try:
                hashes.add(digest(p))
            except OSError as exc:
                print(f"Предупреждение: не удалось прочитать {p}: {exc}", file=sys.stderr)
            match = PATTERNS[mode].match(p.name)
            if match:
                counters[mode] = max(counters[mode], int(match.group(1)))
    return hashes, counters


def prepare_batch(inbox: Path, repo: Path, wait_seconds: float, write_files: bool) -> list[Path]:
    if not inbox.is_dir():
        raise RuntimeError(f"Папка входящих файлов не найдена: {inbox}")
    files = sorted(p for p in inbox.iterdir() if p.is_file() and p.suffix.lower() == ".osr")
    if not files:
        print("Новых .osr файлов во входящей папке нет.")
        return []

    known, counters = repo_index(repo)
    added: list[Path] = []
    for src in files:
        if not stable(src, wait_seconds):
            print(f"ПРОПУСК (файл ещё записывается или пуст): {src.name}")
            continue
        try:
            with src.open("rb") as stream:
                first = stream.read(1)
            if not first or first[0] not in MODE_BY_BYTE:
                print(f"ПРОПУСК (не Standard/Mania или повреждён): {src.name}")
                continue
            mode, prefix = MODE_BY_BYTE[first[0]]
            file_hash = digest(src)
            if file_hash in known:
                print(f"ДУБЛЬ: {src.name}")
                continue

            counters[mode] += 1
            target_dir = repo / "replays" / mode
            target = target_dir / f"{prefix}_{counters[mode]:06d}.osr"
            while target.exists():
                counters[mode] += 1
                target = target_dir / f"{prefix}_{counters[mode]:06d}.osr"
            if write_files:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
            known.add(file_hash)
            added.append(target)
            print(f"{mode.upper()}: {src.name} -> {target.relative_to(repo)}")
        except OSError as exc:
            print(f"ОШИБКА {src.name}: {exc}", file=sys.stderr)
    return added


def sync_once(inbox: Path, repo: Path, do_push: bool, wait_seconds: float, consent_confirmed: bool = False) -> None:
    ensure_repo(repo)
    added = prepare_batch(inbox, repo, wait_seconds, do_push)
    if not added:
        return
    if not do_push:
        print(f"\nПредпросмотр: найдено и проверено {len(added)} нового(ых) файла(ов).")
        print("На GitHub ничего не отправлено. Для отправки повтори команду с --push.")
        return

    if not consent_confirmed:
        print("\nПеред отправкой подтвердите право использовать эти реплеи.")
        print("Отправляйте только собственные реплеи или файлы, на хранение и использование которых получено явное разрешение.")
        answer = input("Введите UPLOAD, чтобы создать коммит и отправить пакет: ").strip()
        if answer != "UPLOAD":
            print("Отправка отменена. Подготовленные копии остались в локальном репозитории.")
            return

    relative = [str(p.relative_to(repo)) for p in added]
    run(["git", "add", "--", *relative], cwd=repo)
    run(["git", "commit", "-m", f"Add {len(added)} replay(s)"], cwd=repo, capture=False)
    run(["git", "push", "origin", BRANCH], cwd=repo, capture=False)
    print(f"Успешно отправлено: {len(added)} файл(а/ов).")
    print("Исходные файлы в inbox сохранены; повторный запуск распознает их как дубли.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Автоподготовка и пакетная отправка osu! реплеев из Termux в GitHub."
    )
    parser.add_argument("--inbox", type=Path,
        default=Path.home() / "storage/shared/Download/osr_inbox",
        help="Папка экспорта osu!lazer")
    parser.add_argument("--repo-dir", type=Path,
        default=Path.home() / "Osu-Replay-Dataset",
        help="Локальная копия репозитория")
    parser.add_argument("--push", action="store_true",
        help="Разрешить коммит и отправку (без флага работает только подготовка)")
    parser.add_argument("--watch", action="store_true",
        help="Проверять inbox постоянно и обрабатывать новые пакеты")
    parser.add_argument("--interval", type=int, default=15,
        help="Интервал проверки inbox в секундах (по умолчанию 15)")
    parser.add_argument("--settle", type=float, default=2.0,
        help="Пауза для проверки, что экспорт завершён (по умолчанию 2 сек.)")
    args = parser.parse_args()

    inbox, repo = args.inbox.expanduser().resolve(), args.repo_dir.expanduser().resolve()
    if args.interval < 3 or args.settle < 0:
        parser.error("--interval должен быть >= 3, --settle должен быть >= 0")
    try:
        consent_confirmed = False
        if args.push and args.watch:
            print("Режим автозагрузки: отправляй только собственные реплеи или файлы, на хранение и использование которых получено явное разрешение.")
            if input("Для подтверждения и запуска постоянной отправки введи UPLOAD: ").strip() != "UPLOAD":
                print("Автозагрузка отменена.")
                return 0
            consent_confirmed = True
        if args.watch:
            print(f"Слежение за {inbox}. Остановка: Ctrl+C")
            while True:
                try:
                    sync_once(inbox, repo, args.push, args.settle, consent_confirmed)
                except RuntimeError as exc:
                    print(f"ОШИБКА: {exc}", file=sys.stderr)
                time.sleep(args.interval)
        else:
            sync_once(inbox, repo, args.push, args.settle)
        return 0
    except KeyboardInterrupt:
        print("\nОстановлено.")
        return 130
    except (RuntimeError, OSError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
