#!/usr/bin/env python3
"""Batch-sync osu! .osr exports from an Android/Termux inbox to GitHub.

Safe defaults: preview only. Use --push to commit and push.
Original inbox files are preserved by default. Optional cleanup removes only files verified in the GitHub repository.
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
    if run(["git", "status", "--porcelain"], cwd=path):
        raise RuntimeError("В локальном репозитории есть незакоммиченные изменения. Сначала сохрани их или очисти рабочую копию.")
    current = run(["git", "branch", "--show-current"], cwd=path)
    if current != BRANCH:
        run(["git", "checkout", BRANCH], cwd=path)
    run(["git", "fetch", "origin", BRANCH], cwd=path)
    try:
        run(["git", "rebase", f"origin/{BRANCH}"], cwd=path, capture=False)
    except RuntimeError as exc:
        try:
            run(["git", "rebase", "--abort"], cwd=path, capture=False)
        except RuntimeError:
            pass
        raise RuntimeError(
            "Не удалось безопасно обновить локальную ветку через rebase. "
            "Локальные коммиты сохранены; автоматическая отправка остановлена. "
            "Проверь конфликт вручную.\n" + str(exc)
        )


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


def prepare_batch(inbox: Path, repo: Path, wait_seconds: float, write_files: bool) -> tuple[list[tuple[Path, Path, str]], list[tuple[Path, str]]]:
    if not inbox.is_dir():
        raise RuntimeError(f"Папка входящих файлов не найдена: {inbox}")
    files = sorted(p for p in inbox.iterdir() if p.is_file() and p.suffix.lower() == ".osr")
    if not files:
        print("Новых .osr файлов во входящей папке нет.")
        return [], []

    known, counters = repo_index(repo)
    added: list[tuple[Path, Path, str]] = []
    duplicates: list[tuple[Path, str]] = []
    for src in files:
        # Keep each Git commit small; watch mode will pick up the next batch
        # on the following polling cycle.
        if len(added) >= 5:
            print("Достигнут лимит пакета: 5 новых реплеев. Остальные будут обработаны следующим циклом.")
            break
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
                print(f"ДУБЛЬ (уже есть в репозитории): {src.name}")
                duplicates.append((src, file_hash))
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
            added.append((src, target, file_hash))
            print(f"{mode.upper()}: {src.name} -> {target.relative_to(repo)}")
        except OSError as exc:
            print(f"ОШИБКА {src.name}: {exc}", file=sys.stderr)
    return added, duplicates


def push_with_rebase(repo: Path, attempts: int = 3) -> None:
    """Push safely; if GitHub advanced during upload, rebase and retry."""
    for attempt in range(1, attempts + 1):
        try:
            run(["git", "push", "origin", BRANCH], cwd=repo, capture=False)
            return
        except RuntimeError as push_error:
            if attempt == attempts:
                raise RuntimeError(
                    f"Push не прошёл после {attempts} попыток. Локальный коммит сохранён.\n{push_error}"
                )
            print(f"GitHub обновился параллельно; синхронизируюсь и повторяю push ({attempt}/{attempts - 1})...")
            run(["git", "fetch", "origin", BRANCH], cwd=repo)
            try:
                run(["git", "rebase", f"origin/{BRANCH}"], cwd=repo, capture=False)
            except RuntimeError as rebase_error:
                try:
                    run(["git", "rebase", "--abort"], cwd=repo, capture=False)
                except RuntimeError:
                    pass
                raise RuntimeError(
                    "Push отклонён, а автоматический rebase не удался. "
                    "Локальный коммит сохранён; отправка остановлена.\n" + str(rebase_error)
                )


def sync_once(inbox: Path, repo: Path, do_push: bool, wait_seconds: float, delete_uploaded: bool = False, consent_confirmed: bool = False) -> None:
    ensure_repo(repo)
    added, duplicates = prepare_batch(inbox, repo, wait_seconds, do_push)
    if not added and not duplicates:
        return
    if not do_push:
        print(f"\nПредпросмотр: новых файлов — {len(added)}, уже загруженных дублей — {len(duplicates)}.")
        print("На GitHub ничего не отправлено. Для отправки повтори команду с --push.")
        return
    if not added and not delete_uploaded:
        print("Новых файлов для отправки нет.")
        return

    if added and not consent_confirmed:
        print("\nПеред отправкой подтвердите право использовать эти реплеи.")
        print("Отправляйте только собственные реплеи или файлы, на хранение и использование которых получено явное разрешение.")
        answer = input("Введите UPLOAD, чтобы создать коммит и отправить пакет: ").strip()
        if answer != "UPLOAD":
            print("Отправка отменена. Подготовленные копии остались в локальном репозитории.")
            return

    if added:
        relative = [str(target.relative_to(repo)) for _, target, _ in added]
        run(["git", "add", "--", *relative], cwd=repo)
        run(["git", "commit", "-m", f"Add {len(added)} replay(s)"], cwd=repo, capture=False)
        push_with_rebase(repo)
        print(f"Успешно отправлено: {len(added)} файл(а/ов).")

    if delete_uploaded:
        # Verify against the fetched GitHub branch before deleting any inbox file.
        run(["git", "fetch", "origin", BRANCH], cwd=repo)
        # Fast-forward local checkout to the fetched GitHub branch before verification.
        run(["git", "merge", "--ff-only", f"origin/{BRANCH}"], cwd=repo)
        remote_hashes, _ = repo_index(repo)
        candidates = [(src, file_hash) for src, _, file_hash in added] + duplicates
        removed = 0
        for src, expected_hash in candidates:
            try:
                if not src.exists():
                    continue
                if digest(src) != expected_hash:
                    print(f"НЕ УДАЛЁН (файл изменился после проверки): {src.name}")
                    continue
                if expected_hash not in remote_hashes:
                    print(f"НЕ УДАЛЁН (нет подтверждения в GitHub): {src.name}")
                    continue
                src.unlink()
                removed += 1
                print(f"УДАЛЁН после подтверждения GitHub: {src.name}")
            except OSError as exc:
                print(f"НЕ УДАЛЁН {src.name}: {exc}", file=sys.stderr)
        print(f"Очистка завершена: удалено {removed} из {len(candidates)} подтверждённых файла(ов).")
    else:
        print("Исходные файлы в inbox сохранены. Для безопасной очистки добавь --delete-uploaded.")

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
    parser.add_argument("--delete-uploaded", action="store_true",
        help="Удалять из inbox только файлы, чей SHA-256 подтверждён в GitHub после push")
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
                    sync_once(inbox, repo, args.push, args.settle, args.delete_uploaded, consent_confirmed)
                except RuntimeError as exc:
                    print(f"ОШИБКА: {exc}", file=sys.stderr)
                time.sleep(args.interval)
        else:
            sync_once(inbox, repo, args.push, args.settle, args.delete_uploaded)
        return 0
    except KeyboardInterrupt:
        print("\nОстановлено.")
        return 130
    except (RuntimeError, OSError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
