#!/usr/bin/env python3
"""Prepare local .osr copies with neutral filenames before GitHub upload.

This renames copies only. It does NOT remove player names or other metadata
embedded inside the .osr payload.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

MODE_BY_BYTE = {0: ("standard", "std"), 3: ("mania", "mania")}
NAME_RE = {
    "standard": re.compile(r"^std_(\d{6})\.osr$", re.IGNORECASE),
    "mania": re.compile(r"^mania_(\d{6})\.osr$", re.IGNORECASE),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def next_number(folder: Path, prefix: str) -> int:
    pattern = NAME_RE["standard" if prefix == "std" else "mania"]
    numbers = []
    if folder.exists():
        for item in folder.iterdir():
            match = pattern.match(item.name)
            if match and item.is_file():
                numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create neutral-named Standard/Mania copies of .osr files."
    )
    parser.add_argument("input", type=Path, help="Folder containing downloaded .osr files")
    parser.add_argument(
        "--output", type=Path, default=Path("ready_to_upload"),
        help="Output folder (default: ./ready_to_upload)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show actions without copying")
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        print(f"Input folder does not exist: {source}", file=sys.stderr)
        return 2
    if source == output or source in output.parents:
        print("Output must not be the input folder or a folder inside it.", file=sys.stderr)
        return 2

    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".osr")
    if not files:
        print("No .osr files found in the input folder.")
        return 0

    counters = {
        "standard": next_number(output / "standard", "std"),
        "mania": next_number(output / "mania", "mania"),
    }
    known_hashes: set[str] = set()
    for mode in ("standard", "mania"):
        folder = output / mode
        if folder.exists():
            for existing in folder.glob("*.osr"):
                try:
                    known_hashes.add(sha256(existing))
                except OSError:
                    pass

    copied = skipped = duplicates = 0
    for original in files:
        try:
            with original.open("rb") as stream:
                mode_byte = stream.read(1)
            if len(mode_byte) != 1:
                print(f"SKIP {original.name}: empty or invalid file")
                skipped += 1
                continue
            mode_info = MODE_BY_BYTE.get(mode_byte[0])
            if mode_info is None:
                print(f"SKIP {original.name}: unsupported mode byte {mode_byte[0]}")
                skipped += 1
                continue

            mode, prefix = mode_info
            file_hash = sha256(original)
            if file_hash in known_hashes:
                print(f"DUPLICATE {original.name}: identical replay already prepared")
                duplicates += 1
                continue

            destination_folder = output / mode
            destination = destination_folder / f"{prefix}_{counters[mode]:06d}.osr"
            while destination.exists():
                counters[mode] += 1
                destination = destination_folder / f"{prefix}_{counters[mode]:06d}.osr"

            print(f"{mode.upper()}: {original.name} -> {destination.relative_to(output)}")
            if not args.dry_run:
                destination_folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, destination)
                known_hashes.add(file_hash)
                copied += 1
            counters[mode] += 1
        except (OSError, PermissionError) as error:
            print(f"ERROR {original.name}: {error}", file=sys.stderr)
            skipped += 1

    print(
        f"\nDone. copied={copied}, duplicates={duplicates}, skipped={skipped}"
        + (" (dry run; nothing copied)" if args.dry_run else "")
    )
    print("Original files were not changed or deleted.")
    print("Reminder: filenames are neutral, but embedded .osr metadata is NOT anonymized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
