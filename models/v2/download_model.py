from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_REPO = "anton4ik837-eng/Osu-Replay-Dataset"
DEFAULT_ASSET = "coach-v2-0.5b-q4.gguf"
DEFAULT_OUT = Path(__file__).resolve().parent / "coach-v2-0.5b-q4.gguf"


def _download(url: str, out: Path, token: str | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "osu-coach-v2-downloader"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total and total.isdigit() else None
        read = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            read += len(chunk)
            if total_n:
                pct = read * 100 / total_n
                print(f"\rdownloaded {read}/{total_n} bytes ({pct:.1f}%)", end="", file=sys.stderr)
            else:
                print(f"\rdownloaded {read} bytes", end="", file=sys.stderr)
    print(file=sys.stderr)
    tmp.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Coach v2 GGUF model if missing.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output .gguf path")
    parser.add_argument("--repo", default=os.environ.get("COACH_V2_GGUF_REPO", DEFAULT_REPO))
    parser.add_argument("--asset", default=os.environ.get("COACH_V2_GGUF_ASSET", DEFAULT_ASSET))
    parser.add_argument("--tag", default=os.environ.get("COACH_V2_GGUF_TAG", "latest"), help="Release tag or 'latest'")
    parser.add_argument("--url", default=os.environ.get("COACH_V2_GGUF_URL"), help="Full URL override")
    parser.add_argument("--force", action="store_true", help="Download even if file exists")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        size = out.stat().st_size
        print(f"already exists: {out} ({size} bytes)")
        return

    if args.url:
        url = args.url
    elif args.tag == "latest":
        url = f"https://github.com/{args.repo}/releases/latest/download/{args.asset}"
    else:
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{args.asset}"

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    print(f"downloading: {url}")
    print(f"to: {out}")
    _download(url, out, token=token)
    print(f"saved: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
