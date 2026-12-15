from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# local imports
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from b0_fallback import generate_verdict  # type: ignore


def _load_evidence(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _iter_evidence_files(evidence_dir: Path) -> list[Path]:
    files = sorted(evidence_dir.rglob("*.json.gz"))
    return files


def _load_existing_ids(output: Path) -> set[str]:
    ids: set[str] = set()
    if not output.exists():
        return ids
    for line in output.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        rid = row.get("replay_id")
        if isinstance(rid, str):
            ids.add(rid)
    return ids


def _build_teacher_messages(evidence: dict[str, Any], prompt_text: str, drill_registry: dict[str, Any]) -> list[dict[str, str]]:
    playmode = ((evidence.get("meta") or {}).get("playmode"))
    allowed = [d["id"] for d in drill_registry.get("drills", []) if d.get("playmode") == playmode]
    user = (
        "Вопрос: Разбери этот скор и дай конкретный план.\n\n"
        f"Разрешённые drill ID: {', '.join(allowed)}\n\n"
        f"coach_evidence.json:\n{json.dumps(evidence, ensure_ascii=False, indent=2)}"
    )
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": user},
    ]


def _call_teacher_api(evidence: dict[str, Any], prompt_text: str, drill_registry: dict[str, Any]) -> str:
    base = os.environ.get("TEACHER_API_BASE")
    key = os.environ.get("TEACHER_API_KEY")
    model = os.environ.get("TEACHER_MODEL")
    if not base or not model:
        raise RuntimeError("TEACHER_API_BASE and TEACHER_MODEL must be set for --provider api")
    url = base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": _build_teacher_messages(evidence, prompt_text, drill_registry),
        "temperature": float(os.environ.get("TEACHER_TEMPERATURE", "0.2")),
        "max_tokens": int(os.environ.get("TEACHER_MAX_TOKENS", "600")),
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        # Cloudflare on the worker rejects the default Python-urllib UA (error 1010)
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    timeout = float(os.environ.get("TEACHER_TIMEOUT", "120"))
    attempts = max(1, int(os.environ.get("TEACHER_RETRIES", "5")))
    body = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {429, 500, 502, 503, 504}
            if attempt == attempts - 1 or not retryable:
                raise
            delay = min(60.0, 2.0 ** attempt * float(os.environ.get("TEACHER_BACKOFF", "2")))
            print(f"[retry] HTTP {exc.code}, attempt {attempt + 1}/{attempts}, sleep {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
    assert body is not None
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("teacher API returned no choices")
    content = ((choices[0].get("message") or {}).get("content"))
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("teacher API returned empty content")
    return content.strip()


def generate_rows(
    *,
    evidence_dir: Path,
    output: Path,
    provider: str,
    limit: int | None,
    resume: bool,
    prompt_path: Path,
    drill_registry_path: Path,
) -> dict[str, Any]:
    files = _iter_evidence_files(evidence_dir)
    if limit is not None:
        files = files[: max(0, limit)]

    existing = _load_existing_ids(output) if resume else set()
    prompt_text = prompt_path.read_text(encoding="utf-8") if provider == "api" else ""
    drill_registry = json.loads(drill_registry_path.read_text(encoding="utf-8"))

    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and output.exists() else "w"
    written = 0
    skipped = 0
    errors = 0

    with output.open(mode, encoding="utf-8") as out:
        for path in files:
            replay_id = path.name
            if replay_id.endswith(".json.gz"):
                replay_id = replay_id[: -len(".json.gz")]
            if replay_id in existing:
                skipped += 1
                continue
            try:
                evidence = _load_evidence(path)
                playmode = ((evidence.get("meta") or {}).get("playmode"))
                if provider == "b0":
                    teacher_response = generate_verdict(evidence)
                elif provider == "api":
                    teacher_response = _call_teacher_api(evidence, prompt_text, drill_registry)
                else:
                    raise ValueError(f"unknown provider: {provider}")

                row = {
                    "replay_id": replay_id,
                    "playmode": playmode,
                    "evidence": evidence,
                    "teacher_response": teacher_response,
                    "provider": provider,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                written += 1
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"[error] {path}: {exc}", file=sys.stderr)

    return {
        "input_files": len(files),
        "written": written,
        "skipped": skipped,
        "errors": errors,
        "output": str(output),
        "provider": provider,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate teacher dataset JSONL from evidence files.")
    parser.add_argument("--evidence-dir", default="dataset/evidence")
    parser.add_argument("--output", default="training/v2/raw_teacher_responses.jsonl")
    parser.add_argument("--provider", choices=["b0", "api"], default="b0")
    parser.add_argument("--limit", type=int, default=817)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompt", default="training/v2/coach_v2_prompt.md")
    parser.add_argument("--drill-registry", default="training/v2/drill_registry.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = generate_rows(
        evidence_dir=Path(args.evidence_dir),
        output=Path(args.output),
        provider=args.provider,
        limit=args.limit,
        resume=args.resume,
        prompt_path=Path(args.prompt),
        drill_registry_path=Path(args.drill_registry),
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
