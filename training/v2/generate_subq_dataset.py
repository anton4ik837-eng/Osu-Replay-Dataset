from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from contract_validator import validate_coach_response  # type: ignore

SYSTEM_PROMPT = """Ты — опытный тренер по osu!, который объясняет игроку по-человечески, коротко и по делу.
Пиши ТОЛЬКО на русском, в дружелюбном живом стиле, без роботизированных заголовков «Вердикт» и «Доказательства».

Формат ответа строго такой:
**Про <тема>:** <1–2 предложения с фактами из evidence>
(пустая строка)
**Почему так происходит:** <1–2 предложения с понятной причиной, вытекающей из фактов>
(пустая строка)
**Что делать:**
- **<DRILL_ID>**: <короткое понятное действие>
(пустая строка)
Потренируй это пару подходов и сравни промахи на той же карте.

Жёсткие правила:
- Опирайся ТОЛЬКО на переданные факты. Не выдумывай ни одного числа: никаких новых BPM, процентов, миллисекунд, пикселей, дней, подходов, дриллов и названий карт. Числа можно брать только дословно из evidence.
- В «Что делать» укажи 1–2 drill ID ТОЛЬКО из списка разрешённых для этого режима; рядом дай краткое пояснение своими словами, без выдуманных цифр.
- Для osu!standard не упоминай колонки, длинные ноты, LN, long note. Для osu!mania не упоминай курсор, мышь, сенс, аим, планшет.
- Не пиши «нет данных/нет данных», «=нет данных», не извиняйся и не предлагай «пришли реплей», если в evidence уже есть данные.
- В «Почему так происходит» объясняй ПРИЧИННЫЙ МЕХАНИЗМ ошибки, а не пересказывай симптом другими словами: что именно опережает или задерживает удар, как накапливается мышечное напряжение, как рука читает паттерн и планирует движение, как связаны наведение и тайминг. Не пиши «пальцы забегают вперёд» или «пальцы залипают» как единственное объяснение — раскрой, почему это происходит.
- Если данных мало, честно скажи «Данных пока мало, поэтому причина остаётся гипотезой, а не точным диагнозом.» и предложи один базовый drill из разрешённых.
- Объём 70–130 слов, без воды и без списков длиннее 2 пунктов."""

QUESTION_SETS = {
    "standard": [
        "Как мне улучшить наведение и реже промахиваться по дальним нотам?",
        "Что делать с жимками и стримами, пальцы залипают к концу карты?",
        "Почему я теряю точность и как выровнять тайминг?",
        "Разбери эту карту и скажи, что именно потренировать.",
    ],
    "mania": [
        "Как перестать зажиматься на джеках и длинных нотах?",
        "Почему руки работают неравномерно и крайние пальцы ошибаются?",
        "Что подтянуть в точности и тайминге на этой карте?",
        "Разбери эту карту и скажи, что именно потренировать.",
    ],
}


def _compact_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    meta = evidence.get("meta") or {}
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim")
    mania = evidence.get("mania")
    incidents = (evidence.get("critical_incidents") or [])[:3]
    out: dict[str, Any] = {
        "meta": {k: v for k, v in meta.items() if v is not None},
        "summary": {k: v for k, v in summary.items() if v is not None},
        "tapping": {k: v for k, v in tapping.items() if v is not None},
        "critical_incidents": [{k: v for k, v in it.items() if v is not None} for it in incidents],
    }
    if aim:
        out["aim"] = {k: v for k, v in aim.items() if v is not None}
    if mania:
        out["mania"] = {k: v for k, v in mania.items() if v is not None}
    return out


def _go_key() -> str:
    env_key = os.environ.get("SUBQ_API_KEY")
    if env_key:
        return env_key.strip()
    key_file = Path(os.environ.get("SUBQ_KEY_FILE", r"C:\Users\Anton\.config\osu-coach\dataset-key.txt"))
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    raise RuntimeError("OpenCode Go DataSet key is required (SUBQ_API_KEY or dataset-key.txt)")


def _call_subq(messages: list[dict[str, str]], *, timeout: float, retries: int) -> str:
    # OpenCode Go subscription endpoint; Beam Contributor is the default teacher model.
    base = os.environ.get("SUBQ_API_BASE", "https://opencode.ai/inference/go/openai/v1").rstrip("/")
    key = _go_key()
    model = os.environ.get("SUBQ_MODEL", "beam-contributor")
    url = base + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(os.environ.get("SUBQ_MAX_TOKENS", "2800")),
    }
    reasoning_effort = os.environ.get("SUBQ_REASONING_EFFORT", "auto").strip()
    if reasoning_effort == "auto":
        reasoning_effort = "" if "iceman" in model.lower() else "minimal"
    if reasoning_effort and reasoning_effort.lower() not in {"off", "none", "0"}:
        payload["reasoning_effort"] = reasoning_effort
    stream = os.environ.get("SUBQ_STREAM", "1") != "0"
    if stream:
        payload["stream"] = True
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
        "User-Agent": "opencode-coach-distiller/1.0",
        "x-opencode-session": os.environ.get("SUBQ_SESSION_ID", "ses_osu_coach_dataset_distill"),
    }
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if stream:
                    chunks: list[str] = []
                    for raw in resp:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        token = line[5:].strip()
                        if token == "[DONE]":
                            break
                        try:
                            obj = json.loads(token)
                        except Exception:
                            continue
                        delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
                        if isinstance(delta, str):
                            chunks.append(delta)
                    content = "".join(chunks)
                else:
                    body = json.loads(resp.read().decode("utf-8"))
                    content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("empty teacher content")
            # Contributors sometimes wrap text in markdown fences
            content = re.sub(r"^```(?:markdown|text)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE).strip()
            return content
        except urllib.error.HTTPError as exc:
            if attempt == retries - 1 or exc.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:160]}") from exc
            retry_after = 0.0
            try:
                retry_after = float(exc.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                retry_after = 0.0
            delay = max(retry_after, 30.0 if exc.code == 429 else 2.0 ** attempt * 2.0)
            time.sleep(min(180.0, delay))
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 + attempt * 2.0)
    raise RuntimeError("unreachable")


def generate_rows(
    *,
    evidence_dir: Path,
    output: Path,
    limit: int,
    questions_per_replay: int,
    resume: bool,
    registry_path: Path,
    workers: int = 4,
) -> dict[str, Any]:
    from b0_fallback import build_b0_answer  # type: ignore

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    done: set[tuple[str, str]] = set()
    if resume and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add((str(row.get("replay_id")), str(row.get("question"))))
            except Exception:
                continue

    files = sorted(evidence_dir.rglob("*.json.gz"))[: max(0, limit)]
    output.parent.mkdir(parents=True, exist_ok=True)
    timeout = float(os.environ.get("SUBQ_TIMEOUT", "120"))
    retries = max(1, int(os.environ.get("SUBQ_RETRIES", "3")))
    workers = max(1, int(os.environ.get("SUBQ_WORKERS", "4")))

    tasks: list[tuple[str, str, dict[str, Any], str, str]] = []
    skipped = 0
    for path in files:
        rid = path.name[: -len(".json.gz")]
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            evidence = json.load(fh)
        playmode = (evidence.get("meta") or {}).get("playmode") or "standard"
        allowed = [d["id"] for d in registry.get("drills", []) if d.get("playmode") == playmode]
        questions = QUESTION_SETS.get(playmode, QUESTION_SETS["standard"])[:questions_per_replay]
        compact = _compact_evidence(evidence)
        for question in questions:
            if (rid, question) in done:
                skipped += 1
                continue
            user = (
                f"Вопрос игрока: {question}\n"
                f"Режим: {playmode}\n"
                f"Разрешённые drill ID: {', '.join(allowed)}\n\n"
                f"coach_evidence.json:\n{json.dumps(compact, ensure_ascii=False, indent=2)}"
            )
            from root_causes import select_root_cause
            cause = select_root_cause(evidence, question)
            if cause:
                user += (
                    f"\n\nМеханизм из базы первопричин (используй как основу для «Почему так происходит», "
                    f"перескажи живым языком и привяжи к цифрам из evidence, не выдумывая новых): {cause['mechanism']}\n"
                    f"Рекомендуемое действие: {cause['action']}"
                )
            tasks.append((rid, question, evidence, playmode, user))

    import threading

    lock = threading.Lock()
    written = invalid = errors = 0
    out = output.open("a" if resume else "w", encoding="utf-8")

    def _process(task: tuple[str, str, dict[str, Any], str, str]) -> str:
        rid, question, evidence, playmode, user = task
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            text = _call_subq(messages, timeout=timeout, retries=retries)
            ok, reason = validate_coach_response(text, evidence, registry)
            if not ok:
                repair = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"Ответ отклонён проверкой: {reason}. Перепиши, строго соблюдая формат и не добавляя новых чисел."},
                ]
                text2 = _call_subq(repair, timeout=timeout, retries=retries)
                ok2, reason2 = validate_coach_response(text2, evidence, registry)
                if ok2:
                    text = text2
                else:
                    return f"invalid|{rid}|{reason2}"
            row = {
                "replay_id": rid,
                "playmode": playmode,
                "question": question,
                "evidence": evidence,
                "teacher_response": text,
                "provider": os.environ.get("SUBQ_MODEL", "beam-contributor"),
            }
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            return "ok"
        except Exception as exc:  # noqa: BLE001
            return f"error|{rid}|{exc}"

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, status in enumerate(pool.map(_process, tasks), 1):
                if status == "ok":
                    written += 1
                elif status.startswith("invalid|"):
                    invalid += 1
                    print("[invalid]", status, file=sys.stderr)
                else:
                    errors += 1
                    print("[error]", status, file=sys.stderr)
                if idx % 50 == 0:
                    print(f"[progress] {idx}/{len(tasks)} ok={written} invalid={invalid} errors={errors}", file=sys.stderr)
    finally:
        out.close()
    return {
        "input_files": len(files),
        "written": written,
        "invalid": invalid,
        "errors": errors,
        "skipped": skipped,
        "output": str(output),
        "provider": os.environ.get("SUBQ_MODEL", "beam-contributor"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", default="dataset/evidence")
    parser.add_argument("--output", default="training/v2/raw_subq_responses.jsonl")
    parser.add_argument("--limit", type=int, default=817)
    parser.add_argument("--questions-per-replay", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--drill-registry", default="training/v2/drill_registry.json")
    args = parser.parse_args()
    _go_key()  # fail fast if OpenCode Go DataSet key is missing
    result = generate_rows(
        evidence_dir=Path(args.evidence_dir),
        output=Path(args.output),
        limit=args.limit,
        questions_per_replay=args.questions_per_replay,
        resume=args.resume,
        registry_path=Path(args.drill_registry),
        workers=args.workers,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
