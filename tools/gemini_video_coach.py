#!/usr/bin/env python3
"""Create review-only osu! coaching knowledge proposals from public YouTube videos.

The output is intentionally not consumed by model training. A human must review
and approve each proposal before it can become trusted training material.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MODEL = os.getenv("GEMINI_VIDEO_MODEL", "gemini-3.8-flash")
API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MAX_ITEMS = 100
SKILLS = {
    "aim", "timing", "rhythm", "streams", "bursts", "reading",
    "stamina", "consistency", "finger_control", "snap_aim", "general",
}


def youtube_video_id(value: str) -> str:
    parsed = urllib.parse.urlparse(value.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in {
        "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"
    }:
        raise ValueError("Укажи публичную HTTPS-ссылку на YouTube.")
    if host.endswith("youtu.be"):
        video_id = parsed.path.strip("/").split("/")[0]
    else:
        parts = [part for part in parsed.path.split("/") if part]
        if parsed.path == "/watch":
            video_id = (urllib.parse.parse_qs(parsed.query).get("v") or [""])[0]
        elif len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            video_id = parts[1]
        else:
            video_id = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        raise ValueError("Не удалось определить корректный ID YouTube-видео.")
    return video_id


def extract_output_text(response: dict) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    chunks = []
    for step in response.get("steps", []) or []:
        for content in step.get("content", []) or []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    if chunks:
        return "\n".join(chunks).strip()
    raise ValueError("Gemini вернул ответ без текстового содержимого.")


def parse_json_text(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Gemini не вернул JSON-объект.")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Корень ответа Gemini должен быть JSON-объектом.")
    return value


def validate_knowledge(value: dict) -> dict:
    items = value.get("knowledge_items")
    if not isinstance(items, list):
        raise ValueError("В ответе нет массива knowledge_items.")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"Слишком много элементов: максимум {MAX_ITEMS}.")
    normalized = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"knowledge_items[{index}] должен быть объектом.")
        skill = str(item.get("skill", "general")).strip().lower()
        if skill not in SKILLS:
            skill = "general"
        timestamp = str(item.get("timestamp", "")).strip()
        if not re.fullmatch(r"(?:\d{1,2}:)?\d{1,2}:\d{2}", timestamp):
            raise ValueError(f"Некорректная временная метка в элементе {index}.")
        normalized.append({
            "timestamp": timestamp,
            "skill": skill,
            "concept": str(item.get("concept", "")).strip()[:240],
            "coach_claim": str(item.get("coach_claim", "")).strip()[:1200],
            "rationale": str(item.get("rationale", "")).strip()[:1200],
            "practical_application": str(item.get("practical_application", "")).strip()[:1200],
            "evidence_type": str(item.get("evidence_type", "spoken")).strip().lower(),
            "confidence": str(item.get("confidence", "medium")).strip().lower(),
        })
        current = normalized[-1]
        if not current["concept"] or not current["coach_claim"]:
            raise ValueError(f"В элементе {index} отсутствует concept или coach_claim.")
        if current["evidence_type"] not in {"spoken", "visual", "spoken_and_visual"}:
            current["evidence_type"] = "spoken"
        if current["confidence"] not in {"low", "medium", "high"}:
            current["confidence"] = "low"
    return {
        "video_title": str(value.get("video_title", "")).strip()[:300],
        "summary": str(value.get("summary", "")).strip()[:2000],
        "knowledge_items": normalized,
    }


def call_gemini(video_url: str, api_key: str) -> dict:
    prompt = """
Ты анализируешь обучающее видео по osu! для создания проверяемой базы знаний Replay Coach.
Извлекай только конкретные советы, объяснения механик, типичные ошибки, причины и упражнения,
которые действительно присутствуют в видео. Не додумывай отсутствующие факты.

Верни только JSON следующей формы:
{
  "video_title": "название или краткое описание",
  "summary": "краткое резюме видео",
  "knowledge_items": [
    {
      "timestamp": "MM:SS",
      "skill": "aim|timing|rhythm|streams|bursts|reading|stamina|consistency|finger_control|snap_aim|general",
      "concept": "короткое название концепции",
      "coach_claim": "точный по смыслу пересказ совета коучера своими словами",
      "rationale": "объяснение причины, только если она дана в видео",
      "practical_application": "упражнение или применение, только если оно дано или прямо следует из объяснения",
      "evidence_type": "spoken|visual|spoken_and_visual",
      "confidence": "low|medium|high"
    }
  ]
}

Правила:
- Временная метка должна указывать момент, где объяснение начинается или демонстрируется.
- Не выдумывай цитаты. Не копируй длинные фрагменты речи дословно: делай краткий пересказ.
- Разделяй то, что коуч прямо говорит, и то, что видно на экране.
- Не делай выводов о точном BPM, UR, hit error или тайминге по редким кадрам.
- Если визуальное доказательство неразборчиво, укажи confidence=low.
- Не превращай личное мнение коучера в универсальный закон.
- Не добавляй советы, не относящиеся к osu!.
- Если полезных конкретных знаний нет, верни knowledge_items как пустой массив.
""".strip()
    body = {
        "model": MODEL,
        "input": [
            {"type": "video", "uri": video_url, "processing": "agentic"},
            {"type": "text", "text": prompt},
        ],
        "background": True,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            interaction = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(3000).decode("utf-8", "replace")
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from None

    interaction_id = interaction.get("id")
    deadline = time.time() + 45 * 60
    while interaction.get("status") in {"in_progress", "queued"}:
        if not interaction_id:
            raise RuntimeError("Gemini вернул фоновую задачу без interaction id.")
        if time.time() >= deadline:
            raise TimeoutError("Gemini не завершил анализ за 45 минут.")
        time.sleep(5)
        poll = urllib.request.Request(
            API_URL + "/" + urllib.parse.quote(str(interaction_id), safe=""),
            headers={"x-goog-api-key": api_key},
        )
        with urllib.request.urlopen(poll, timeout=90) as response:
            interaction = json.loads(response.read().decode("utf-8"))
    if interaction.get("status") in {"failed", "cancelled"}:
        raise RuntimeError("Gemini завершил анализ со статусом: " + str(interaction.get("status")))
    return validate_knowledge(parse_json_text(extract_output_text(interaction)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-url", required=True)
    parser.add_argument("--output-dir", default="labels/coach_video_proposals")
    parser.add_argument("--usage-permission-confirmed", action="store_true")
    args = parser.parse_args()
    if not args.usage_permission_confirmed:
        raise SystemExit("Confirm that you own the video or have explicit creator permission for ML training use.")
    api_key = os.getenv("GEMINI_TRAINING_KEY_3", "").strip()
    if not api_key:
        raise SystemExit("GitHub secret GEMINI_TRAINING_KEY_3 is not configured.")
    try:
        video_id = youtube_video_id(args.video_url)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{video_id}.json"
        if output_path.exists():
            raise FileExistsError(f"Proposal already exists: {output_path}")
        result = call_gemini(args.video_url, api_key)
        payload = {
            "schema_version": 1,
            "status": "pending_review",
            "source": {"platform": "youtube", "video_id": video_id, "url": args.video_url, "usage_permission": True},
            "model": MODEL,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "video_title": result["video_title"],
            "summary": result["summary"],
            "knowledge_items": result["knowledge_items"],
            "review_note": "AI proposal only. Not trusted training data until human review and approval.",
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Created {output_path} with {len(result['knowledge_items'])} review item(s).")
        return 0
    except Exception as exc:
        print(f"Video analysis failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
