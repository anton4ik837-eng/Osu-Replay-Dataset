#!/usr/bin/env python3
"""Create review-only, time-aligned osu! coaching proposals from YouTube videos.

Pass 1 uses agentic navigation to classify the timeline. Pass 2 re-reads only
selected clips with static FPS sampling: explanations at 1 FPS, gameplay and
coach feedback at 15 FPS, and very short high-value clips at up to 30 FPS.
No training is started and no model weights are changed.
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
MAX_SEGMENTS = 24
MAX_DETAIL_CLIP_SECONDS = 45
MAX_30FPS_SECONDS = 12
SKILLS = {
    "aim", "timing", "rhythm", "streams", "bursts", "reading",
    "stamina", "consistency", "finger_control", "snap_aim", "general",
}
SEGMENT_TYPES = {"explanation", "gameplay", "coach_feedback", "mixed"}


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
    cleaned = re.sub(r"^\\s*```(?:json)?\\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\\s*```\\s*$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Gemini не вернул JSON-объект.")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Корень ответа Gemini должен быть JSON-объектом.")
    return value


def timestamp_seconds(value: str) -> float:
    parts = [float(part) for part in str(value).split(":")]
    if not 1 <= len(parts) <= 3 or any(part < 0 for part in parts):
        raise ValueError("Некорректная временная метка.")
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return total


def validate_segments(value: dict) -> list[dict]:
    raw_segments = value.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("В ответе сегментации нет массива segments.")
    if len(raw_segments) > MAX_SEGMENTS:
        raise ValueError(f"Слишком много сегментов: максимум {MAX_SEGMENTS}.")
    segments = []
    previous_start = -1.0
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, dict):
            raise ValueError(f"segments[{index}] должен быть объектом.")
        kind = str(raw.get("type", "")).strip().lower()
        if kind not in SEGMENT_TYPES:
            raise ValueError(f"Неизвестный тип сегмента {index}: {kind}.")
        start = float(raw.get("start_seconds", -1))
        end = float(raw.get("end_seconds", -1))
        if start < 0 or end <= start:
            raise ValueError(f"Некорректные границы сегмента {index}.")
        if start < previous_start:
            raise ValueError("Сегменты должны быть отсортированы по времени.")
        previous_start = start
        segments.append({
            "segment_id": f"seg_{index + 1:02d}",
            "type": kind,
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "summary": str(raw.get("summary", "")).strip()[:500],
            "related_gameplay_segment": str(raw.get("related_gameplay_segment", "")).strip()[:32],
        })
    return segments


def choose_fps(segment: dict, detail_fps: int = 15, max_fps: int = 30) -> int:
    duration = segment["end_seconds"] - segment["start_seconds"]
    if segment["type"] == "explanation":
        return 1
    if duration <= MAX_30FPS_SECONDS:
        return max_fps
    return detail_fps


def build_segment_inputs(video_url: str, segments: list[dict],
                         detail_fps: int = 15, max_fps: int = 30) -> tuple[list[dict], list[dict]]:
    inputs = []
    sampling = []
    for segment in segments:
        duration = segment["end_seconds"] - segment["start_seconds"]
        if duration > MAX_DETAIL_CLIP_SECONDS:
            # Bound context cost. The timeline classifier still preserves the
            # full segment; detailed inspection focuses on its first 45 seconds.
            end_seconds = segment["start_seconds"] + MAX_DETAIL_CLIP_SECONDS
        else:
            end_seconds = segment["end_seconds"]
        fps = choose_fps({**segment, "end_seconds": end_seconds}, detail_fps, max_fps)
        inputs.append({
            "type": "video",
            "uri": video_url,
            "processing": {
                "type": "static",
                "start_offset": f"{segment['start_seconds']}s",
                "end_offset": f"{end_seconds}s",
                "fps": fps,
            },
        })
        sampling.append({
            "segment_id": segment["segment_id"],
            "type": segment["type"],
            "fps": fps,
            "start_seconds": segment["start_seconds"],
            "end_seconds": round(end_seconds, 3),
        })
    return inputs, sampling


def validate_knowledge(value: dict, segments: list[dict] | None = None) -> dict:
    items = value.get("knowledge_items")
    if not isinstance(items, list):
        raise ValueError("В ответе нет массива knowledge_items.")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"Слишком много элементов: максимум {MAX_ITEMS}.")
    segment_by_id = {item["segment_id"]: item for item in (segments or [])}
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
        segment_id = str(item.get("segment_id", "")).strip()
        segment = segment_by_id.get(segment_id)
        if segment_id and not segment:
            raise ValueError(f"Элемент {index} ссылается на неизвестный сегмент.")
        normalized_item = {
            "timestamp": timestamp,
            "skill": skill,
            "concept": str(item.get("concept", "")).strip()[:240],
            "coach_claim": str(item.get("coach_claim", "")).strip()[:1200],
            "rationale": str(item.get("rationale", "")).strip()[:1200],
            "practical_application": str(item.get("practical_application", "")).strip()[:1200],
            "evidence_type": str(item.get("evidence_type", "spoken")).strip().lower(),
            "confidence": str(item.get("confidence", "medium")).strip().lower(),
            "segment_id": segment_id,
            "segment_type": segment["type"] if segment else str(item.get("segment_type", "explanation")),
            "related_gameplay_segment": str(item.get("related_gameplay_segment", "")).strip()[:32],
        }
        if not normalized_item["concept"] or not normalized_item["coach_claim"]:
            raise ValueError(f"В элементе {index} отсутствует concept или coach_claim.")
        if normalized_item["evidence_type"] not in {"spoken", "visual", "spoken_and_visual"}:
            normalized_item["evidence_type"] = "spoken"
        if normalized_item["confidence"] not in {"low", "medium", "high"}:
            normalized_item["confidence"] = "low"
        normalized.append(normalized_item)
    return {
        "video_title": str(value.get("video_title", "")).strip()[:300],
        "summary": str(value.get("summary", "")).strip()[:2000],
        "knowledge_items": normalized,
    }


def run_interaction(input_parts: list[dict], api_key: str, timeout_minutes: int = 45) -> dict:
    body = {"model": MODEL, "input": input_parts, "background": True}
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
    deadline = time.time() + timeout_minutes * 60
    while interaction.get("status") in {"in_progress", "queued"}:
        if not interaction_id:
            raise RuntimeError("Gemini вернул фоновую задачу без interaction id.")
        if time.time() >= deadline:
            raise TimeoutError(f"Gemini не завершил анализ за {timeout_minutes} минут.")
        time.sleep(5)
        poll = urllib.request.Request(
            API_URL + "/" + urllib.parse.quote(str(interaction_id), safe=""),
            headers={"x-goog-api-key": api_key},
        )
        with urllib.request.urlopen(poll, timeout=90) as response:
            interaction = json.loads(response.read().decode("utf-8"))
    if interaction.get("status") in {"failed", "cancelled"}:
        raise RuntimeError("Gemini завершил анализ со статусом: " + str(interaction.get("status")))
    return interaction


def classify_timeline(video_url: str, api_key: str) -> dict:
    prompt = """
Ты классифицируешь обучающее видео по osu! по временным отрезкам. Верни только JSON:
{
  "video_title": "название или описание",
  "summary": "краткое резюме",
  "segments": [
    {
      "type": "explanation|gameplay|coach_feedback|mixed",
      "start_seconds": 0,
      "end_seconds": 20,
      "summary": "что происходит в этом интервале",
      "related_gameplay_segment": "seg_01 или пустая строка"
    }
  ]
}
Правила:
- explanation: коуч объясняет механику/технику, не разбирая только что сыгранный конкретный эпизод.
- gameplay: ученик играет; выделяй отдельные игровые отрезки.
- coach_feedback: коуч после игры разбирает конкретный результат или ошибку ученика.
- mixed: речь коуча идёт одновременно с показом игры и оба потока важны.
- Сначала выделяй игровые эпизоды, затем связывай последующий coach_feedback с соответствующим gameplay через related_gameplay_segment.
- Если точную связь установить нельзя, оставляй related_gameplay_segment пустым.
- Сегменты должны идти по времени, не перекрываться, быть максимально содержательными, обычно 5–90 секунд.
- Не создавай множество микросегментов: максимум 24.
- Временные границы указывай в секундах от начала видео.
- Не делай выводов о точном BPM, UR, hit error или тайминге по видео.
- Не выдумывай содержание. Если тип неясен, используй mixed и низкую уверенность в последующем анализе.
""".strip()
    interaction = run_interaction([
        {"type": "video", "uri": video_url, "processing": "agentic"},
        {"type": "text", "text": prompt},
    ], api_key)
    raw = parse_json_text(extract_output_text(interaction))
    return {
        "video_title": str(raw.get("video_title", "")).strip()[:300],
        "summary": str(raw.get("summary", "")).strip()[:2000],
        "segments": validate_segments(raw),
    }


def inspect_segments(video_url: str, api_key: str, timeline: dict,
                     detail_fps: int = 15, max_fps: int = 30) -> dict:
    segments = timeline["segments"]
    if not segments:
        return {"video_title": timeline["video_title"], "summary": timeline["summary"],
                "segments": [], "sampling": [], "knowledge_items": []}
    video_parts, sampling = build_segment_inputs(video_url, segments, detail_fps, max_fps)
    manifest = "\n".join(
        f"{i + 1}. {s['segment_id']} | {s['type']} | {s['start_seconds']}-{s['end_seconds']} sec | {s['fps']} FPS"
        for i, s in enumerate(sampling)
    )
    prompt = f"""
Проанализируй перечисленные видеофрагменты в указанном порядке. Каждый video input
соответствует одной строке манифеста. Верни только JSON:
{{
  "knowledge_items": [
    {{
      "timestamp": "MM:SS",
      "segment_id": "seg_01",
      "segment_type": "gameplay|coach_feedback|explanation|mixed",
      "related_gameplay_segment": "seg_01 или пусто",
      "skill": "aim|timing|rhythm|streams|bursts|reading|stamina|consistency|finger_control|snap_aim|general",
      "concept": "короткое название",
      "coach_claim": "краткий пересказ сказанного коучером",
      "rationale": "почему это ошибка/совет, только если это объяснено",
      "practical_application": "упражнение или применение, только если оно присутствует",
      "evidence_type": "spoken|visual|spoken_and_visual",
      "confidence": "low|medium|high"
    }}
  ]
}}
Манифест фрагментов:
{manifest}

Правила:
- Связывай coach_feedback с gameplay только если содержание и порядок явно подтверждают связь.
- Разделяй то, что ученик реально сделал, и то, что коуч лишь предполагает.
- Из gameplay извлекай только наблюдаемые визуальные факты; не выдумывай нажатия, UR, hit error или BPM.
- Из coach_feedback извлекай объяснение коучера и указывай соответствующий gameplay ID, если связь подтверждена.
- Из explanation извлекай общие советы, не приписывая их конкретному ученику.
- Не копируй длинные фрагменты речи; используй краткий пересказ.
- Если фрагмент не содержит полезного знания, не создавай элемент.
- Временная метка должна быть абсолютной от начала исходного видео, а не от начала клипа.
- Уровень confidence снижай, если интерфейс/курсор/речь неразборчивы.
""".strip()
    interaction = run_interaction(video_parts + [{"type": "text", "text": prompt}], api_key)
    raw = parse_json_text(extract_output_text(interaction))
    normalized = validate_knowledge(raw, segments)
    return {
        "video_title": timeline["video_title"],
        "summary": timeline["summary"],
        "segments": segments,
        "sampling": sampling,
        "knowledge_items": normalized["knowledge_items"],
    }


def call_gemini(video_url: str, api_key: str, detail_fps: int = 15, max_fps: int = 30) -> dict:
    timeline = classify_timeline(video_url, api_key)
    return inspect_segments(video_url, api_key, timeline, detail_fps, max_fps)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-url", required=True)
    parser.add_argument("--output-dir", default="labels/coach_video_proposals")
    parser.add_argument("--detail-fps", type=int, choices=(15,), default=15)
    parser.add_argument("--max-fps", type=int, choices=(15, 30), default=30)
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
        result = call_gemini(args.video_url, api_key, args.detail_fps, args.max_fps)
        payload = {
            "schema_version": 2,
            "status": "pending_review",
            "source": {"platform": "youtube", "video_id": video_id, "url": args.video_url, "usage_permission": True},
            "model": MODEL,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "video_title": result["video_title"],
            "summary": result["summary"],
            "segments": result["segments"],
            "sampling": result["sampling"],
            "knowledge_items": result["knowledge_items"],
            "review_note": "AI proposal only. Not trusted training data until human review and approval.",
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Created {output_path}: {len(result['segments'])} segments, "
              f"{len(result['knowledge_items'])} review item(s).")
        return 0
    except Exception as exc:
        print(f"Video analysis failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
