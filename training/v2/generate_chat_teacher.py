"""Generate short Russian chat/small-talk teacher examples via OpenCode Go."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ENDPOINT = os.environ.get("SUBQ_API_BASE", "https://opencode.ai/inference/go/openai/v1").rstrip("/") + "/chat/completions"
MODEL = os.environ.get("SUBQ_MODEL", "beam-contributor")
KEY_FILE = Path(os.environ.get("SUBQ_KEY_FILE", r"C:\Users\Anton\.config\osu-coach\dataset-key.txt"))
SESSION_ID = os.environ.get("SUBQ_SESSION_ID", "ses_osu_coach_chat_distill")

SYSTEM = (
    "Ты — дружелюбный короткий чат-тренер по osu!. Отвечай ТОЛЬКО на русском, живо и по-человечески, "
    "одним-двумя короткими предложениями (до 250 символов). "
    "Никогда не используй @упоминания, теги вроде @1/@2/<@, markdown-заголовки, жирные секции, "
    " drill ID (D-STD-*, D-MN-*), любые числа или выдуманные факты о картах и статистике. "
    "Если для содержательного разбора нужен реплей или метрики, скажи об этом одним коротким предложением "
    "и предложи прислать скор, не выдумывая данных. На приветствия отвечай просто и тепло, без разборов."
)

GREETINGS = [
    "Привет", "Привет!", "Здравствуй", "Здравствуйте", "Добрый вечер", "Доброе утро", "Добрый день",
    "Йо", "Хай", "Привет, как дела?", "Как дела?", "Как ты?", "Что нового?", "Давай знакомиться",
    "Я новичок, привет", "Привет, я снова тут", "Спасибо", "Спасибо, помогло", "Благодарю",
    "До встречи", "Пока", "Увидимся позже", "Хорошего дня", "Спокойной ночи", "Отдыхай",
    "Кто ты?", "Как тебя зовут?", "Что ты умеешь?", "Что ты за бот?", "Расскажи о себе коротко",
    "Ты ИИ?", "Ты настоящий тренер?", "Можешь помочь с osu?", "С чего начать?", "Помоги мне",
    "Давай тренироваться", "Настроен на тренировку", "Я устал", "Сегодня лень", "Мне нужна мотивация",
    "Подбодри меня", "Как настроение?", "Чё как?", "Как life?", "Всё нормально", "Отлично",
]
OSU_CHAT = [
    "Что такое жимка в osu?", "Что значит стримы?", "Что такое аим?", "Чем отличается aim от reading?",
    "Как понять, что я зажимаюсь?", "Почему я рано жму стримы?", "Как обычно тренируют жимку?",
    "Сколько времени тренировать в день?", "Нужно ли разминаться перед игрой?", "Как не уставать на long stream?",
    "Что значит UR?", "Что такое оффсет?", "Что такое early и late?", "Как читать паттерны?",
    "Почему я теряю комбо на концах карт?", "Как перестать паниковать на плотных участках?",
    "Как улучшить точность?", "Что важнее: скорость или точность?", "Стоит ли играть на HR?",
    "Что даёт HD?", "Нужно ли менять сенс?", "Как подобрать клавиши для mania?", "Что такое LN?",
    "Что такое джеки?", "Как перестать зажиматься в mania?", "Как тренировать крайние пальцы?",
    "Почему в mania руки не синхронизируются?", "Что такое hand balance?", "Как играть плотные карты?",
    "С чего начать новичку в osu!standard?", "С чего начать новичку в osu!mania?",
    "Как выбрать карту для тренировки?", "Стоит ли играть только сложные карты?",
    "Как часто надо отдыхать?", "Что делать после серии промахов?", "Как не тильтовать?",
    "Как отслеживать прогресс?", "Что посмотреть после разбора реплея?", "Пришли упражнение на сегодня",
    "Дай короткий совет по стримам", "Дай короткий совет по наведению", "Дай совет по таймингу",
    "Как понять, что проблема в чтении, а не в пальцах?", "Что делать, если пальцы не успевают?",
    "Как тренировать стабильность?", "Почему на разминке получается, а в матче нет?",
    "Сколько карт играть за подход?", "Нужно ли играть без модов?", "Как вернуть форму после перерыва?",
]
FOLLOWUPS = [
    "А если коротко?", "Объясни проще", "Можешь ещё короче?", "А что делать прямо сейчас?",
    "Спасибо, а про жимку?", "А про наведение?", "А про mania?", "А если я новичок?",
    "Дай один совет", "Без воды, пожалуйста", "Так, а по делу?", "Понятно, спасибо!",
    "А можно пример?", "А когда пришли реплей, что будет?", "Как я тебе реплей sending?",
    "Попробую сегодня", "Записал, спасибо", "Проверю на тренировке", "Возвращаюсь позже",
]
PROMPTS = GREETINGS + OSU_CHAT + FOLLOWUPS

BAD_NUM = re.compile(r"\d")
BAD_MENTION = re.compile(r"@\d|<@|@everyone|@here")
BAD_DRILL = re.compile(r"D-(?:STD|MN)-[A-Z]+-\d{2}", re.I)
BAD_HEAD = re.compile(r"\*\*|\bВердикт:|\bДоказательства:")


def _key() -> str:
    env_key = os.environ.get("SUBQ_API_KEY")
    if env_key:
        return env_key.strip()
    if not KEY_FILE.is_file():
        raise SystemExit(f"missing key file: {KEY_FILE}")
    return KEY_FILE.read_text(encoding="utf-8").strip()


def _call(question: str, key: str, retries: int = 3, timeout: float = 120.0) -> str:
    body_request = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        "max_tokens": int(os.environ.get("SUBQ_CHAT_MAX_TOKENS", "700")),
    }
    reasoning_effort = os.environ.get("SUBQ_REASONING_EFFORT", "auto").strip()
    if reasoning_effort == "auto":
        reasoning_effort = "" if "iceman" in MODEL.lower() else "minimal"
    if reasoning_effort and reasoning_effort.lower() not in {"off", "none", "0"}:
        body_request["reasoning_effort"] = reasoning_effort
    stream = os.environ.get("SUBQ_STREAM", "1") != "0"
    if stream:
        body_request["stream"] = True
    payload = json.dumps(body_request, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
        "User-Agent": "opencode-coach-chat-distiller/1.0",
        "x-opencode-session": SESSION_ID,
    }
    for attempt in range(retries):
        req = urllib.request.Request(ENDPOINT, data=payload, headers=headers)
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
                    text = "".join(chunks)
                else:
                    body = json.loads(resp.read().decode("utf-8"))
                    text = (body.get("choices") or [{}])[0].get("message", {}).get("content")
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("empty teacher content")
            return text.strip().strip("`").strip()
        except urllib.error.HTTPError as exc:
            if attempt == retries - 1 or exc.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:160]}") from exc
            try:
                retry_after = float(exc.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                retry_after = 0.0
            time.sleep(min(180.0, max(retry_after, 30.0 if exc.code == 429 else 2.0 ** attempt * 2.0)))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 + attempt * 2.0)
    raise RuntimeError("unreachable")


def _valid(text: str) -> bool:
    if not text or len(text) > 300:
        return False
    if BAD_NUM.search(text) or BAD_MENTION.search(text) or BAD_DRILL.search(text) or BAD_HEAD.search(text):
        return False
    if not re.search(r"[А-Яа-яЁё]{3,}", text):
        return False
    return True


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="training/v2/raw_chat_teacher.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    key = _key()
    out = Path(args.output)
    prompts = PROMPTS[: args.limit] if args.limit else PROMPTS
    rows: list[dict[str, str]] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_call, q, key): q for q in prompts}
        for fut in as_completed(futures):
            q = futures[fut]
            try:
                answer = fut.result()
                if _valid(answer):
                    rows.append({"kind": "chat", "question": q, "teacher_response": answer})
                else:
                    errors += 1
            except Exception:
                errors += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"prompts": len(prompts), "written": len(rows), "rejected": errors, "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
