from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from b0_fallback import DRILL_BY_TAG, TAG_REASON, _dominant_tag, _fmt, _missing, _verdict
from contract_validator import _allowed_numbers, validate_coach_response
from compositional_grammar import build_compositional_grammar
from human_answer import build_human_grammar

# free (default): the trained 1.5B model writes its own response from compact evidence,
# guarded by contract_validator + root-cause KB. Unavailable B1 fails closed.
# compositional: legacy GBNF template assembly; finite: two canned replies.
DECODE_MODE = os.environ.get("COACH_V2_DECODE", "free").lower()

DEFAULT_REGISTRY = Path(__file__).with_name("drill_registry.json")
DEFAULT_PROMPT = Path(__file__).with_name("coach_v2_prompt.md")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GGUF = REPO_ROOT / "models" / "v2" / "coach-v2-1p5b-morning-q4.gguf"

NORMAL_PRIORITY_CLASS = 0x00000020
CREATE_NO_WINDOW = 0x08000000
DEFAULT_THREADS = 2
DEFAULT_MAX_CONTEXT = 2048
DEFAULT_MAX_OUTPUT = 768
DEFAULT_TEMPERATURE = 0.2


def _load_prompt(path: str | Path | None = None) -> str:
    p = Path(path) if path else DEFAULT_PROMPT
    return p.read_text(encoding="utf-8")


def _load_registry(path: str | Path | dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(path, dict):
        return path
    p = Path(path) if path else DEFAULT_REGISTRY
    return json.loads(p.read_text(encoding="utf-8"))


def _compact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_compact(v) for v in value]
    return value


MODE_HINTS = {
    "standard": "Режим standard: попадание курсором, точность наведения, чтение паттерна, тайминг нажатий, выносливость.",
    "mania": "Режим mania: колонки, длинные ноты, удержание и отпускание, джеки, баланс рук, тайминг и точность по нотам.",
}


def _build_messages(evidence: dict[str, Any], question: str | None, registry: dict[str, Any], prompt_text: str) -> list[dict[str, str]]:
    playmode = (evidence.get("meta") or {}).get("playmode")
    allowed = [d["id"] for d in registry.get("drills", []) if d.get("playmode") == playmode]
    system = prompt_text.strip()
    if playmode in MODE_HINTS:
        system += "\n\n" + MODE_HINTS[playmode]
    user = (
        f"Вопрос: {question or 'Разбери этот скор и дай конкретный план.'}\n\n"
        f"Разрешённые drill ID: {', '.join(allowed)}\n\n"
        f"coach_evidence.json:\n{json.dumps(_compact(evidence), ensure_ascii=False, separators=(',', ':'))}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _human_facts_digest(evidence: dict[str, Any], registry: dict[str, Any]) -> tuple[str, list[str]]:
    meta = evidence.get("meta") or {}
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    incidents = evidence.get("critical_incidents") or []
    mode = meta.get("playmode")
    drills = [
        d["id"]
        for d in registry.get("drills", [])
        if d.get("playmode") == mode
    ]
    lines: list[str] = []
    map_part = _fmt(meta.get("map_name"))
    if meta.get("map_version"):
        map_part += f" [{_fmt(meta.get('map_version'))}]"
    if meta.get("map_name"):
        lines.append(f"Карта: {map_part}")
    lines.append(
        f"Режим: {_fmt(mode)}, реплеев: {_fmt(meta.get('replay_count') or 1)}, "
        f"моды: {_fmt(meta.get('mod_str'))}, BPM: {_fmt(meta.get('bpm'))}, "
        f"плотность: {_fmt(meta.get('density'))} нот/с, звёзд: {_fmt(meta.get('star_rating'))}."
    )
    acc = summary.get("accuracy")
    acc_text = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else _fmt(acc)
    lines.append(
        f"Результат: точность {acc_text}, промахов {_fmt(summary.get('count_miss'))}, "
        f"комбо {_fmt(summary.get('combo'))} из {_fmt(summary.get('max_combo'))}, UR {_fmt(summary.get('ur'))}."
    )
    lines.append(
        f"Тайминг: средний offset {_fmt(tapping.get('mean_offset_ms'))} мс, "
        f"разброс {_fmt(tapping.get('std_dev_ms'))} мс, смещение {_fmt(tapping.get('bias'))}, "
        f"выносливость {_fmt(tapping.get('stamina_decay_slope'))}."
    )
    if mode == "standard":
        lines.append(
            f"Наведение: ошибка {_fmt(aim.get('avg_snap_error_px'))} px, "
            f"перелёт {_fmt(aim.get('overshoot_ratio'))}, недолёт {_fmt(aim.get('undershoot_ratio'))}."
        )
    elif mode == "mania":
        cb = mania.get("column_bias_ms")
        cb_text = ", ".join(_fmt(v) for v in cb if v is not None) if isinstance(cb, list) else _fmt(cb)
        lines.append(
            f"Mania: клавиш {_fmt(mania.get('key_count'))}, смещение колонок {cb_text or 'нет'} мс, "
            f"отпускание LN {_fmt(mania.get('ln_release_mean_offset_ms'))} мс, "
            f"баланс рук {_fmt(mania.get('hand_balance_ratio'))}."
        )
    for item in incidents[:2]:
        if mode == "mania":
            lines.append(
                f"Инцидент: {_fmt(item.get('time_ms'))} мс, колонка {_fmt(item.get('column'))}, "
                f"{_fmt(item.get('object_type'))}, тег {_fmt(item.get('auto_tag'))}, "
                f"оценка {_fmt(item.get('judgement'))}, offset {_fmt(item.get('offset_ms'))} мс."
            )
        else:
            lines.append(
                f"Инцидент: {_fmt(item.get('time_ms'))} мс, {_fmt(item.get('object_type'))}, "
                f"тег {_fmt(item.get('auto_tag'))}, оценка {_fmt(item.get('judgement'))}, "
                f"курсор {_fmt(item.get('cursor_distance_px'))} px при радиусе {_fmt(item.get('hit_radius_px'))} px, "
                f"offset {_fmt(item.get('offset_ms'))} мс."
            )
    return "\n".join(lines), drills


def _build_human_free_messages(evidence, question, registry):
    """Match train_sft._row_to_messages exactly (coach_v2_prompt.md + full evidence)."""
    import json
    from pathlib import Path

    prompt_path = Path(os.environ.get("COACH_V2_PROMPT", "training/v2/human_system_prompt.md"))
    if not prompt_path.is_file():
        prompt_path = Path(__file__).resolve().parent / "human_system_prompt.md"
    system = prompt_path.read_text(encoding="utf-8").strip()
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode") or "standard"
    allowed = [d["id"] for d in (registry.get("drills") or []) if d.get("playmode") == playmode]
    q = question or "Разбери этот скор и дай конкретный план."
    user = (
        f"Вопрос: {q}\n\n"
        f"Разрешённые drill ID: {', '.join(allowed)}\n\n"
        f"coach_evidence.json:\n{json.dumps(evidence, ensure_ascii=False, indent=2)}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

FREE_SYSTEM = (
    "Ты — тренер по osu!. Отвечай по-русски живо и коротко, без @упоминаний и выдуманных чисел: "
    "все числа бери дословно из evidence. Весь ответ — не более 5 предложений: "
    "1-2 факта, 1-2 предложения на причину и одна строка упражнения. Закончи на упражнении: "
    "никаких прощальных советов вроде «потренируй пару подходов», не повторяй одну мысль двумя способами.\n"
    "Вопрос задаёт фокус, но не доказывает диагноз: направление тайминга определяй по tapping.bias и mean_offset_ms. "
    "Если метрики противоречат вопросу, прямо скажи где; если bias balanced или метрики нет, не пиши про early/late.\n"
    "Не называй технические поля evidence и английские теги; переводи числа в обычную речь. "
    "Без клише «не X, а Y», без общих слов «стабильность», «реакция», «подтянуть» без числа рядом. "
    "Разные вопросы требуют разных слов и разных упражнений.\n"
    "Выбирай упражнение под вопрос: "
    "стримы/ранний жим/залипание/техно → D-STD-TAP-01, промахи по дальним нотам/аим → D-STD-AIM-01 или D-STD-AIM-02, "
    "чтение плотных паттернов → D-STD-READ-01, ровный тайминг/точность → D-STD-RHY-01; "
    "на общий вопрос (разминка, как тренироваться, разбери плей) бери дриль по главной проблеме в метриках, "
    "а не по умолчанию.\n"
    "Формат:\n**Про <тема>:** факты из evidence\n\n"
    "**Почему так происходит:** конкретный механизм ошибки\n\n"
    "**Что делать:**\n- **<DRILL_ID>**: конкретное действие одним предложением с точкой в конце\n"
    "Правила: для osu!standard не упоминай колонки, джеки, длинные ноты; "
    "для osu!mania не упоминай курсор, мышь, сенс, аим. "
    "Уважай стиль нажатий игрока: при сингл-тапе или если он не хочет альт, "
    "не советуй чередование и смену схемы — работай с ровным счётом и комфортным темпом рабочего пальца. "
    "Никогда не советуй метроном и не пиши «под метроном»: тренируйся на реальных картах "
    "с высоким OD и ровным паттерном, ловя момент нажатия по нотам карты."
)


def _build_compact_free_messages(evidence, question, registry):
    """Small prompt so CPU inference fits the live deadline."""
    import json

    meta = evidence.get("meta") or {}
    mode = meta.get("playmode") or "standard"
    allowed = [d["id"] for d in (registry.get("drills") or []) if d.get("playmode") == mode]
    compact = {
        "meta": {k: v for k, v in meta.items() if v is not None},
        "summary": {k: v for k, v in (evidence.get("summary") or {}).items() if v is not None},
        "tapping": {k: v for k, v in (evidence.get("tapping") or {}).items() if v is not None},
        "aim": {k: v for k, v in (evidence.get("aim") or {}).items() if v is not None} if mode == "standard" else None,
        "mania": {k: v for k, v in (evidence.get("mania") or {}).items() if v is not None} if mode == "mania" else None,
        "critical_incidents": [
            {k: v for k, v in it.items() if v is not None}
            for it in (evidence.get("critical_incidents") or [])[:3]
        ],
    }
    focus_note = (
        "Цифры ниже посчитаны только по нужному фрагменту карты под вопрос, а не по всему плею.\n"
        if meta.get("focus_window_ms") else ""
    )
    from root_causes import single_tap_style
    style_note = (
        "Игрок играет сингл-тапом или не хочет переходить на альт: "
        "не предлагай чередование, дай совет по ровному счёту и темпу рабочего пальца.\n"
        if single_tap_style(evidence, question) else ""
    )
    user = (
        f"Вопрос: {question or 'Разбери этот скор и дай конкретный план.'}\n"
        f"{focus_note}{style_note}"
        f"Разрешённые drill ID: {', '.join(allowed)}\n"
        f"evidence: {json.dumps({k: v for k, v in compact.items() if v is not None}, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": FREE_SYSTEM},
        {"role": "user", "content": user},
    ]


def _messages_to_prompt(messages: list[dict[str, str]]) -> str:
    # simple prompt format for llama-cli fallback; chat-template models may still work via instruct text
    parts: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip()
        content = (msg.get("content") or "").strip()
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def build_grammar(registry: dict[str, Any], playmode: str | None, evidence: dict[str, Any] | None = None) -> str:
    """GBNF grammar forcing the v2 response contract, registry drill IDs,
    and (when evidence is given) evidence-grounded numeric tokens."""
    drills = [d["id"] for d in registry.get("drills", []) if d.get("playmode") == playmode]
    if not drills:
        drills = [d["id"] for d in registry.get("drills", [])]
    drill_rule = " | ".join(f'"{d}"' for d in drills)
    if evidence is not None:
        import re

        registry_map = {d["id"]: d for d in registry.get("drills", [])}
        allowed = _allowed_numbers(evidence, registry_map) | {"300", "100", "50"}
        numeric = sorted(
            (s for s in allowed if re.fullmatch(r"-?\d+(?:[.,]\d+)?%?", s)),
            key=lambda s: (-len(s), s),
        )[:120]
        plain = "[^\\n0-9\\uFF10-\\uFF19\\u0660-\\u0669]"
        evnum_rule = f'evnum ::= {" | ".join(f"{s!r}".replace(chr(39), chr(34)) for s in numeric)}\n' if numeric else ""
        evtext_rule = (
            "evtext ::= chunk evpart\n"
            "evpart ::= evnum chunk evpart | evnum | \"\"\n"
            "chunk ::= plain{1,48}\n"
            f"plain ::= {plain}\n"
        ) if numeric else "evtext ::= tchar{1,64}\n"
        text_rule = "text ::= tchar{1,64}\ntchar ::= [^\\n0-9.,\\uFF10-\\uFF19\\u0660-\\u0669]\n"
    else:
        evnum_rule = ""
        evtext_rule = "evtext ::= tchar{1,64}\n"
        text_rule = "text ::= tchar{1,64}\ntchar ::= [^\\n]\n"
    return (
        "root ::= verdict nl evheader nl evbullets why nl drillline nl conf nl?\n"
        'verdict ::= "Вердикт:" sp text\n'
        'evheader ::= "Доказательства:"\n'
        "evbullets ::= evbullet evbullet | evbullet evbullet evbullet\n"
        'evbullet ::= "- " evtext nl\n'
        'why ::= "Почему:" sp text\n'
        'drillline ::= "Упражнение: " drill optdesc\n'
        "optdesc ::= (sp dash sp text)?\n"
        f"drill ::= {drill_rule}\n"
        'conf ::= "Уверенность: " ("Высокая" | "Средняя" | "Низкая" | "Недостаточно данных")\n'
        + text_rule
        + evtext_rule
        + evnum_rule
        + 'sp ::= " "\n'
        'dash ::= "-" | "–" | "—"\n'
        'nl ::= "\\n"\n'
    )


def _g(text: Any) -> str:
    """Escape a literal into a GBNF quoted string."""
    clean = str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")
    return '"' + clean + '"'


def build_strict_grammar(evidence: dict[str, Any], registry: dict[str, Any]) -> str:
    """Finite, fully evidence-grounded GBNF for small CPU models.

    Every verdict, evidence bullet, causal explanation and drill description is
    generated from the evidence JSON / drill registry, so B1 cannot invent
    numbers, metrics or mode-forbidden terms. The model still chooses which
    grounded facts, tag explanation, drill and confidence to emit.
    """
    playmode = (evidence.get("meta") or {}).get("playmode")
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    incidents = evidence.get("critical_incidents") or []
    fmt = _fmt

    tags = [i.get("auto_tag") for i in incidents if i.get("auto_tag")]
    dominant = _dominant_tag(incidents)
    tag_set = sorted(set(tags + ([dominant] if dominant else [])))

    bullets = [
        f"accuracy={fmt(summary.get('accuracy'))}, miss={fmt(summary.get('count_miss'))}, "
        f"combo={fmt(summary.get('combo'))}/{fmt(summary.get('max_combo'))}, UR={fmt(summary.get('ur'))}.",
        f"timing: mean_offset_ms={fmt(tapping.get('mean_offset_ms'))}, "
        f"std_dev_ms={fmt(tapping.get('std_dev_ms'))}, bias={fmt(tapping.get('bias'))}.",
    ]
    if playmode == "standard":
        bullets.append(
            f"aim: avg_snap_error_px={fmt(aim.get('avg_snap_error_px'))}, "
            f"overshoot_ratio={fmt(aim.get('overshoot_ratio'))}, "
            f"undershoot_ratio={fmt(aim.get('undershoot_ratio'))}."
        )
    else:
        bullets.append(
            f"mania: key_count={fmt(mania.get('key_count'))}, "
            f"ln_release_mean_offset_ms={fmt(mania.get('ln_release_mean_offset_ms'))}, "
            f"hand_balance_ratio={fmt(mania.get('hand_balance_ratio'))}, "
            f"column_bias_ms={fmt(mania.get('column_bias_ms'))}."
        )
    for top in incidents[:3]:
        if playmode == "mania":
            bullets.append(
                f"top incident: t={fmt(top.get('time_ms'))}ms, column={fmt(top.get('column'))}, "
                f"type={fmt(top.get('object_type'))}, tag={fmt(top.get('auto_tag'))}, "
                f"judgement={fmt(top.get('judgement'))}, offset_ms={fmt(top.get('offset_ms'))}, "
                f"release_offset_ms={fmt(top.get('release_offset_ms'))}."
            )
        else:
            bullets.append(
                f"top incident: t={fmt(top.get('time_ms'))}ms, type={fmt(top.get('object_type'))}, "
                f"tag={fmt(top.get('auto_tag'))}, judgement={fmt(top.get('judgement'))}, "
                f"offset_ms={fmt(top.get('offset_ms'))}, "
                f"cursor_distance_px={fmt(top.get('cursor_distance_px'))}, "
                f"hit_radius_px={fmt(top.get('hit_radius_px'))}."
            )
    missing = _missing(evidence)
    if missing:
        bullets.append(f"не хватает данных: {', '.join(missing)}.")

    verdicts = [_verdict(playmode, dominant)] if dominant else ["По доступным данным явный паттерн ошибки не подтверждён."]
    whys = [TAG_REASON[dominant]] if dominant in TAG_REASON else [
        "Нужен более полный разбор по таймингам и инцидентам, чтобы уверенно назвать причину."
    ]

    registry_drills = [d for d in registry.get("drills", []) if d.get("playmode") == playmode]
    priority = DRILL_BY_TAG.get(dominant, [])
    ordered = [d for did in priority for d in registry_drills if d.get("id") == did]
    if not ordered:
        ordered = registry_drills
    drill_lines = [f"{d['id']} — {d['method']}" for d in ordered]

    def alternatives(items: list[str]) -> str:
        return " | ".join(_g(item) for item in dict.fromkeys(items))

    # Distinct evidence bullets: enumerate 2- or 3-line selections without repeats.
    import itertools

    unique_bullets = list(dict.fromkeys(bullets))[:6]
    bullet_rules = "".join(f'b{i} ::= "- " {_g(line)} nl\n' for i, line in enumerate(unique_bullets))
    bullet_combos = [
        "".join(f"b{idx} " for idx in combo)
        for size in (2, 3)
        for combo in itertools.combinations(range(len(unique_bullets)), size)
    ]

    return (
        "root ::= verdict nl evheader nl evbullets why nl drillline nl conf nl?\n"
        f'verdict ::= "Вердикт:" sp ({alternatives(verdicts)})\n'
        'evheader ::= "Доказательства:"\n'
        f"evbullets ::= {' | '.join(bullet_combos)}\n"
        + bullet_rules
        + f'why ::= "Почему:" sp ({alternatives(whys)})\n'
        f'drillline ::= "Упражнение: " ({alternatives(drill_lines)})\n'
        'conf ::= "Уверенность: " ("Высокая" | "Средняя" | "Низкая" | "Недостаточно данных")\n'
        'sp ::= " "\n'
        'nl ::= "\\n"\n'
    )


def _llama_cpp_grammar(grammar: str):
    from llama_cpp import LlamaGrammar  # type: ignore

    return LlamaGrammar.from_string(grammar)


class LocalGGUFRunner:
    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        n_threads: int = DEFAULT_THREADS,
        n_ctx: int = DEFAULT_MAX_CONTEXT,
        max_tokens: int = DEFAULT_MAX_OUTPUT,
        temperature: float = DEFAULT_TEMPERATURE,
        grammar: str | None = None,
    ) -> None:
        env_path = os.environ.get("COACH_V2_GGUF_PATH")
        self.model_path = Path(model_path or env_path or DEFAULT_GGUF)
        self.n_threads = max(1, int(n_threads))
        self.n_ctx = max(256, int(n_ctx))
        self.max_tokens = max(32, int(max_tokens))
        self.temperature = float(temperature)
        self.grammar = grammar

    def is_available(self) -> bool:
        return self.model_path.exists() and self.model_path.is_file()

    def _generate_with_llama_cpp(self, messages: list[dict[str, str]]) -> str:
        from llama_cpp import Llama  # type: ignore

        llm = Llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=0,
            verbose=False,
        )
        result = llm.create_chat_completion(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **({"grammar": _llama_cpp_grammar(self.grammar)} if self.grammar else {}),
        )
        content = (((result or {}).get("choices") or [{}])[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("empty llama-cpp-python response")
        return content.strip()

    def _find_llama_cli(self) -> str | None:
        env = os.environ.get("COACH_V2_LLAMA_CLI")
        if env and Path(env).exists():
            return env
        # Prefer bundled binaries: PATH lookup for "main" can resolve to main.CPL on Windows.
        local = REPO_ROOT / "tools" / "llama"
        local_names = ("llama-completion.exe", "llama-completion") if os.name == "nt" else ("llama-completion", "llama-completion.exe")
        local_names += ("llama-cli.exe", "llama-cli") if os.name == "nt" else ("llama-cli", "llama-cli.exe")
        for name in local_names:
            candidate = local / name
            if candidate.exists():
                return str(candidate)
        for name in ("llama-completion.exe", "llama-completion", "llama-cli.exe", "llama-cli", "main.exe", "main"):
            found = shutil.which(name)
            if found:
                return found
        return None

    def _generate_with_llama_cli(self, messages: list[dict[str, str]], timeout: float | None = None) -> str:
        cli = self._find_llama_cli()
        if not cli:
            raise RuntimeError("llama-cpp-python not installed and llama-cli not found")
        prompt = _messages_to_prompt(messages)
        cmd = [
            cli,
            "-m", str(self.model_path),
            "-p", prompt,
            "-n", str(self.max_tokens),
            "-c", str(self.n_ctx),
            "-t", str(self.n_threads),
            "-ngl", "0",
            "--temp", str(self.temperature),
            "--no-display-prompt",
        ]
        # Repetition penalty makes llama-completion ~10x slower on this CPU
        # (1.4 vs 12.5 tok/s), both with GBNF and on long raw prompts.
        grammar_file = None
        if self.grammar:
            import tempfile

            fd, grammar_file = tempfile.mkstemp(suffix=".gbnf", text=True)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(self.grammar)
            cmd += ["--grammar-file", grammar_file]
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": timeout if timeout is not None else float(os.environ.get("COACH_V2_B1_TIMEOUT", "150")),
        }
        if os.name == "nt":
            # Without CREATE_NO_WINDOW every coach answer flashes a black
            # llama-completion console window from tools\ on Windows.
            kwargs["creationflags"] = NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
        try:
            proc = subprocess.run(cmd, **kwargs)
        finally:
            if grammar_file:
                try:
                    os.unlink(grammar_file)
                except OSError:
                    pass
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"llama-cli failed ({proc.returncode}): {err[:400]}")
        out = (proc.stdout or "").strip()
        import re

        out = re.sub(r"\n?>\s*EOF by user\s*$", "", out, flags=re.IGNORECASE).strip()
        if not out:
            raise RuntimeError("empty llama-cli response")
        return out

    def generate(
        self,
        evidence: dict[str, Any],
        question: str | None,
        registry: dict[str, Any],
        prompt_text: str,
        timeout: float | None = None,
        decode_mode: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if not self.is_available():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        active_decode_mode = (decode_mode or DECODE_MODE).lower()
        human = os.environ.get("COACH_V2_HUMAN_FORMAT", "1") != "0"
        if human:
            if active_decode_mode == "free":
                # True LLM generation: compact evidence prompt, no grammar, validator-guarded.
                self.grammar = None
                self.n_ctx = 2048
                self.max_tokens = max_tokens or int(os.environ.get("COACH_V2_FREE_TOKENS", "180"))
                self.n_threads = int(os.environ.get("COACH_V2_THREADS", "4"))
                self.temperature = temperature if temperature is not None else float(os.environ.get("COACH_V2_FREE_TEMP", "0.55"))
                messages = _build_compact_free_messages(evidence, question, registry)
            elif active_decode_mode == "raw":
                # Unconstrained decoding for experiments: validator + B0 reject drift.
                self.grammar = None
                self.max_tokens = max_tokens or min(self.max_tokens, 260)
                if temperature is not None:
                    self.temperature = temperature
                messages = _build_human_free_messages(evidence, question, registry)
            elif active_decode_mode == "finite":
                self.grammar = build_human_grammar(evidence, question, registry)
                self.n_ctx = min(self.n_ctx, 768)
                self.max_tokens = max_tokens or min(self.max_tokens, 160)
                if temperature is not None:
                    self.temperature = temperature
                messages = [
                    {"role": "system", "content": "Отвечай кратко и по-русски."},
                    {"role": "user", "content": f"Вопрос: {question or 'Разбери мой плей'}\nВыбери точный ответ по фактам."},
                ]
            else:
                # Compositional grammar: many grounded leads, facts, causes, drills
                # and closings so B1 really composes a reply per evidence/question.
                self.grammar = build_compositional_grammar(evidence, question, registry)
                self.n_ctx = min(self.n_ctx, 768)
                self.max_tokens = max_tokens or min(self.max_tokens, 260)
                if temperature is not None:
                    self.temperature = temperature
                messages = [
                    {"role": "system", "content": "Отвечай кратко и по-русски."},
                    {"role": "user", "content": f"Вопрос: {question or 'Разбери мой плей'}\nСобери честный ответ по фактам."},
                ]
        else:
            if os.environ.get("COACH_V2_STRICT_GRAMMAR", "1") != "0":
                self.grammar = build_strict_grammar(evidence, registry)
            elif os.environ.get("COACH_V2_GRAMMAR", "1") != "0":
                self.grammar = build_grammar(registry, (evidence.get("meta") or {}).get("playmode"), evidence)
            messages = _build_messages(evidence, question, registry, prompt_text)
        if timeout is not None:
            # llama-cpp-python has no cancellable per-generation timeout. Use the
            # subprocess backend so the request's global B1 deadline is enforceable.
            if not self._find_llama_cli():
                raise RuntimeError("deadline-enforced llama-cli is unavailable")
            return self._generate_with_llama_cli(messages, timeout=timeout)
        try:
            return self._generate_with_llama_cpp(messages)
        except ModuleNotFoundError:
            return self._generate_with_llama_cli(messages, timeout=timeout)
        except Exception:
            # if llama-cpp-python is present but broken, try cli before giving up
            cli = self._find_llama_cli()
            if cli:
                return self._generate_with_llama_cli(messages, timeout=timeout)
            raise


def _call_b1_http(
    evidence: dict[str, Any],
    question: str | None,
    registry: dict[str, Any],
    prompt_text: str,
    timeout: float | None = None,
    temperature: float | None = None,
) -> str:
    url = os.environ.get("COACH_V2_B1_URL")
    if not url:
        raise RuntimeError("COACH_V2_B1_URL is not set")
    model = os.environ.get("COACH_V2_B1_MODEL", "local-coach-v2")
    payload = {
        "model": model,
        "messages": _build_compact_free_messages(evidence, question, registry),
        "temperature": temperature if temperature is not None else float(os.environ.get("COACH_V2_B1_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
        "max_tokens": int(os.environ.get("COACH_V2_B1_MAX_TOKENS", str(DEFAULT_MAX_OUTPUT))),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    token = os.environ.get("COACH_V2_B1_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    request_timeout = float(os.environ.get("COACH_V2_B1_TIMEOUT", "150"))
    if timeout is not None:
        request_timeout = min(request_timeout, max(0.1, timeout))
    with urllib.request.urlopen(req, timeout=request_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
    for key in ("response", "text", "output"):
        value = body.get(key)
        if isinstance(value, str):
            return value.strip()
    raise RuntimeError("unsupported B1 response shape")


DRILL_INTENT = {
    "D-STD-TAP-01": "streams",
    "D-STD-AIM-01": "aim",
    "D-STD-AIM-02": "aim",
    "D-STD-READ-01": "reading",
    "D-STD-RHY-01": "timing",
    "D-MN-JACK-01": "mania_jack",
    "D-MN-LN-01": "mania_ln",
    "D-MN-IND-01": "mania_trill",
    "D-MN-ACC-01": "mania_timing",
}
INTENT_DRILL = {
    "streams": "D-STD-TAP-01",
    "bursts": "D-STD-TAP-01",
    "stamina": "D-STD-TAP-01",
    "aim": "D-STD-AIM-01",
    "reading": "D-STD-READ-01",
    "timing": "D-STD-RHY-01",
    "mania_jack": "D-MN-JACK-01",
    "mania_dense": "D-MN-JACK-01",
    "mania_ln": "D-MN-LN-01",
    "mania_trill": "D-MN-IND-01",
    "mania_timing": "D-MN-ACC-01",
}
DRILL_ACTION = {
    "D-STD-TAP-01": "короткие серии с паузой и контролем отпускания",
    "D-STD-AIM-01": "доводить курсор до центра ноты на прыжках",
    "D-STD-AIM-02": "контролировать выход с широких углов без перелёта",
    "D-STD-READ-01": "читать плотный паттерн заранее на сниженной скорости",
    "D-STD-RHY-01": "держать ровный момент нажатия в окне карты на высоком OD",
    "D-MN-JACK-01": "проходить джеки с расслабленной рукой и равномерным ударом",
    "D-MN-LN-01": "удерживать длинные ноты и отпускать их в окно релиза",
    "D-MN-IND-01": "развязывать пальцы на медленных триллах",
    "D-MN-ACC-01": "выравнивать синхронизацию рук и точность удара",
}
QUESTION_INTENT_RULES = (
    (r"жим|стрим|stream|залипа", "streams"),
    (r"бёрст|бурст|burst", "bursts"),
    (r"выносл|стамин|stamina", "stamina"),
    (r"аим|aim|прыжк|дальн\w*\s+нот|курсор", "aim"),
    (r"джак|джек|jack|двойк|двойн|аккорд|chord", "mania_jack"),
    (r"\bln\b|лонг\s+нот|длинн\w*\s+нот", "mania_ln"),
    (r"трилл|trill|развязк|пальц", "mania_trill"),
    (r"сингл\s*тап|single\s*tap|одн\w*\s+(?:пальц|кнопк|клавиш)|без\s+альт|не\s+хочу\s+(?:на\s+)?альт", "timing"),
    (r"тайминг|точност|аккурат|аккура|акура|аккур|accurac|\bur\b|оффсет|ранн\w*|поздн\w*", "timing"),
    (r"читалк|читан|чтени|ридинг|reading|плотност", "reading"),
    (r"техно|\btech\b", "streams"),
    (r"размин|разогрев|warm\s*up|как тренир|тренироваться|план|посовет|разбери|плей|play", "general"),
)


def _question_intent(question: str | None) -> str:
    q = str(question or "").lower()
    for pattern, intent in QUESTION_INTENT_RULES:
        if re.search(pattern, q):
            return intent
    return ""


def _align_intro_heading(text: str, question: str | None, evidence: dict[str, Any] | None = None) -> str:
    labels = {
        "streams": "стримы",
        "bursts": "бурсты",
        "stamina": "выносливость",
        "aim": "аим",
        "reading": "чтение",
        "timing": "тайминг",
        "mania_jack": "джеки",
        "mania_ln": "длинные ноты",
        "mania_trill": "триллы",
        "mania_dense": "плотные паттерны",
        "mania_timing": "тайминг",
    }
    intent = _question_intent(question)
    mode = ((evidence or {}).get("meta") or {}).get("playmode")
    if not intent or intent not in labels:
        return text
    if mode == "standard" and intent.startswith("mania_"):
        return text
    if mode == "mania" and intent in {"streams", "bursts", "stamina", "aim"}:
        return text
    heading = re.compile(r"(?m)^\*\*Про\s+[^*\n]+?\*\*:?")
    text = heading.sub(f"**Про {labels[intent]}:**", text, count=1)
    if intent in {"timing", "streams", "stamina"} and evidence:
        from root_causes import aim_is_clean
        if aim_is_clean(evidence):
            text = re.sub(
                r",?\s*(?:средняя\s+)?(?:погрешность|отклонение|ошибка)\s*"
                r"(?:наведения|снапа|курсора|прицеливания)?\s*[\d.,]+\s*(?:px|пикселей|пикселя)",
                "", text, count=1, flags=re.I,
            )
    return text


def _drill_from_evidence(evidence: dict[str, Any]) -> str:
    """Pick the exercise targeting the worst metric when the question has no explicit symptom."""
    meta = evidence.get("meta") or {}
    mode = meta.get("playmode") or "standard"
    if mode == "mania":
        mania = evidence.get("mania") or {}
        scores = {
            "D-MN-JACK-01": float(mania.get("jack_speed") or 0) / 10 + float(mania.get("dense_ratio") or 0),
            "D-MN-LN-01": float(mania.get("ln_release_error_ms") or 0) / 30,
            "D-MN-IND-01": float(mania.get("trill_error") or 0) / 10,
            "D-MN-ACC-01": float(mania.get("timing_error_ms") or 0) / 25,
        }
        return max(scores, key=scores.get)
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    summary = evidence.get("summary") or {}
    ur = float(tapping.get("ur") or summary.get("ur") or 0)
    std = float(tapping.get("std_dev_ms") or 0)
    snap = float(aim.get("avg_snap_error_px") or 0)
    miss = float(summary.get("count_miss") or 0)
    from root_causes import aim_is_clean
    aim_score = 0.0 if aim_is_clean(evidence) else snap / 15 + float(aim.get("undershoot_ratio") or 0) * 20
    scores = {
        "D-STD-AIM-01": aim_score,
        "D-STD-TAP-01": std / 20 + (ur / 150 if ur else 0),
        "D-STD-RHY-01": abs(float(tapping.get("mean_offset_ms") or 0)) / 25,
        "D-STD-READ-01": miss / 30,
    }
    return max(scores, key=scores.get)


def align_drills_to_question(text: str, evidence: dict[str, Any], question: str | None, registry: dict[str, Any]) -> str:
    """Replace a mismatched drill ID with the exercise that matches the asked symptom."""
    intent = _question_intent(question)
    canonical = INTENT_DRILL.get(intent)
    allowed = {d["id"] for d in (registry.get("drills") or []) if d.get("id")}
    if intent == "general" or not canonical:
        mode = ((evidence.get("meta") or {}).get("playmode")) or ""
        model_hit = re.search(r"D-(?:STD|MN)-[A-Z]+-\d{2}", text or "")
        model_id = model_hit.group(0) if model_hit else ""
        family_words = {
            "timing": r"тайминг|поздн|ранн|отклик|смещени|оффсет",
            "aim": r"аим|прыжк|угл|курсор|дальн\w*\s+нот",
            "reading": r"чита|хидден|плотност|паттерн",
            "streams": r"стрим|залипа|сери\w*",
        }
        fam = DRILL_INTENT.get(model_id)
        explanation = re.split(r"\*\*Что делать:", text or "", maxsplit=1)[0]
        if mode != "mania" and re.search(
            r"проскакивает цель|амплитуда рывка|перел[её]т|избыточн\w*\s+ускорени|недот[яя]гива|рывок|курсор",
            explanation, re.I,
        ):
            canonical = "D-STD-AIM-02"
        elif mode != "mania" and re.search(r"finger[_ ]?lock|залипа", explanation, re.I):
            canonical = "D-STD-TAP-01"
        elif fam in family_words and model_id in allowed and re.search(family_words[fam], explanation, re.I):
            # Open-ended question: trust the drill when its family matches the explanation.
            canonical = model_id
        elif re.search(r"тайминг|поздн|ранн|отклик|смещени|оффсет", explanation, re.I):
            canonical = "D-MN-ACC-01" if mode == "mania" else "D-STD-RHY-01"
        else:
            canonical = _drill_from_evidence(evidence)
    if not canonical:
        return text
    if canonical not in allowed:
        return text
    expected_family = DRILL_INTENT.get(canonical)
    bullet = re.compile(
        r"(?m)^(\s*[-*]\s*\*\*)(D-(?:STD|MN)-[A-Z]+-\d{2})(\*\*:\s*)([^\n]+)$"
    )
    changed = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal changed
        old_id = match.group(2)
        action = match.group(4).strip()
        truncated = not action or not action.endswith((".", "!", "?", ":", ")", '"'))
        if DRILL_INTENT.get(old_id) == expected_family and not truncated:
            return match.group(0)
        changed = True
        replacement = DRILL_ACTION.get(canonical, action).strip()
        from root_causes import select_root_cause, single_tap_style
        if single_tap_style(evidence, question):
            cause = select_root_cause(evidence, question)
            if cause and cause.get("drill_id") == canonical:
                replacement = str(cause["action"]).strip()
        if replacement and not replacement.endswith((".", "!", "?", ":", ")", '"')):
            replacement += "."
        return f"{match.group(1)}{canonical}{match.group(3)}{replacement}"

    aligned = bullet.sub(_sub, text)
    if not changed:
        return text
    ok, _ = validate_coach_response(aligned, evidence, registry)
    return aligned if ok else text


EARLY_QUESTION = re.compile(r"рано|ранн|опереж|забега|early", re.I)
LATE_QUESTION = re.compile(r"поздно|поздн|запаздыв|late", re.I)


def align_timing_direction(
    text: str,
    question: str | None,
    evidence: dict[str, Any] | None = None,
) -> str:
    """Keep timing claims aligned with replay evidence; flag question/evidence conflicts."""
    from root_causes import question_direction

    text = _align_intro_heading(text, question, evidence)
    q_direction = question_direction(question)
    tapping = (evidence or {}).get("tapping") or {}
    measured = str(tapping.get("bias") or "").lower()
    if measured not in {"early", "late", "balanced"}:
        offset = tapping.get("mean_offset_ms")
        try:
            offset_value = float(offset) if offset is not None else None
        except (TypeError, ValueError):
            offset_value = None
        measured = "early" if offset_value is not None and offset_value <= -5 else (
            "late" if offset_value is not None and offset_value >= 5 else (
                "balanced" if offset_value is not None else ""
            )
        )

    if not q_direction:
        return text
    expected_markers = ("ран", "early", "опереж", "забега") if q_direction == "early" else (
        "позд", "late", "запаздыв", "опаздыв"
    )
    opposite_markers = ("позд", "late", "запаздыв", "опаздыв") if q_direction == "early" else (
        "ран", "early", "опереж", "забега"
    )
    if measured == "balanced":
        mismatch = (
            "Ты спрашиваешь про ранний жим, но метрики реплея не показывают устойчивого смещения тайминга."
            if q_direction == "early"
            else "Ты спрашиваешь про поздний жим, но метрики реплея не показывают устойчивого смещения тайминга."
        )
        replaced = False
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            lower = sentence.lower()
            if any(marker in lower for marker in (*expected_markers, *opposite_markers)):
                section = re.match(r"^(\*\*Про[^*]+:\*\*\s*)", sentence)
                statement = mismatch if not replaced else "Причина направленного смещения метриками не подтверждена."
                replacement = (section.group(1) if section else "") + statement
                text = text.replace(sentence, replacement, 1)
                replaced = True
        if mismatch not in text:
            updated = re.sub(
                r"(\*\*Про[^*]*:\*\*.*?)(?=\n\s*\n|\Z)",
                lambda match: match.group(1).rstrip() + " " + mismatch,
                text,
                count=1,
                flags=re.S,
            )
            text = updated if updated != text else f"{mismatch}\n\n{text}"
        return text
    # Preserve evidence over the wording of the question. Replace only standalone
    # contradictory claims; sentences explicitly comparing both directions stay intact.
    if measured in {"early", "late"}:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            lower = sentence.lower()
            has_expected = any(marker in lower for marker in expected_markers)
            has_opposite = any(marker in lower for marker in opposite_markers)
            if has_expected and not has_opposite and measured != q_direction:
                replacement = (
                    "Ты спрашиваешь про ранний жим, но метрики этого реплея показывают поздний тайминг."
                    if q_direction == "early"
                    else "Ты спрашиваешь про поздний жим, но метрики этого реплея показывают ранний тайминг."
                )
                section = re.match(r"^(\*\*Про[^*]+:\*\*\s*)", sentence)
                if section:
                    replacement = section.group(1) + replacement
                text = text.replace(sentence, replacement, 1)
        if measured != q_direction:
            discrepancy = (
                "Ты спрашиваешь про ранний жим, но метрики этого реплея показывают поздний тайминг."
                if q_direction == "early"
                else "Ты спрашиваешь про поздний жим, но метрики этого реплея показывают ранний тайминг."
            )
            if discrepancy not in text:
                updated = re.sub(
                    r"(\*\*Про[^*]*:\*\*.*?)(?=\n\s*\n|\Z)",
                    lambda match: match.group(1).rstrip() + " " + discrepancy,
                    text,
                    count=1,
                    flags=re.S,
                )
                text = updated if updated != text else f"{discrepancy}\n\n{text}"
        return text

    # The question is not evidence. If timing metrics are absent, do not infer a
    # direction from the wording; mark the diagnosis as unconfirmed instead.
    unknown = "Вопрос описывает предполагаемое направление, но метрик для его проверки нет."
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        lower = sentence.lower()
        if any(marker in lower for marker in (*expected_markers, *opposite_markers)):
            section = re.match(r"^(\*\*Про[^*]+:\*\*\s*)", sentence)
            replacement = (section.group(1) if section else "") + unknown
            text = text.replace(sentence, replacement, 1)
    if unknown not in text:
        updated = re.sub(
            r"(\*\*Про[^*]*:\*\*.*?)(?=\n\s*\n|\Z)",
            lambda match: match.group(1).rstrip() + " " + unknown,
            text,
            count=1,
            flags=re.S,
        )
        text = updated if updated != text else f"{unknown}\n\n{text}"
    return text


REASON_BLOCK = re.compile(
    r"\*\*Почему так происходит:\*\*.*?(?=\n\s*\n\*\*Что делать|\Z)", re.S
)


def enrich_root_cause(text: str, evidence: dict[str, Any], question: str | None, registry: dict[str, Any]) -> str:
    """Replace a shallow, tautological cause with the mechanism-level root cause."""
    from root_causes import root_cause_reason

    deep = root_cause_reason(evidence, question)
    if not deep:
        return text
    updated = REASON_BLOCK.sub(deep, text, count=1)
    if updated == text:
        return text
    ok, _ = validate_coach_response(updated, evidence, registry)
    return updated if ok else text


def repair_b1_text(text: str, evidence: dict[str, Any], question: str | None, registry: dict[str, Any]) -> str:
    """Salvage a real B1 answer instead of dropping to B0 on small contract violations."""
    from contract_validator import _allowed_numbers
    from human_answer import _facts
    from root_causes import root_cause_plan, root_cause_reason

    mode = (evidence.get("meta") or {}).get("playmode") or "standard"
    # 1) Cut greedy repetition loops (e.g. "заранее заранее заранее ...").
    text = re.sub(r"\b(\S+)(?:\s+\1){3,}", r"\1", text, flags=re.I)
    text = re.sub(r"([.!?])\s*\1+", r"\1", text)
    # 2) Remove mode-forbidden vocabulary.
    if mode == "standard":
        text = re.sub(r"\b(?:колонк\w*|джеки?|джеках|длинн\w*\s+нот\w*|\bLN\b)\b", "", text, flags=re.I)
    elif mode == "mania":
        text = re.sub(r"\b(?:курсор\w*|мышь|сенс\w*|аим|наведени\w*)\b", "", text, flags=re.I)
    # 3) Strip invented numbers (keep only numbers present in evidence / drill IDs).
    drill_map = {d["id"]: d for d in (registry.get("drills") or []) if isinstance(d, dict) and d.get("id")}
    allowed = _allowed_numbers(evidence, drill_map)
    def _clean_num(match: re.Match[str]) -> str:
        token = match.group(0)
        if token in allowed or any(token in a for a in allowed):
            return token
        return ""
    text = re.sub(r"(?<![\w-])-?\d+(?:[.,]\d+)?(?![\w-])", _clean_num, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # 4) Ensure the required sections exist.
    if not re.search(r"\*\*Про\b", text):
        facts = " ".join(_facts(evidence)[:2]) or "По цифрам данных недостаточно."
        text = f"**Про разбор:** {facts}\n\n" + text
    if not re.search(r"\*\*Почему так происходит:\*\*\s*\S", text):
        deep = root_cause_reason(evidence, question)
        if deep:
            text = re.sub(r"\*\*Почему так происходит:\*\*[^\n]*", "", text)
            text = re.sub(r"(\*\*Что делать:\*\*)", deep + r"\n\n\1", text, count=1)
            if deep not in text:
                text += "\n\n" + deep
    if not re.search(r"\*\*Что делать:\*\*\s*\n?\s*-\s*\*\*D-(?:STD|MN)-", text):
        plan = root_cause_plan(evidence, question)
        if plan:
            text = re.sub(r"\*\*Что делать:\*\*[^\n]*", "", text)
            text = re.sub(r"(Потренируй это)", "**Что делать:**\n" + plan + r"\n\n\1", text, count=1)
            if plan not in text:
                text += "\n\n**Что делать:**\n" + plan
    text = align_timing_direction(text, question, evidence)
    text = enrich_root_cause(text, evidence, question, registry)
    text = align_drills_to_question(text, evidence, question, registry)
    return text.strip()


def polish_b1_text(
    text: str,
    evidence: dict[str, Any] | None = None,
    question: str | None = None,
) -> str:
    """Clean duplicated drill bullets, empty parentheses and mode-forbidden vocabulary."""
    mode = ((evidence or {}).get("meta") or {}).get("playmode") or "standard"
    forbidden = (r"длинн\w*\s+нот\w*|длинн\w*\s+тап\w*|колонк\w*|джеки?|джеках|тап-баланс"
                 if mode == "standard" else
                 r"курсор\w*|мышь|сенс\w*|\bаим\b|наведени\w*")
    text = re.sub(r"(?m)^.*(?:" + forbidden + r").*$\n?", "", text, flags=re.I)
    text = re.sub(r"\*\*Про\s+(?:100/300/50|300/100/50|miss|50|100|300)\s*:\*\*", "**Про разбор:**", text, flags=re.I)
    # Judge counts (300/100/50) are hits, not misses: repair the LLM's wording slip.
    text = re.sub(r"\b(\d[\d.,]*)\s+промахов\s+по\s+(300|100|50)\b", r"\1 попаданий на \2", text, flags=re.I)
    # Metronome is never prescribed: rewrite any leftover phrasing to real beatmaps.
    text = re.sub(r"под\s+метроном(?:ом)?", "на карте с высоким OD", text, flags=re.I)
    text = re.sub(r"метрономный\s+счёт", "ровный счёт по нотам карты", text, flags=re.I)
    text = re.sub(r"метроном", "ровный счёт по нотам карты", text, flags=re.I)
    if evidence and not re.search(r"\*\*Про\b", text):
        from human_answer import _facts
        facts = " ".join(_facts(evidence)[:2]) or "По цифрам данных недостаточно."
        text = f"**Про разбор:** {facts}\n\n" + text
    text = re.sub(r"\b(?:mean_offset_ms|offset_ms|UR|accuracy)\s*\(\s*[,;]?\s*\)", "", text, flags=re.I)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)
    text = re.sub(r"\b(?:на|в|по|при|с|из|и)\s+(?=[.,;:)\n]|$)", "", text, flags=re.I)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = _align_intro_heading(text, question, evidence)
    text = re.sub(r"(\*\*Про\s+[^*\n]+:\*\*)\s*,", r"\1", text)
    if evidence:
        from root_causes import single_tap_style
        if single_tap_style(evidence, question):
            text = re.sub(r",?\s*пальцы не перегружены", "", text, count=1, flags=re.I)
    text = re.sub(r"\btapping\.bias\b", "направление смещения", text, flags=re.I)
    text = re.sub(r"\bmean_offset_ms\b", "среднее смещение по таймингу", text, flags=re.I)
    text = re.sub(
        r"\bbias\s+(early|late|balanced)\b",
        lambda match: {
            "early": "направление тайминга раннее",
            "late": "направление тайминга позднее",
            "balanced": "устойчивого смещения нет",
        }[match.group(1).lower()],
        text,
        flags=re.I,
    )
    text = re.sub(r"\bearly/late\b", "ранний или поздний", text, flags=re.I)
    seen: set[str] = set()
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- **D-"):
            if stripped in seen:
                continue
            seen.add(stripped)
        out.append(line)
    return "\n".join(out).strip()


def _validate_or_repair(text: str, evidence: dict[str, Any], question: str | None, registry: dict[str, Any]) -> tuple[bool, str, str]:
    text = polish_b1_text(text, evidence, question)

    def _clean(text_value: str) -> str:
        if text_value.count("?") < 20 and "????" not in text_value:
            return text_value
        # llama.cpp на Windows иногда заменяет кириллицу на '?' в отдельных блоках.
        # Вырезаем только испорченные строки, сохраняя чистые факты из B1-ответа,
        # и восстанавливаем секции из evidence через существующий repair.
        kept = "\n".join(line for line in text_value.splitlines() if line.count("?") < 8)
        return polish_b1_text(repair_b1_text(kept, evidence, question, registry), evidence, question)

    if text.count("?") >= 20 or "????" in text:
        salvaged = _clean(text)
        if salvaged.count("?") < 20 and "????" not in salvaged:
            ok, reason = validate_coach_response(salvaged, evidence, registry)
            if ok:
                return True, reason, salvaged
        return False, "question_mark_debris", text
    ok, reason = validate_coach_response(text, evidence, registry)
    if ok:
        return True, reason, text
    repaired = _clean(polish_b1_text(repair_b1_text(text, evidence, question, registry), evidence, question))
    if repaired.count("?") >= 20 or "????" in repaired:
        return False, "question_mark_debris", text
    ok2, reason2 = validate_coach_response(repaired, evidence, registry)
    if ok2:
        return True, reason2, repaired
    return False, reason, text


def analyze(
    evidence: dict[str, Any],
    question: str | None = None,
    engine_mode: str = "auto",
    *,
    drill_registry: dict[str, Any] | str | Path | None = None,
    prompt_path: str | Path | None = None,
    b1_generator: Callable[[dict[str, Any], str | None, dict[str, Any], str], str] | None = None,
    gguf_path: str | Path | None = None,
) -> dict[str, Any]:
    global DECODE_MODE
    registry = _load_registry(drill_registry)
    prompt_text = _load_prompt(prompt_path)
    mode = (engine_mode or "auto").lower()
    if mode not in {"auto", "b0", "b1"}:
        raise ValueError(f"unknown engine_mode: {engine_mode}")

    attempts: list[dict[str, Any]] = []
    if mode == "b0":
        return {
            "engine": "b1_unavailable",
            "ok": False,
            "error": "B0 mode is disabled; only B1-generated answers are allowed",
            "attempts": [{"engine": "b1", "ok": False, "reason": "B0 mode is disabled"}],
        }

    if mode in {"auto", "b1"}:
        if b1_generator is not None:
            try:
                b1_text = b1_generator(evidence, question, registry, prompt_text)
                b1_text = align_timing_direction(b1_text, question, evidence)
                b1_text = enrich_root_cause(b1_text, evidence, question, registry)
                b1_text = align_drills_to_question(b1_text, evidence, question, registry)
                ok, reason, b1_text = _validate_or_repair(b1_text, evidence, question, registry)
                attempts.append({"engine": "b1", "ok": ok, "reason": reason})
                if ok:
                    return {"engine": "b1", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts}
            except Exception as exc:  # noqa: BLE001
                attempts.append({"engine": "b1", "ok": False, "reason": f"error: {exc}"})
        else:
            local = LocalGGUFRunner(model_path=gguf_path)
            deadline_seconds = max(0.1, float(os.environ.get("COACH_V2_B1_DEADLINE", "45")))
            deadline = time.monotonic() + deadline_seconds

            def remaining_time() -> float:
                return max(0.0, deadline - time.monotonic())

            if os.environ.get("COACH_V2_B1_URL"):
                # Prefer the resident llama-server (4B + LoRA); give it one calm
                # retry before falling back to the older local GGUF model.
                for http_attempt in range(2):
                    try:
                        if remaining_time() <= 0:
                            raise TimeoutError("global B1 deadline exceeded")
                        temp = 0.55 if http_attempt == 0 else 0.25
                        b1_text = _call_b1_http(
                            evidence, question, registry, prompt_text,
                            timeout=remaining_time(), temperature=temp,
                        )
                        b1_text = align_timing_direction(b1_text, question, evidence)
                        b1_text = enrich_root_cause(b1_text, evidence, question, registry)
                        b1_text = align_drills_to_question(b1_text, evidence, question, registry)
                        ok, reason, b1_text = _validate_or_repair(b1_text, evidence, question, registry)
                        attempts.append({"engine": "b1_http", "ok": ok, "reason": reason})
                        if ok:
                            return {"engine": "b1_http", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts}
                    except Exception as exc:  # noqa: BLE001
                        attempts.append({"engine": "b1_http", "ok": False, "reason": f"error: {exc}"})

            if local.is_available():
                local_attempts = (
                    [
                        ("b1_local_gguf", "free", None, None),
                        ("b1_local_gguf_retry", "free", 0.25, 200),
                        ("b1_local_gguf_final", "free", 0.1, 180),
                        ("b1_local_gguf_grammar", "compositional", 0.1, 180),
                    ]
                    if DECODE_MODE == "free"
                    else [("b1_local_gguf", DECODE_MODE, None, None)]
                )
                for attempt_name, decode_mode, temperature, max_tokens in local_attempts:
                    remaining = remaining_time()
                    if remaining <= 0:
                        attempts.append({"engine": attempt_name, "ok": False, "reason": "global B1 deadline exceeded", "model": str(local.model_path)})
                        break
                    try:
                        raw_text = local.generate(
                            evidence,
                            question,
                            registry,
                            prompt_text,
                            timeout=remaining,
                            decode_mode=decode_mode,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        b1_text = align_timing_direction(raw_text, question, evidence)
                        b1_text = enrich_root_cause(b1_text, evidence, question, registry)
                        b1_text = align_drills_to_question(b1_text, evidence, question, registry)
                        ok, reason, b1_text = _validate_or_repair(b1_text, evidence, question, registry)
                        attempts.append({"engine": attempt_name, "ok": ok, "reason": reason, "model": str(local.model_path)})
                        if ok:
                            return {"engine": "b1_local_gguf", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts, "model": str(local.model_path)}
                    except Exception as exc:  # noqa: BLE001
                        attempts.append({"engine": attempt_name, "ok": False, "reason": f"error: {exc}", "model": str(local.model_path)})
            else:
                attempts.append({"engine": "b1_local_gguf", "ok": False, "reason": f"gguf not found: {local.model_path}"})

            if os.environ.get("COACH_V2_B1_URL"):
                remaining = remaining_time()
                try:
                    if remaining <= 0:
                        raise TimeoutError("global B1 deadline exceeded")
                    b1_text = _call_b1_http(evidence, question, registry, prompt_text, timeout=remaining)
                    b1_text = align_timing_direction(b1_text, question, evidence)
                    b1_text = enrich_root_cause(b1_text, evidence, question, registry)
                    b1_text = align_drills_to_question(b1_text, evidence, question, registry)
                    ok, reason, b1_text = _validate_or_repair(b1_text, evidence, question, registry)
                    attempts.append({"engine": "b1_http", "ok": ok, "reason": reason})
                    if ok:
                        return {"engine": "b1_http", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts}
                except Exception as exc:  # noqa: BLE001
                    attempts.append({"engine": "b1_http", "ok": False, "reason": f"error: {exc}"})
            else:
                attempts.append({"engine": "b1_http", "ok": False, "reason": "COACH_V2_B1_URL is not set"})

    return {
        "engine": "b1_unavailable",
        "ok": False,
        "error": "B1 inference failed or exceeded its deadline; retry later",
        "attempts": attempts,
    }
