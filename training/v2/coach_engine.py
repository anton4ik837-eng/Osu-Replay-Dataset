from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable

from b0_fallback import DRILL_BY_TAG, TAG_REASON, _dominant_tag, _fmt, _missing, _verdict, build_b0_answer
from contract_validator import _allowed_numbers, validate_coach_response
from compositional_grammar import build_compositional_grammar
from human_answer import build_human_answer, build_human_grammar

HUMAN_FORMAT = os.environ.get("COACH_V2_HUMAN_FORMAT", "1") != "0"
# compositional (default): the 0.5B model composes its own grounded reply from
# many evidence-derived blocks; finite: two canned replies; raw: unconstrained
# decoding guarded only by contract_validator + deterministic B0.
DECODE_MODE = os.environ.get("COACH_V2_DECODE", "compositional").lower()

DEFAULT_REGISTRY = Path(__file__).with_name("drill_registry.json")
DEFAULT_PROMPT = Path(__file__).with_name("coach_v2_prompt.md")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GGUF = REPO_ROOT / "models" / "v2" / "coach-v2-0.5b-q4.gguf"

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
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


def _build_human_free_messages(
    evidence: dict[str, Any], question: str | None, registry: dict[str, Any]
) -> list[dict[str, str]]:
    digest, drills = _human_facts_digest(evidence, registry)
    mode = (evidence.get("meta") or {}).get("playmode")
    mode_rule = (
        "Для standard говори про наведение, курсор, чтение паттерна и тайминг; не упоминай колонки и длинные ноты."
        if mode == "standard"
        else "Для mania говори про колонки, джеки, длинные ноты и баланс рук; не упоминай курсор, мышь и наведение."
    )
    system = (
        "Ты специализированный коуч по osu!, компактная, но свободно мыслящая модель. "
        "Отвечай по-русски, живым человеческим языком, сам формулируй причины и советы под вопрос игрока, "
        "а не пересказывай шаблон.\n"
        "Жёсткие правила:\n"
        "1. Используй ТОЛЬКО числа и факты из блока данных. Никаких выдуманных метрик, процентов, карт или диагнозов.\n"
        f"2. {mode_rule}\n"
        "3. Формат: 3–4 абзаца, разделённые пустой строкой. В первом абзаце ответь прямо на вопрос. "
        "Затем абзац, начинающийся ровно с **Почему так происходит:**, и абзац, начинающийся ровно с **Что делать:**. "
        "В плане укажи один ID упражнения из разрешённого списка.\n"
        "4. Закончи коротким абзацем, начинающимся с «Потренируй это» (если данных мало — «Пока это только ориентир»). "
        "Не пиши служебных полей вроде «Вердикт:», «Доказательства:», «Уверенность:» и не вставляй «нет данных»."
    )
    user = (
        f"Вопрос игрока: {question or 'Разбери этот плей и объясни, что подтянуть.'}\n\n"
        f"Факты по реплеям:\n{digest}\n\n"
        f"Разрешённые упражнения: {', '.join(drills)}"
    )
    return [
        {"role": "system", "content": system},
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
        # Grammar-constrained sampling plus repetition penalty makes
        # llama-completion ~10x slower (1.4 vs 12.5 tok/s on this CPU).
        # The finite grammar already forbids arbitrary repetition.
        if not self.grammar:
            cmd += ["--repeat-penalty", "1.15", "--repeat-last-n", "64"]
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
            kwargs["creationflags"] = BELOW_NORMAL_PRIORITY_CLASS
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
    ) -> str:
        if not self.is_available():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        human = os.environ.get("COACH_V2_HUMAN_FORMAT", "1") != "0"
        if human:
            if DECODE_MODE == "raw":
                # Unconstrained decoding for experiments: validator + B0 reject drift.
                self.grammar = None
                self.max_tokens = min(self.max_tokens, 160)
                messages = _build_human_free_messages(evidence, question, registry)
            elif DECODE_MODE == "finite":
                self.grammar = build_human_grammar(evidence, question, registry)
                self.n_ctx = min(self.n_ctx, 768)
                self.max_tokens = min(self.max_tokens, 160)
                messages = [
                    {"role": "system", "content": "Отвечай кратко и по-русски."},
                    {"role": "user", "content": f"Вопрос: {question or 'Разбери мой плей'}\nВыбери точный ответ по фактам."},
                ]
            else:
                # Compositional grammar: many grounded leads, facts, causes, drills
                # and closings so B1 really composes a reply per evidence/question.
                self.grammar = build_compositional_grammar(evidence, question, registry)
                self.n_ctx = min(self.n_ctx, 768)
                self.max_tokens = min(self.max_tokens, 260)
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


def _call_b1_http(evidence: dict[str, Any], question: str | None, registry: dict[str, Any], prompt_text: str) -> str:
    url = os.environ.get("COACH_V2_B1_URL")
    if not url:
        raise RuntimeError("COACH_V2_B1_URL is not set")
    model = os.environ.get("COACH_V2_B1_MODEL", "local-coach-v2")
    payload = {
        "model": model,
        "messages": _build_messages(evidence, question, registry, prompt_text),
        "temperature": float(os.environ.get("COACH_V2_B1_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
        "max_tokens": int(os.environ.get("COACH_V2_B1_MAX_TOKENS", str(DEFAULT_MAX_OUTPUT))),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    token = os.environ.get("COACH_V2_B1_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=float(os.environ.get("COACH_V2_B1_TIMEOUT", "150"))) as resp:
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
    registry = _load_registry(drill_registry)
    prompt_text = _load_prompt(prompt_path)
    mode = (engine_mode or "auto").lower()
    if mode not in {"auto", "b0", "b1"}:
        raise ValueError(f"unknown engine_mode: {engine_mode}")

    attempts: list[dict[str, Any]] = []

    if mode in {"auto", "b1"}:
        if b1_generator is not None:
            try:
                b1_text = b1_generator(evidence, question, registry, prompt_text)
                ok, reason = validate_coach_response(b1_text, evidence, registry)
                attempts.append({"engine": "b1", "ok": ok, "reason": reason})
                if ok:
                    return {"engine": "b1", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts}
            except Exception as exc:  # noqa: BLE001
                attempts.append({"engine": "b1", "ok": False, "reason": f"error: {exc}"})
        else:
            local = LocalGGUFRunner(model_path=gguf_path)
            if local.is_available():
                try:
                    deadline = float(os.environ.get("COACH_V2_B1_DEADLINE", "28"))
                    b1_text = local.generate(evidence, question, registry, prompt_text, timeout=deadline)
                    ok, reason = validate_coach_response(b1_text, evidence, registry)
                    attempts.append({"engine": "b1_local_gguf", "ok": ok, "reason": reason, "model": str(local.model_path)})
                    if ok:
                        return {"engine": "b1_local_gguf", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts, "model": str(local.model_path)}
                except Exception as exc:  # noqa: BLE001
                    attempts.append({"engine": "b1_local_gguf", "ok": False, "reason": f"error: {exc}", "model": str(local.model_path)})
            else:
                attempts.append({"engine": "b1_local_gguf", "ok": False, "reason": f"gguf not found: {local.model_path}"})

            if os.environ.get("COACH_V2_B1_URL"):
                try:
                    b1_text = _call_b1_http(evidence, question, registry, prompt_text)
                    ok, reason = validate_coach_response(b1_text, evidence, registry)
                    attempts.append({"engine": "b1_http", "ok": ok, "reason": reason})
                    if ok:
                        return {"engine": "b1_http", "ok": True, "text": b1_text, "validation": reason, "attempts": attempts}
                except Exception as exc:  # noqa: BLE001
                    attempts.append({"engine": "b1_http", "ok": False, "reason": f"error: {exc}"})
            else:
                attempts.append({"engine": "b1_http", "ok": False, "reason": "COACH_V2_B1_URL is not set"})

        if mode == "b1":
            # explicit b1 requested but no valid B1 output -> deterministic fallback
            pass

    b0_text = build_human_answer(evidence, question=question) if HUMAN_FORMAT else build_b0_answer(evidence, question=question)
    ok, reason = validate_coach_response(b0_text, evidence, registry)
    attempts.append({"engine": "b0", "ok": ok, "reason": reason})
    return {
        "engine": "b0",
        "ok": ok,
        "text": b0_text,
        "validation": reason,
        "attempts": attempts,
        "fallback_used": mode != "b0",
    }
