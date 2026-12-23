"""Compositional, evidence-grounded GBNF for the specialized 0.5B coach.

Instead of offerring two canned replies, the grammar exposes many grounded
building blocks (leads, fact sentences, causes, drill phrasings, closings).
The model freely composes a reply from blocks that are all derived from the
evidence, question intent and the drill registry; contract_validator remains
the final anti-hallucination filter and B0 is the deterministic fallback.
"""
from __future__ import annotations

from typing import Any

from contract_validator import MANIA_FORBIDDEN, STANDARD_FORBIDDEN
from human_answer import (
    DRILL_BY_TAG,
    HUMAN_DRILL_TEXT_SHORT,
    HUMAN_TAG_REASON,
    HUMAN_TAG_REASON_SHORT,
    _cause,
    _closing,
    _facts,
    _intent_tag,
    _lead,
    _load_registry,
    question_intent,
)


def _g(text: str) -> str:
    return (
        '"'
        + text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "")
        .replace("\n", "\\n")
        + '"'
    )


def _alts(items: list[str]) -> str:
    unique = list(dict.fromkeys(i for i in items if i))
    if not unique:
        raise ValueError("empty grammar alternatives")
    return " | ".join(_g(item) for item in unique)


def _mode_safe(text: str, playmode: str | None) -> bool:
    low = text.lower()
    forbidden = MANIA_FORBIDDEN if playmode == "mania" else STANDARD_FORBIDDEN
    return not any(word in low for word in forbidden)


def _registry_map(registry: dict[str, Any] | None) -> dict[str, Any]:
    registry = registry or _load_registry()
    if isinstance(registry.get("drills"), list):
        return {item["id"]: item for item in registry["drills"] if item.get("id")}
    return registry


def _priority_drills(evidence: dict[str, Any], question: str | None, registry: dict[str, Any]) -> list[dict[str, Any]]:
    registry = _registry_map(registry)
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    intent = question_intent(question, playmode)
    tag = _intent_tag(evidence, question)
    priority = list(DRILL_BY_TAG.get(tag, []))
    if playmode == "standard":
        if intent == "aim" and not any(d.startswith("D-STD-AIM") for d in priority):
            aim = evidence.get("aim") or {}
            over, under = aim.get("overshoot_ratio"), aim.get("undershoot_ratio")
            priority.insert(0, "D-STD-AIM-02" if (over is not None and under is not None and float(over) > float(under)) else "D-STD-AIM-01")
        elif intent in {"streams", "bursts", "stamina"} and not any(d in {"D-STD-TAP-01", "D-STD-RHY-01"} for d in priority):
            priority.insert(0, "D-STD-TAP-01")
    elif playmode == "mania" and intent == "mania_dense":
        mania = evidence.get("mania") or {}
        if mania.get("ln_release_mean_offset_ms") is not None or any(
            (i.get("auto_tag") or "").startswith("ln_") for i in (evidence.get("critical_incidents") or [])
        ):
            priority.insert(0, "D-MN-LN-01")
        elif not any(d in {"D-MN-JACK-01", "D-MN-LN-01"} for d in priority):
            priority.insert(0, "D-MN-JACK-01")
    if not priority:
        priority = ["D-STD-RHY-01"] if playmode == "standard" else ["D-MN-ACC-01"]
    drills = [registry[d] for d in priority if d in registry and registry[d].get("playmode") == playmode]
    if not drills:
        fallback = "D-STD-RHY-01" if playmode == "standard" else "D-MN-ACC-01"
        if fallback in registry:
            drills = [registry[fallback]]
    return drills[:2]


def build_compositional_blocks(
    evidence: dict[str, Any],
    question: str | None = None,
    registry: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    registry = _registry_map(registry)
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    intent = question_intent(question, playmode)
    tag = _intent_tag(evidence, question)
    base_lead = _lead(evidence, question)
    replay_count = meta.get("replay_count")
    multi = f" по {int(replay_count)} реплеям" if isinstance(replay_count, int) and replay_count > 1 else ""

    leads = [base_lead]
    alt_prefixes = {
        "aim": ["Про наведение", "Что делать с наведением"],
        "streams": ["Про жимку и стримы", "Как выдержать плотные участки"],
        "bursts": ["Про быстрые серии", "Как держать быстрые серии"],
        "stamina": ["Про выносливость", "Где проседает рука"],
        "reading": ["Про чтение карты", "Как спокойнее читать паттерн"],
        "timing": ["Про точность и тайминг", "Как выровнять попадания"],
        "mania_dense": ["Про джеки и длинные ноты", "Как держать плотные участки"],
        "map": ["Разбор карты", "По этой карте"],
        "general": ["Разобрал твой плей", "Что видно по реплею"],
    }
    map_name = meta.get("map_name")
    map_part = f" на `{map_name}`" if map_name else ""
    if map_name and playmode in {"standard", "mania"}:
        for prefix in alt_prefixes.get(intent, [])[:2]:
            leads.append(f"**{prefix}{multi}{map_part}:**")

    facts = [f for f in _facts(evidence) if _mode_safe(f, playmode)][:4]
    if not facts:
        facts = ["Пока нет ни точности, ни таймингов, ни инцидентов — судить не по чему."]

    intent_cause = _cause(evidence, question).replace("**Почему так происходит:** ", "", 1).strip()
    cause_pool: list[str] = []
    if intent_cause and _mode_safe(intent_cause, playmode):
        cause_pool.append(intent_cause)
    if tag:
        for source in (HUMAN_TAG_REASON_SHORT, HUMAN_TAG_REASON):
            text = source.get(tag)
            if text and _mode_safe(text, playmode):
                cause_pool.append(text)
    generic = {
        "standard": [
            "По цифрам видно, что ошибка концентрируется на отдельных сложных моментах, а не по всей карте.",
            "При такой плотности даже небольшое опоздание или недолёт быстро превращается в потерю точности.",
            "Это не проблема уровня карты: база есть, мешает одна конкретная привычка в движении.",
        ],
        "mania": [
            "По цифрам видно, что ошибка концентрируется на отдельных сложных моментах, а не по всей карте.",
            "При такой плотности даже небольшой сдвиг по времени быстро превращается в пропуск.",
            "Это не проблема уровня карты: база есть, мешает одна конкретная привычка в работе пальцев.",
        ],
    }.get(playmode, [])
    cause_pool.extend(c for c in generic if _mode_safe(c, playmode))
    if not cause_pool:
        cause_pool = ["Данных пока мало, поэтому причина остаётся гипотезой, а не точным диагнозом."]
    cause_pool = list(dict.fromkeys(cause_pool))[:6]

    plans: list[str] = []
    for drill in _priority_drills(evidence, question, registry):
        did, name = drill["id"], drill["name"]
        short = HUMAN_DRILL_TEXT_SHORT.get(did, str(drill.get("method") or "").split(".")[0]).rstrip(".")
        metric = str(drill.get("metric") or "").strip().rstrip(".")
        variants = [
            f"- **{did}** ({name}): {short}.",
            f"- **{did}** — {short}. Следи за прогрессом: {metric}." if metric else f"- **{did}** — {short}.",
            f"- Возьми **{did}** ({name}) и отрабатывай так: {short}.",
        ]
        plans.extend(v for v in variants if _mode_safe(v, playmode))
    if not plans or not any(any(ch.isdigit() for ch in p) and "D-" in p for p in plans):
        fallback_id = "D-STD-RHY-01" if playmode == "standard" else "D-MN-ACC-01"
        fallback = registry.get(fallback_id)
        short = HUMAN_DRILL_TEXT_SHORT.get(fallback_id, "")
        if fallback:
            plans.insert(0, f"- **{fallback_id}** ({fallback['name']}): {short}")
        else:
            plans = ["- Пока нечего рекомендовать: нет ни метрик, ни реплея."]

    closings = [_closing(evidence, question)]
    extra = [
        "Потренируй это пару подходов и посмотри, ушли ли лишние промахи.",
        "Потренируй это на тех же картах и сравни результат по точности и промахам.",
        "Потренируй это неделю, а потом пересравь те же цифры на тех же картах.",
    ]
    if not any(marker in closings[0] for marker in ("Потренируй это", "Пока это только ориентир", "Реплей с таймингами")):
        closings = [extra[0]]
    else:
        closings.extend(extra)
    closings = [c for c in dict.fromkeys(closings) if _mode_safe(c, playmode)]

    return {
        "leads": leads,
        "facts": facts,
        "causes": cause_pool,
        "plans": plans,
        "closings": closings,
    }


def build_compositional_grammar(
    evidence: dict[str, Any],
    question: str | None = None,
    registry: dict[str, Any] | None = None,
) -> str:
    """Compose a few distinct grounded answers into a small, fast GBNF.

    llama.cpp's grammar sampler pays a heavy per-token cost for grammars with
    many alternatives, so the blocks are assembled here into 2-3 complete
    replies that differ by lead, facts, cause, drill and closing. Every literal
    still comes from evidence, question intent and the drill registry, and the
    contract validator remains the final anti-hallucination filter.
    """
    registry = _registry_map(registry)
    blocks = build_compositional_blocks(evidence, question, registry)
    leads = blocks["leads"] or [""]
    facts = blocks["facts"] or [""]
    causes = blocks["causes"] or [""]
    plans = blocks["plans"] or [""]
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    import re

    def _fmt(value: Any, digits: int = 2) -> str:
        return f"{float(value):.{digits}f}".rstrip("0").rstrip(".")

    def _pct(value: Any) -> str:
        return f"{float(value) * 100:.2f}%" if float(value) <= 1 else f"{float(value):.2f}%"

    grounded_facts: list[str] = []
    acc, ur, miss = summary.get("accuracy"), summary.get("ur"), summary.get("count_miss")
    if acc is not None:
        grounded_facts.append(f"точность {_pct(acc)}")
    if ur is not None:
        grounded_facts.append(f"UR {_fmt(ur)}")
    if miss is not None:
        n = int(miss)
        word = "промах" if n % 10 == 1 and n % 100 != 11 else ("промаха" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "промахов")
        grounded_facts.append(f"{n} {word}")
    offset = tapping.get("mean_offset_ms")
    if offset is not None:
        direction = "позже ноты" if float(offset) > 0 else "раньше ноты"
        grounded_facts.append(f"offset {_fmt(offset)} мс, нажатия идут {direction}")
    if playmode == "standard" and aim.get("avg_snap_error_px") is not None:
        grounded_facts.append(f"ошибка наведения {_fmt(aim['avg_snap_error_px'])} px")
    if playmode == "mania" and mania.get("hand_balance_ratio") is not None:
        grounded_facts.append(f"баланс рук {_fmt(mania['hand_balance_ratio'])}")
    replay_count = meta.get("replay_count")
    if isinstance(replay_count, int) and replay_count > 1:
        grounded_facts.insert(0, f"по {replay_count} реплеям")
    grounded_facts = [f for f in dict.fromkeys(grounded_facts) if _mode_safe(f, playmode)]
    if not grounded_facts:
        grounded_facts = [f for f in facts if _mode_safe(f, playmode)][:2]
    if not grounded_facts:
        grounded_facts = ["данных пока мало, судить не по чему"]

    compact_causes: list[str] = []
    for cause in causes:
        clause = cause.split(",")[0].strip().rstrip(".")
        if len(clause) < 28 and "," in cause:
            clause = cause.split(".", 1)[0].strip().rstrip(".")
        if clause and not clause.endswith(":") and 24 <= len(clause) <= 82 and _mode_safe(clause, playmode):
            if clause not in compact_causes:
                compact_causes.append(clause + ".")
    has_data = any(v is not None for v in summary.values()) or bool(evidence.get("critical_incidents"))
    if not has_data:
        compact_causes = ["Данных пока мало, поэтому причина остаётся гипотезой, а не точным диагнозом."]
    elif not compact_causes:
        compact_causes = ["Ошибка концентрируется на отдельных сложных моментах."]

    ultra_drills = {
        "D-STD-AIM-01": "прыжки до центра ноты",
        "D-STD-AIM-02": "короткие доводы без перелёта",
        "D-STD-TAP-01": "короткие серии с паузой",
        "D-STD-READ-01": "медленное чтение паттерна",
        "D-STD-RHY-01": "попадание ровно в ноль",
        "D-MN-JACK-01": "повторы без зажатия",
        "D-MN-LN-01": "удержание до конца хвоста",
        "D-MN-IND-01": "раздельная работа пальцев",
        "D-MN-ACC-01": "ровные попадания на низком BPM",
    }
    ultra_plans: list[str] = []
    for plan in plans:
        found = re.search(r"D-(?:STD|MN)-[A-Z]+-\d{2}", plan)
        if found and found.group(0) in ultra_drills:
            did = found.group(0)
            line = f"- **{did}**: {ultra_drills[did]}."
            if line not in ultra_plans and _mode_safe(line, playmode):
                ultra_plans.append(line)
    if not ultra_plans:
        fallback = "D-STD-RHY-01" if playmode == "standard" else "D-MN-ACC-01"
        ultra_plans = [f"- **{fallback}**: {ultra_drills[fallback]}."]

    def _compact_lead(text: str) -> str:
        head = text.split(":**", 1)[0] if ":**" in text else text
        head = head.split(" (", 1)[0]
        return head if head.endswith(":**") else head + ":**"

    compact_leads = [_compact_lead(leads[0] or "**Разобрал твой плей:**")]
    for lead in leads[1:]:
        alt = _compact_lead(lead)
        if alt != compact_leads[0] and alt not in compact_leads and _mode_safe(alt, playmode):
            compact_leads.append(alt)
            break
    if len(compact_leads) < 2:
        compact_leads.append("**Разобрал твой плей:**")
    closings = [
        "Потренируй это пару дней на тех же картах и сравни промахи.",
        "Потренируй это пару подходов и посмотри, ушли ли лишние ошибки.",
    ]

    count = min(3, max(len(compact_causes), len(ultra_plans), 2))
    variants: list[str] = []
    for i in range(count):
        lead = compact_leads[i % len(compact_leads)]
        fact_a = grounded_facts[i % len(grounded_facts)]
        fact_b = grounded_facts[(i + 1) % len(grounded_facts)]
        fact_line = fact_a if fact_a == fact_b else f"{fact_a}, {fact_b}."
        if not fact_line.endswith("."):
            fact_line += "."
        plan_a = ultra_plans[i % len(ultra_plans)]
        plan_b = ultra_plans[(i + 1) % len(ultra_plans)]
        plan_lines = plan_a if plan_a == plan_b else f"{plan_a}\n{plan_b}"
        variant = (
            f"{lead} {fact_line}\n\n"
            f"**Почему так происходит:** {compact_causes[i % len(compact_causes)]}\n\n"
            f"**Что делать:**\n{plan_lines}\n\n"
            f"{closings[i % len(closings)]}"
        )
        variants.append(variant)
    variants = list(dict.fromkeys(variants))
    return "root ::= " + _alts(variants) + "\n"
