from __future__ import annotations

import re
from typing import Any

from b0_fallback import DRILL_BY_TAG, TAG_REASON, _dominant_tag, _fmt, build_b0_answer


OBJECT_LABEL = {
    "circle": "круг",
    "slider": "слайдер",
    "spinner": "спиннер",
    "note": "нота",
    "long_note": "длинная нота",
    "chordjack": "джак-аккорд",
}

JUDGEMENT_LABEL = {
    "miss": "промах",
    "late": "позднее нажатие",
    "early": "раннее нажатие",
    "300": "точное попадание",
    "100": "попадание чуть мимо центра",
    "50": "попадание на границе окна",
}

HUMAN_TAG_REASON = {
    "underaim": "Курсор идёт в сторону цели, но останавливается чуть раньше зоны попадания. Рука недоводит движение — из-за этого нота не ловится даже при верном тайминге.",
    "overaim": "Движение проскакивает цель, и попадание срывается уже на откате. Слишком резкий размах вместо точного довода до центра ноты.",
    "reading_panic": "Паттерн читается в последний момент: курсор дёргается поздно, и движение не успевает выстроиться ровно к ноте.",
    "finger_lock": "Наведение уже на месте, а нажатие запаздывает. На быстрой серии пальцы как будто залипают и не успевают переключаться.",
    "stamina_drain": "К концу карты накапливается усталость: нажатия всё чаще уходят в late, а точность проседает именно на длинных отрезках.",
    "jack_lock": "Частые повторы в одной колонке сжимают пальцы. В итоге нота уходит в late или вообще пропускается, хотя рука вроде бы на месте.",
    "ln_early_release": "Палец отпускает длинную ноту раньше, чем заканчивается хвост. Обычно это привычка отпускать вместе с головой ноты, а не по концу удержания.",
    "ln_miss_tail": "Удержание длинной ноты срывается до завершения хвоста — палец соскальзывает или отпускается раньше времени.",
    "hand_desync": "Левая и правая руки расходятся по таймингу на аккордах: одна колонка попадает вовремя, вторая опаздывает.",
    "outer_finger_weakness": "Крайние пальцы работают заметно хуже средних: именно на них падает основная часть промахов и неточных попаданий.",
}


def question_intent(question: str | None, playmode: str | None = None) -> str:
    q = str(question or "").lower()
    if not q.strip():
        return "general"
    if playmode == "mania" and re.search(r"джак|джек|jack|двойк|двойн|аккорд|chord|трилл|trill|\bln\b|лонг\s*нот|long\s*note", q):
        return "mania_dense"
    if re.search(r"сингл\s*тап|single\s*tap|одн\w*\s+(?:пальц|кнопк|клавиш)|без\s+альт|не\s+хочу\s+(?:на\s+)?альт", q):
        return "timing"
    if re.search(r"жим|стрим|stream|поток", q):
        return "streams"
    if re.search(r"бёрст|бурст|burst|взрыв|спурт", q):
        return "bursts"
    if re.search(r"выносл|стамин|stamina|концовк|длинн\w*\s+карт", q):
        return "stamina"
    if re.search(r"аим|aim|навед|курсор|свип|снап|jump|прыжк|перескок|флоу|flow", q):
        return "aim"
    if re.search(r"читалк|читан|чтени|ридинг|reading|\bar\s*\d|плотност|сложн\w*\s+карт|хидден|hidden|\bhd\b|альт", q):
        return "reading"
    if re.search(r"тайминг|точност|аккурат|аккура|акура|аккур|accurac|\bur\b|оффсет|offset|ранн\w*|поздн\w*", q):
        return "timing"
    if re.search(r"карт|мап|beatmap|этой\s+карте", q):
        return "map"
    return "general"


def _pct(value: Any) -> str | None:
    if not isinstance(value, (int, float)):
        return None
    v = float(value) * 100 if float(value) <= 1 else float(value)
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _map_label(meta: dict[str, Any]) -> str | None:
    name = meta.get("map_name")
    version = meta.get("map_version")
    if name and version:
        return f"{name} [{version}]"
    return version or name or None


def _lead(evidence: dict[str, Any], question: str | None) -> str:
    meta = evidence.get("meta") or {}
    intent = question_intent(question, meta.get("playmode"))
    label = _map_label(meta)
    bpm = _fmt(meta.get("bpm"))
    density = _fmt(meta.get("density"))
    map_part = ""
    if label:
        extras = []
        if bpm != "нет данных":
            extras.append(f"{bpm} BPM")
        if density != "нет данных":
            extras.append(f"~{density} нот/с")
        map_part = f" на `{label}`" + (f" ({', '.join(extras)})" if extras else "")
    prefixes = {
        "streams": "Про жимку и стримы",
        "bursts": "Про быстрые серии",
        "stamina": "Про выносливость",
        "aim": "Про наведение",
        "reading": "Про чтение карты",
        "timing": "Про точность и тайминг",
        "mania_dense": "Про джеки и длинные ноты",
        "map": "Разбор карты",
        "general": "Разобрал твой плей",
    }
    lead = prefixes.get(intent, "Разобрал твой плей")
    count = meta.get("replay_count")
    multi = f" по {int(count)} реплеям" if isinstance(count, int) and count > 1 else ""
    if intent == "map" and label:
        extras = []
        if bpm != "нет данных":
            extras.append(f"{bpm} BPM")
        if density != "нет данных":
            extras.append(f"плотность ~{density} нот/с")
        return f"**{lead} {label}{multi}**" + (f" — {', '.join(extras)}." if extras else ".")
    return f"**{lead}{multi}{map_part}:**"


def _facts(evidence: dict[str, Any]) -> list[str]:
    summary = evidence.get("summary") or {}
    tapping = evidence.get("tapping") or {}
    aim = evidence.get("aim") or {}
    mania = evidence.get("mania") or {}
    meta = evidence.get("meta") or {}
    out: list[str] = []

    acc = _pct(summary.get("accuracy"))
    miss = summary.get("count_miss")
    combo = summary.get("combo")
    max_combo = summary.get("max_combo")
    ur = summary.get("ur") or tapping.get("std_dev_ms")
    parts = []
    if acc is not None:
        parts.append(f"точность {acc}%")
    if miss is not None:
        word = "промах" if int(miss) == 1 else ("промаха" if 2 <= int(miss) <= 4 else "промахов")
        parts.append(f"{_fmt(miss)} {word}")
    if combo is not None and max_combo is not None:
        parts.append(f"комбо {_fmt(combo)} из {_fmt(max_combo)}")
    if ur is not None:
        parts.append(f"UR {_fmt(ur)}")
    if parts:
        out.append("По цифрам: " + ", ".join(parts) + ".")

    if meta.get("playmode") == "standard":
        snap = aim.get("avg_snap_error_px")
        under = aim.get("undershoot_ratio")
        over = aim.get("overshoot_ratio")
        if snap is not None:
            detail = f"средняя ошибка наведения {_fmt(snap)} px"
            if under is not None:
                detail += f", недолётов {_fmt(under)}"
            if over is not None:
                detail += f", перелётов {_fmt(over)}"
            out.append("По наведению: " + detail + ".")
        mean = tapping.get("mean_offset_ms")
        if mean is not None:
            side = "раньше ноты" if float(mean) < -25 else ("позже ноты" if float(mean) > 25 else "почти в ноль")
            out.append(f"По таймингу: средний offset {_fmt(mean)} мс — нажатия идут {side}.")
    elif meta.get("playmode") == "mania":
        mean = tapping.get("mean_offset_ms")
        if mean is not None:
            side = "раньше ноты" if float(mean) < -25 else ("позже ноты" if float(mean) > 25 else "почти в ноль")
            out.append(f"По таймингу: средний offset {_fmt(mean)} мс — нажатия идут {side}.")
        hand = mania.get("hand_balance_ratio")
        ln = mania.get("ln_release_mean_offset_ms")
        if hand is not None:
            out.append(f"Баланс рук: {_fmt(hand)} — руки нагружены неравномерно.")
        if ln is not None:
            out.append(f"Отпускание длинных нот: {_fmt(ln)} мс относительно идеального момента.")
        bias = mania.get("column_bias_ms")
        if isinstance(bias, list):
            known = [v for v in bias if v is not None]
            if known:
                formatted = ", ".join(_fmt(v) for v in known)
                out.append(f"Смещение по колонкам: {formatted} мс.")

    incidents = evidence.get("critical_incidents") or []
    if incidents:
        top = incidents[0]
        t = _fmt(top.get("time_ms"))
        raw_obj = str(top.get("object_type") or "note")
        raw_judgement = str(top.get("judgement") or "miss")
        obj = OBJECT_LABEL.get(raw_obj, raw_obj)
        judgement = JUDGEMENT_LABEL.get(raw_judgement, raw_judgement)
        where = f" на {t} мс" if t != "нет данных" else ""
        detail = f"Самый заметный момент{where}: {obj}, {judgement}"
        distance = top.get("cursor_distance_px")
        radius = top.get("hit_radius_px")
        if distance is not None and radius is not None and float(distance) > float(radius):
            detail += f", курсор в {_fmt(distance)} px от цели при радиусе {_fmt(radius)} px"
        out.append(detail + ".")
    return out


HUMAN_TAG_REASON_SHORT = {
    "underaim": "Курсор не дотягивает до зоны попадания, поэтому нота срывается даже при верном тайминге.",
    "overaim": "Движение проскакивает цель, и попадание ломается на откате вместо точного довода.",
    "reading_panic": "Паттерн читается в последний момент, и движение не успевает выстроиться к ноте.",
    "finger_lock": "Наведение на месте, а нажатие запаздывает — пальцы залипают на быстрой серии.",
    "stamina_drain": "К концу карты накапливается усталость, нажатия уходят в late, точность проседает.",
    "jack_lock": "Повторы в одной колонке сжимают пальцы, нота уходит в late или пропускается.",
    "ln_early_release": "Палец отпускает длинную ноту раньше конца хвоста, вместе с головой ноты.",
    "ln_miss_tail": "Удержание длинной ноты срывается до завершения хвоста.",
    "hand_desync": "Руки расходятся по таймингу на аккордах: одна колонка вовремя, вторая опаздывает.",
    "outer_finger_weakness": "Крайние пальцы работают хуже средних, на них падает основная часть промахов.",
}


def _intent_tag(evidence: dict[str, Any], question: str | None) -> str | None:
    """Pick the grounded cause tag that matches both the evidence and the player's question."""
    incidents = evidence.get("critical_incidents") or []
    dominant = _dominant_tag(incidents)
    meta = evidence.get("meta") or {}
    mode = meta.get("playmode")
    intent = question_intent(question, mode)
    aim = evidence.get("aim") or {}
    tapping = evidence.get("tapping") or {}
    summary = evidence.get("summary") or {}
    mania = evidence.get("mania") or {}
    top = incidents[0] if incidents else {}
    distance = top.get("cursor_distance_px")
    radius = top.get("hit_radius_px")
    far_aim = (
        distance is not None
        and radius is not None
        and float(distance) > float(radius) * 1.5
    )

    if mode == "standard":
        if intent == "aim":
            if dominant in {"underaim", "overaim"}:
                return dominant
            if far_aim or (aim.get("avg_snap_error_px") is not None and float(aim["avg_snap_error_px"]) > 30):
                over = aim.get("overshoot_ratio")
                under = aim.get("undershoot_ratio")
                if over is not None and under is not None and float(over) > float(under):
                    return "overaim"
                return "underaim"
        if intent in {"streams", "bursts", "stamina", "timing"}:
            if dominant in {"finger_lock", "stamina_drain"}:
                return dominant
            if summary.get("count_miss") or tapping.get("std_dev_ms"):
                return "finger_lock" if (tapping.get("mean_offset_ms") or 0) >= 0 else "stamina_drain"
        if intent == "reading" and dominant == "reading_panic":
            return "reading_panic"
    elif mode == "mania" and intent == "mania_dense":
        if dominant in {"jack_lock", "ln_early_release", "ln_miss_tail", "hand_desync", "outer_finger_weakness"}:
            return dominant
        density = meta.get("density")
        if (summary.get("count_miss") or 0) > 10 and density is not None and float(density) > 8:
            return "jack_lock"
        if mania.get("ln_release_mean_offset_ms") is not None:
            return "ln_early_release"
    return dominant


def _timing_direction(evidence: dict[str, Any], question: str | None) -> str:
    """Resolve direction from replay metrics; question wording is not evidence."""
    tapping = evidence.get("tapping") or {}
    bias = str(tapping.get("bias") or "").lower()
    if bias in {"early", "late", "balanced"}:
        return bias
    try:
        mean = float(tapping.get("mean_offset_ms"))
    except (TypeError, ValueError):
        return ""
    if mean <= -5:
        return "early"
    if mean >= 5:
        return "late"
    return "balanced"


def _cause(evidence: dict[str, Any], question: str | None) -> str:
    from root_causes import root_cause_reason

    deep = root_cause_reason(evidence, question)
    if deep:
        return deep
    incidents = evidence.get("critical_incidents") or []
    tag = _intent_tag(evidence, question)
    meta = evidence.get("meta") or {}
    density = _fmt(meta.get("density"))
    intent = question_intent(question, meta.get("playmode"))
    if tag and tag in HUMAN_TAG_REASON_SHORT:
        if tag == "finger_lock":
            direction = _timing_direction(evidence, question)
            if direction == "early":
                reason = "Наведение на месте, а нажатие уходит раньше ноты — пальцы забегают вперёд и срывают быструю серию."
            elif direction == "late":
                reason = "Наведение на месте, а нажатие запаздывает — пальцы залипают на быстрой серии."
            else:
                reason = "По метрикам реплея устойчивое раннее или позднее смещение не подтверждено."
        elif tag == "stamina_drain" and _timing_direction(evidence, question) == "early":
            reason = "К концу карты пальцы не держат ровный ритм и начинают забегать вперёд, точность проседает."
        else:
            reason = HUMAN_TAG_REASON_SHORT[tag]
        if intent in {"streams", "mania_dense"} and density != "нет данных":
            reason += f" При плотности ~{density} нот/с запас на ошибку небольшой."
        return "**Почему так происходит:** " + reason
    if intent == "aim" and meta.get("playmode") == "standard":
        return "**Почему так происходит:** по цифрам наведение держится, но промахи привязаны к далёким от цели движениям."
    if incidents or summary_has_data(evidence):
        return "**Почему так происходит:** устойчивый тип ошибки по реплею не выделился — промахи разбросаны, ниже базовый план."
    return "**Почему так происходит:** данных мало; пришли скор с реплеем, и я разберу конкретные ноты и тайминги."


def summary_has_data(evidence: dict[str, Any]) -> bool:
    summary = evidence.get("summary") or {}
    return any(v is not None for v in summary.values())


HUMAN_DRILL_TEXT = {
    "D-STD-AIM-01": "Возьми карту чуть сложнее по CS и замедли её на десять процентов. Отрабатывай короткие прыжки и спокойно доводи курсор до центра ноты, без рывка. Признак прогресса: средняя ошибка наведения и доля недолётов идут вниз.",
    "D-STD-AIM-02": "Погоняй широкие углы на пониженной скорости: перед нотой делай короткую остановку и выходи из угла мягко, не проскакивая цель. Признак прогресса: перелётов становится меньше.",
    "D-STD-TAP-01": "Короткие серии на несколько нот с небольшим шагом скорости и отдыхом между подходами. Следи, чтобы пальцы не зажимались и не сбивали ритм к концу серии. Признак прогресса: проседание точности на длинных отрезках уменьшается, поздних нажатий меньше.",
    "D-STD-READ-01": "Поставь низкий AR на плотной карте и сбавь скорость до комфортной. Читай паттерн на подходе, а не в последний момент. Признак прогресса: ошибок из-за позднего чтения и промахов на плотных местах становится меньше.",
    "D-STD-RHY-01": "Возьми карту с высоким OD и ровным паттерном, лови момент нажатия ровно в ноль, не забегая вперёд и не опаздывая. Признак прогресса: средний offset ближе к нулю, UR и разброс нажатий падают.",
    "D-MN-JACK-01": "Короткие серии повторов в одной колонке с отдыхом между ними. Держи предплечье расслабленным, удары ровными, не зажимай пальцы. Признак прогресса: поздних нажатий и пропусков на джеках становится меньше.",
    "D-MN-LN-01": "Отдельно потренируй отпускание длинных нот: считай удержание до конца хвоста и отпускай точно в момент релиза, а не раньше. Признак прогресса: ранних отпусканий и сорванных хвостов становится меньше.",
    "D-MN-IND-01": "Развязка крайних пальцев через медленные триллы и паттерны с чередованием рук. Начни с чистого тайминга на низкой скорости, только потом добавляй темп. Признак прогресса: разница между пальцами и руками уменьшается.",
    "D-MN-ACC-01": "На низком BPM и стабильном скроллспиде лови ровные точные попадания без спама: важна синхронизация рук, а не скорость. Признак прогресса: UR падает, баланс рук выравнивается.",
}


HUMAN_DRILL_TEXT_SHORT = {
    "D-STD-AIM-01": "Замедли карту и отрабатывай короткие прыжки, спокойно доводя курсор до центра ноты.",
    "D-STD-AIM-02": "Погоняй широкие углы на пониженной скорости с короткой остановкой перед нотой, без проскока.",
    "D-STD-TAP-01": "Короткие серии с небольшим шагом скорости и отдыхом, без зажима пальцев.",
    "D-STD-READ-01": "Низкий AR и комфортная скорость: читай паттерн на подходе, а не в последний момент.",
    "D-STD-RHY-01": "Метроном с узким окном попадания: лови момент ровно в ноль, без забегания вперёд.",
    "D-MN-JACK-01": "Короткие серии повторов в одной колонке с отдыхом, ровные удары без зажима.",
    "D-MN-LN-01": "Отдельно отрабатывай отпускание длинных нот точно по концу хвоста.",
    "D-MN-IND-01": "Медленные триллы и чередование рук для развязки крайних пальцев.",
    "D-MN-ACC-01": "Низкий BPM и ровные точные попадания: важна синхронизация рук, а не скорость.",
}


def _plan(evidence: dict[str, Any], question: str | None = None) -> str:
    registry = _load_registry()
    tag = _intent_tag(evidence, question)
    meta = evidence.get("meta") or {}
    playmode = meta.get("playmode")
    intent = question_intent(question, playmode)
    priority = list(DRILL_BY_TAG.get(tag, []))
    if playmode == "standard":
        if intent == "aim" and not any(d.startswith("D-STD-AIM") for d in priority):
            aim = evidence.get("aim") or {}
            over = aim.get("overshoot_ratio")
            under = aim.get("undershoot_ratio")
            priority.insert(0, "D-STD-AIM-02" if (over is not None and under is not None and float(over) > float(under)) else "D-STD-AIM-01")
        elif intent in {"streams", "bursts", "stamina"} and not any(d in {"D-STD-TAP-01", "D-STD-RHY-01"} for d in priority):
            priority.insert(0, "D-STD-TAP-01")
    elif playmode == "mania" and intent == "mania_dense":
        ln = evidence.get("mania") or {}
        if ln.get("ln_release_mean_offset_ms") is not None or any(
            (i.get("auto_tag") or "").startswith("ln_") for i in (evidence.get("critical_incidents") or [])
        ):
            priority.insert(0, "D-MN-LN-01")
        elif not any(d in {"D-MN-JACK-01", "D-MN-LN-01"} for d in priority):
            priority.insert(0, "D-MN-JACK-01")
    drills = [registry[d] for d in priority if d in registry and registry[d].get("playmode") == playmode][:1]
    if not drills:
        fallback = "D-STD-RHY-01" if playmode == "standard" else "D-MN-ACC-01"
        if fallback in registry:
            drills = [registry[fallback]]
    if not drills:
        return "**Что делать:** пока нечего рекомендовать — нет ни метрик, ни реплея."
    drill = drills[0]
    description = HUMAN_DRILL_TEXT_SHORT.get(drill["id"], str(drill.get("method") or "").split(".")[0])
    return f"**Что делать:**\n- **{drill['id']}** ({drill['name']}): {description}"


def _load_registry() -> dict[str, dict[str, Any]]:
    import json
    from pathlib import Path

    path = Path(__file__).with_name("drill_registry.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data.get("drills", [])}


def _closing(evidence: dict[str, Any], question: str | None = None) -> str:
    incidents = evidence.get("critical_incidents") or []
    if not incidents and not summary_has_data(evidence):
        return "Пока это только ориентир: со скором и реплеем разбор станет точнее."
    if not incidents:
        return "Реплей с таймингами не подгружен, поэтому оценка только по доступным цифрам."
    meta = evidence.get("meta") or {}
    intent = question_intent(question, meta.get("playmode"))
    if intent == "aim":
        return "Потренируй это пару дней на тех же картах и сравни ошибку наведения и промахи."
    if intent in {"streams", "bursts", "stamina"}:
        return "Потренируй это пару дней и сравни UR и число промахов на той же карте."
    if intent == "mania_dense":
        return "Потренируй это пару дней и сравни промахи и ровность рук на плотных участках."
    return "Потренируй это пару дней и сравни точность, UR и промахи по цифрам."


def build_human_variants(
    evidence: dict[str, Any],
    question: str | None = None,
    registry: dict[str, Any] | None = None,
) -> list[str]:
    """Finite set of compact, natural, fully evidence-grounded answer variants.

    Used both for the deterministic human fallback and for the strict B1 grammar:
    B1 composes a fluent reply from grounded blocks and cannot invent facts.
    Variants stay short so CPU inference finishes inside the Worker request window.
    """
    lead = _lead(evidence, question)
    facts = _facts(evidence)
    fact_block = " ".join(facts[:3]) if facts else "Пока нет ни точности, ни таймингов, ни инцидентов — судить не по чему."
    cause = _cause(evidence, question)
    plan = _plan(evidence, question)
    closing = _closing(evidence, question)

    alt_fact = " ".join(reversed(facts[:2])) if len(facts) >= 2 else fact_block
    variants = [
        "\n\n".join([f"{lead} {fact_block}", cause, plan, closing]),
        "\n\n".join([f"{lead}\n\n{alt_fact}", cause, plan, closing]),
    ]
    return variants


def build_human_answer(evidence: dict[str, Any], question: str | None = None) -> str:
    return build_human_variants(evidence, question)[0]


def build_human_grammar(
    evidence: dict[str, Any],
    question: str | None = None,
    registry: dict[str, Any] | None = None,
) -> str:
    """GBNF letting B1 choose a grounded human phrasing of the analysis."""
    variants = build_human_variants(evidence, question, registry)
    alts = " | ".join('"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "\\n") + '"' for v in variants)
    return f"root ::= {alts}\n"
