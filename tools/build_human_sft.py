#!/usr/bin/env python3
r"""Build a human-sounding, diverse SFT corpus from the validated deep-teacher rows.

Fixes the two defects found in train_1p5b_final.jsonl:
  * 846/852 responses shared the exact same boilerplate closing sentence;
  * only 55 distinct questions across 852 rows.

Guidelines follow the Humanize skill (D:\tools\skills\humanize): concrete
actions and numbers, no negative parallelisms ("not X, but Y"), no rule-of-three
padding, no tidy AI sign-offs, varying sentence length.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "training" / "v2"
sys.path.insert(0, str(V2))

from coach_engine import _question_intent  # noqa: E402
from contract_validator import validate_coach_response  # noqa: E402

SOURCE = V2 / "train_1p5b_final.jsonl"
OUTPUT = V2 / "train_1p5b_human.jsonl"
REGISTRY = V2 / "drill_registry.json"

BOILERPLATE = re.compile(
    r"\s*Потренируй это (?:пару подходов|и сравни (?:ошибки|промахи)) и сравни (?:промахи|ошибки) на той же карте\.?\s*$",
    re.I,
)

CLOSERS = {
    "D-STD-TAP-01": [
        "Две серии по 5–9 нот, между ними пауза. Следи за вторым пальцем: он первым залипает.",
        "Поставь метроном на +5 BPM к карте и лови ровный шаг без разгона.",
        "Сыграй плотный кусок на 90% скорости, считая удары вслух.",
        "Возьми короткие серии и делай паузу до полного отпускания клавиши.",
        "Пройди один и тот же отрезок трижды, каждый раз чуть медленнее разгона.",
        "Следи за рукой на стыке серий, именно там накапливается напряжение.",
    ],
    "D-STD-AIM-01": [
        "Пройди прыжки на -5% скорости и посмотри, до какой ноты не доходит курсор.",
        "Отработай длинные переходы на одной карте, не меняя сенс.",
        "Разбери три самых дальних прыжка по отдельности, по одному подходу каждый.",
        "Лови центр ноты на приземлении, без рывка перед ударом.",
        "Сыграй прыжки с метрономом и проверь, где курсор опаздывает.",
    ],
    "D-STD-AIM-02": [
        "На широких углах замедлись перед поворотом и зафиксируйся на ноте.",
        "Пройди углы на -5% скорости, стараясь не перелетать за цель.",
        "Отработай выход из крайних точек отдельными короткими подходами.",
        "Сравни два подхода: с резким рывком и с плавным доведением.",
    ],
    "D-STD-READ-01": [
        "Сыграй плотный участок с -10% скорости и прочитай паттерн до первого удара.",
        "Пройди этот кусок в хиддене на низкой скорости, глядя на форму, а не на тайминг.",
        "Разбей плотный отрезок на две части и читай их по очереди.",
        "Повтори участок без модов, но с замедлением, чтобы увидеть где взгляд спотыкается.",
    ],
    "D-STD-RHY-01": [
        "Включи метроном на BPM карты и лови ровные удары без подгонки под музыку.",
        "Отметь, на какой доле ты забегаешь, и сыграй этот кусок ещё раз медленнее.",
        "Пройди ровный отрезок под метроном, считая доли про себя.",
        "Сравни первые и последние 20 секунд: где разброс по таймингу больше.",
    ],
    "D-MN-JACK-01": [
        "Пройди джеки на -5% скорости с расслабленной кистью и ровным ударом.",
        "Два коротких подхода по 20 секунд, между ними разжать пальцы.",
        "Сыграй аккорды тише обычного, чтобы рука не зажималась.",
        "Лови ровный интервал между ударами, не ускоряясь на плотных местах.",
    ],
    "D-MN-LN-01": [
        "Отработай релизы длинных нот под метроном, не отпуская раньше окна.",
        "Пройди кусок с длинными нотами на -5% скорости и посмотри, где палец уходит рано.",
        "Держи ноту до конца хвоста, считая доли про себя.",
        "Разбери пять самых ранних релизов и повтори только их.",
    ],
    "D-MN-IND-01": [
        "Развяжи пальцы на медленных триллах, по одной руке за подход.",
        "Пройди триллы на -10% скорости, не форсируя громкость удара.",
        "Сыграй короткие триллы с паузой между подходами, чтобы не зажимать кисть.",
        "Лови ровный шаг крайних пальцев под метроном.",
    ],
    "D-MN-ACC-01": [
        "Синхронизируй руки на аккордах под метроном, без ускорения.",
        "Пройди плотный кусок тише обычного и сверь момент удара обеих рук.",
        "Отработай аккорды отдельно, по два подхода с паузой.",
        "Сравни разброс между руками на первых и последних нотах.",
    ],
}

DEFAULT_CLOSERS = [
    "Повтори проблемный отрезок отдельно, не прогоняя карту целиком.",
    "Сыграй этот кусок дважды на одной скорости и посмотри, что меняется.",
    "Разбери три конкретных промаха и повтори только те места.",
    "Снизь скорость на один шаг и отработай ровное прохождение.",
]

QUESTION_VARIANTS = {
    "streams": [
        "как перестать залипать на стримах?",
        "пальцы не отпускаются на плотных сериях, что делать?",
        "почему стримы идут рывками?",
        "как играть техно?",
        "разбери мой плей, стримы сыплются",
        "что подтянуть в стримах?",
        "на длинных сериях рука зажимается, почему?",
        "как ровно жать быстрые серии без залипания?",
        "стримы на высоком BPM разваливаются, в чём дело?",
        "почему я опаздываю на плотных участках?",
        "как натренировать отпускание клавиш?",
        "подскажи упражнение под стримы",
        "рука не успевает между нотами, помоги",
        "что не так с моим таймингом на стримах?",
        "разминку перед стримами как сделать?",
        "как тренироваться, чтобы не залипали пальцы?",
    ],
    "aim": [
        "как реже промахиваться по дальним нотам?",
        "не дохожу до цели на прыжках, почему?",
        "курсор перелетает на резких углах, что делать?",
        "как улучшить наведение?",
        "разбери мои промахи по аиму",
        "почему я не попадаю по дальным нотам?",
        "перелетаю или недотягиваю, подскажи",
        "как тренировать прыжки и углы?",
        "аим рассыпается на конце карты, почему?",
        "что подтянуть в наведении?",
        "свипы на широких углах не работают, помоги",
        "как ловить центр ноты на прыжках?",
        "почему промахи на длинных переходах?",
    ],
    "timing": [
        "почему точность проседает?",
        "как выровнять тайминг?",
        "я забегаю вперёд, что делать?",
        "почему опаздываю на нотах?",
        "разбери мой тайминг",
        "как реже ловить early и late?",
        "UR высокий, с чего начать?",
        "не могу поймать ровный ритм, подскажи",
        "точность плавает по карте, почему?",
        "как тренироваться под метроном?",
        "что не так с моими нажатиями?",
        "почему я теряю аккуратность к концу?",
    ],
    "reading": [
        "не успеваю читать плотные участки, что делать?",
        "паникую на сложных паттернах, почему?",
        "как научиться читать карту заранее?",
        "в хиддене рассыпаюсь, подскажи",
        "разбери мои промахи на чтении",
        "как тренировать чтение паттернов?",
        "сложные места не читаются, с чего начать?",
        "почему глаз не поспевает за нотами?",
        "что подтянуть в чтении карты?",
        "плотность сбивает, помоги разобраться",
    ],
    "mania_jack": [
        "на джеках пальцы зажимаются, почему?",
        "аккорды уходят поздно, что делать?",
        "как не зажиматься на джеках?",
        "руки не синхронизируются на аккордах",
        "джеки сыплются к концу карты, помоги",
        "как тренировать ровные джеки?",
        "разбери мой плей на джеках",
        "пальцы не разжимаются между аккордами",
    ],
    "mania_ln": [
        "рано отпускаю длинные ноты, в чём причина?",
        "как попадать в релиз длинной ноты?",
        "LN уходят раньше времени, подскажи",
        "длинные ноты сыплются, помоги разобраться",
        "как тренировать удержание нот?",
        "разбери мои ранние релизы",
        "палец отпускает до конца хвоста, почему?",
    ],
    "mania_trill": [
        "триллы и крайние пальцы срываются, почему?",
        "как развязать пальцы на триллах?",
        "руки работают неравномерно, что делать?",
        "крайние пальцы ошибаются, помоги",
        "как тренировать триллы на мании?",
        "разбери мои срывы на триллах",
    ],
    "mania_timing": [
        "как выровнять точность в мании?",
        "почему мана теряет синхронизацию?",
        "руки бьют не вместе, что делать?",
        "как тренировать аккуратность на мании?",
        "разбери тайминг моих аккордов",
    ],
    "bursts": [
        "как играть короткие бёрсты?",
        "на взрывных сериях пальцы не успевают, помоги",
        "что подтянуть в бёрстах?",
        "как тренировать скорость на коротких участках?",
    ],
    "stamina": [
        "как не терять точность к концу карты?",
        "на длинной дистанции всё рассыпается, помоги",
        "как натренировать выносливость?",
        "последняя треть карты разваливается, почему?",
    ],
    "general": [
        "разбери мой плей и дай конкретный совет",
        "что мне подтянуть в первую очередь?",
        "как мне разминаться и тренироваться?",
        "посмотри мои последние скоры и подскажи упражнение",
        "как улучшить игру по этим реплеям?",
        "что не так в моих последних плеях?",
        "посоветуй, над чем поработать",
        "как мне сегодня потренироваться?",
        "дай план тренировки по этому плею",
        "что сделать, чтобы играть чище?",
    ],
}


def map_intent(row: dict) -> str:
    q_intent = _question_intent(row.get("question"))
    if q_intent:
        return q_intent
    rc = str(row.get("root_cause") or "").lower()
    mode = (row.get("evidence") or {}).get("meta", {}).get("playmode") or row.get("playmode")
    if mode == "mania":
        if "ln" in rc or "release" in rc:
            return "mania_ln"
        if "trill" in rc or "ind" in rc:
            return "mania_trill"
        if "jack" in rc or "chord" in rc:
            return "mania_jack"
        return "mania_timing"
    if "aim" in rc or "undershoot" in rc or "overshoot" in rc:
        return "aim"
    if "read" in rc or "density" in rc:
        return "reading"
    if "timing" in rc or "offset" in rc or "ur" in rc:
        return "timing"
    if "stream" in rc or "tap" in rc or "stamina" in rc:
        return "streams"
    return "general"


def pick_drill(text: str) -> str:
    drills = re.findall(r"D-(?:STD|MN)-[A-Z]+-\d{2}", text or "")
    return drills[0] if drills else ""


def clean_body(text: str) -> str:
    body = BOILERPLATE.sub("", text).rstrip()
    return body


def main() -> None:
    rng = random.Random(20261230)
    rows = [json.loads(l) for l in SOURCE.read_text(encoding="utf-8").splitlines() if l.strip()]
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))

    out_rows: list[dict] = []
    dropped = 0
    seen_pairs: set[tuple[str, str]] = set()
    for row in rows:
        intent = map_intent(row)
        variants = QUESTION_VARIANTS.get(intent) or QUESTION_VARIANTS["general"]
        q = rng.choice(variants)
        body = clean_body(str(row.get("teacher_response") or ""))
        drill = pick_drill(body)
        closers = CLOSERS.get(drill, DEFAULT_CLOSERS)
        if rng.random() < 0.55:
            closer = rng.choice(closers)
            body = body.rstrip() + "\n\n" + closer
        ok, _ = validate_coach_response(body, row["evidence"], registry)
        if not ok:
            # Fall back to the untouched validated body so no invalid row enters training.
            body = clean_body(str(row.get("teacher_response") or ""))
            ok, _ = validate_coach_response(body, row["evidence"], registry)
        if not ok:
            dropped += 1
            continue
        key = (q, body)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        item = dict(row)
        item["question"] = q
        item["teacher_response"] = body
        item["source"] = "humanized_sft"
        out_rows.append(item)

    # Rebalance under-represented reading and mania drills with new question/closer pairs.
    counts = Counter(pick_drill(str(r.get("teacher_response") or "")) for r in out_rows)
    targets = {
        "D-STD-READ-01": 160,
        "D-MN-JACK-01": 150,
        "D-MN-LN-01": 140,
        "D-MN-IND-01": 150,
        "D-MN-ACC-01": 120,
    }
    by_drill: dict[str, list[dict]] = {}
    for r in out_rows:
        d = pick_drill(str(r.get("teacher_response") or ""))
        if d:
            by_drill.setdefault(d, []).append(r)
    for drill, target in targets.items():
        seeds = by_drill.get(drill, [])
        if not seeds:
            continue
        intent = {
            "D-STD-READ-01": "reading",
            "D-MN-JACK-01": "mania_jack",
            "D-MN-LN-01": "mania_ln",
            "D-MN-IND-01": "mania_trill",
            "D-MN-ACC-01": "mania_timing",
        }[drill]
        variants = QUESTION_VARIANTS[intent]
        closers = CLOSERS[drill]
        guard = 0
        while counts[drill] < target and guard < target * 200:
            guard += 1
            seed = rng.choice(seeds)
            q = rng.choice(variants)
            body = clean_body(str(seed["teacher_response"]))
            body = body.rstrip() + "\n\n" + rng.choice(closers)
            ok, _ = validate_coach_response(body, seed["evidence"], registry)
            if not ok or (q, body) in seen_pairs:
                continue
            seen_pairs.add((q, body))
            item = dict(seed)
            item["question"] = q
            item["teacher_response"] = body
            item["source"] = "humanized_sft_balanced"
            out_rows.append(item)
            counts[drill] += 1

    rng.shuffle(out_rows)
    with OUTPUT.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    uniq_q = len({str(r.get("question", "")).lower().strip() for r in out_rows})
    uniq_tail = len({" ".join(str(r["teacher_response"]).split()[-10:]) for r in out_rows})
    print(f"WROTE {OUTPUT} rows={len(out_rows)} dropped={dropped} unique_questions={uniq_q} unique_tails={uniq_tail}")
    print("DRILLS", counts.most_common())


if __name__ == "__main__":
    main()
