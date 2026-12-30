from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REQUIRED_SECTIONS = ["Вердикт:", "Доказательства:", "Почему:", "Упражнение:", "Уверенность:"]
CONFIDENCE = {"Высокая", "Средняя", "Низкая", "Недостаточно данных"}
DRILL_ID_RE = re.compile(r"\bD-(?:STD|MN)-[A-Z]+-\d{2}\b")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z0-9_%-])")

MANIA_FORBIDDEN = [
    "aim", "cursor", "overshoot", "underaim", "snap", "мыш", "планшет", "сенс", "tablet", "mouse",
]
STANDARD_FORBIDDEN = [
    "колонк", "long note", "ln ", "ln-", "release", "jack", "hand desync",
]


def _load_registry(drill_registry: dict[str, Any] | str | Path) -> dict[str, dict[str, Any]]:
    if isinstance(drill_registry, (str, Path)):
        data = json.loads(Path(drill_registry).read_text(encoding="utf-8"))
    else:
        data = drill_registry
    drills = data.get("drills", data) if isinstance(data, dict) else data
    if isinstance(drills, dict):
        return drills
    return {item["id"]: item for item in drills}


def _flatten_numbers(value: Any, out: set[str], prefix: str = "") -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten_numbers(v, out, prefix=f"{prefix}.{k}" if prefix else k)
        return
    if isinstance(value, list):
        for v in value:
            _flatten_numbers(v, out, prefix)
        return
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        out.add(str(value))
        out.add(str(float(value)))
        return
    if isinstance(value, float):
        # keep common textual forms
        out.add(str(value))
        out.add(f"{value:.2f}".rstrip("0").rstrip("."))
        out.add(f"{value:.1f}".rstrip("0").rstrip("."))
        out.add(str(int(value))) if value.is_integer() else None
        # percent-like accuracy forms
        if 0 <= value <= 1:
            pct = value * 100
            out.add(f"{pct:.2f}".rstrip("0").rstrip("."))
            out.add(f"{pct:.1f}".rstrip("0").rstrip("."))
        return
    if isinstance(value, str):
        s = value.strip()
        # numbers appearing inside evidence string fields (e.g. map title) are grounded too
        for token in NUMBER_RE.findall(s):
            out.add(token)
            out.add(token.rstrip("%"))
            out.add(token.rstrip("%").replace(".", ","))
        # allow numeric strings that appear as evidence values (e.g. judgement "50")
        try:
            num = float(s.replace(",", "."))
        except ValueError:
            return
        out.add(s)
        out.add(s.replace(".", ","))
        if num.is_integer():
            out.add(str(int(num)))
        else:
            out.add(f"{num:.2f}".rstrip("0").rstrip("."))
        return


def _allowed_numbers(evidence: dict[str, Any], registry: dict[str, dict[str, Any]] | None = None) -> set[str]:
    allowed: set[str] = set()
    _flatten_numbers(evidence, allowed)
    # common derived/formatting values
    summary = evidence.get("summary") or {}
    acc = summary.get("accuracy")
    if isinstance(acc, (int, float)):
        pct = float(acc) * 100
        for v in [pct, round(pct, 2), round(pct, 1), round(pct)]:
            s = f"{v:.2f}".rstrip("0").rstrip(".")
            allowed.add(s)
            allowed.add(s.replace(".", ","))
    # allow numbers from fixed drill registry text (instructions, not score claims)
    if registry:
        for drill in registry.values():
            for field in ("name", "method", "metric", "id"):
                val = drill.get(field)
                if isinstance(val, str):
                    for raw in _numbers_in_text(val):
                        token = raw.rstrip("%")
                        allowed.add(token)
                        allowed.add(token.replace(".", ","))
                        allowed.add(raw)
    normalized = set()
    for item in allowed:
        normalized.add(item)
        normalized.add(item.replace(".", ","))
    return normalized


def _numbers_in_text(text: str) -> list[str]:
    # remove drill IDs before scanning
    masked = DRILL_ID_RE.sub(" ", text)
    # "???-100" / "???-50" are labels, not negative numbers
    masked = re.sub(r"(?<=[A-Za-z?-??-?])-(?=\d)", " ", masked)
    return [m.group(0) for m in NUMBER_RE.finditer(masked)]


def validate_coach_response(
    response_text: str,
    evidence: dict[str, Any],
    drill_registry: dict[str, Any] | str | Path,
) -> tuple[bool, str]:
    if not isinstance(response_text, str) or not response_text.strip():
        return False, "empty response"

    clean = re.sub(r"\s*\[end of text\]\s*$", "", response_text).strip()
    is_legacy = "Вердикт:" in clean and "Доказательства:" in clean

    if is_legacy:
        for section in REQUIRED_SECTIONS:
            if section not in clean:
                return False, f"missing section: {section}"

        # confidence: accept a known value at the start of the line,
        # ignoring trailing junk like "[end of text]" from llama.cpp EOS artifacts.
        conf_match = re.search(r"Уверенность:\s*([^\n\r]+)", clean)
        raw_conf = conf_match.group(1).strip() if conf_match else ""
        confidence = ""
        for known in sorted(CONFIDENCE, key=len, reverse=True):
            if raw_conf == known or raw_conf.startswith(known + " ") or raw_conf.startswith(known + "."):
                confidence = known
                break
        if not confidence:
            confidence = raw_conf
        if confidence not in CONFIDENCE:
            return False, f"invalid confidence: {confidence}"
    else:
        # Human-readable delivery contract: markdown paragraphs with a cause,
        # an actionable drill and grounded facts instead of rigid field labels.
        if len(clean) < 80:
            return False, "human response too short"
        if "**Почему так происходит:**" not in clean or "**Что делать:**" not in clean:
            return False, "human response missing cause or action plan"
        if clean.count("\n\n") < 2:
            return False, "human response lacks paragraph structure"
        if "=нет данных" in clean or "нет данных/нет данных" in clean:
            return False, "raw missing-data placeholder in response"
        closings = ("Потренируй это", "Пока это только ориентир", "Реплей с таймингами")
        last_line = next((line.strip() for line in reversed(clean.splitlines()) if line.strip()), "")
        last_word = last_line.split()[-1] if last_line.split() else ""
        complete_ending = len(last_line) >= 25 and last_line.endswith((".", "!", "?"))
        # A full drill bullet without a trailing period is complete, unlike a
        # truncated word ("...улучшить ст").
        complete_drill_bullet = (
            last_line.startswith("- **D-")
            and len(last_line) >= 60
            and len(last_word.rstrip("*`.,:;!?")) >= 4
        )
        if not (complete_ending or complete_drill_bullet or any(marker in clean for marker in closings)):
            return False, "human response truncated (missing closing)"

    registry = _load_registry(drill_registry)
    playmode = ((evidence.get("meta") or {}).get("playmode"))
    drill_ids = DRILL_ID_RE.findall(response_text)
    if not drill_ids:
        return False, "no drill id"
    unknown = [d for d in drill_ids if d not in registry]
    if unknown:
        return False, f"unknown drill ids: {', '.join(sorted(set(unknown)))}"
    wrong_mode = [d for d in drill_ids if registry[d].get("playmode") != playmode]
    if wrong_mode:
        return False, f"drill mode mismatch: {', '.join(sorted(set(wrong_mode)))}"

    # Forbidden mode terms: reject only on 2+ distinct hits.
    # A single passing mention (often from restating rules) is tolerated;
    # grounded numbers / drill / confidence checks stay strict.
    low = response_text.lower()
    if playmode == "mania":
        bad = sorted({w for w in MANIA_FORBIDDEN if w in low})
        if len(bad) >= 2:
            return False, f"mania response contains forbidden terms: {', '.join(bad)}"
    if playmode == "standard":
        bad = sorted({w for w in STANDARD_FORBIDDEN if w in low})
        if len(bad) >= 2:
            return False, f"standard response contains forbidden terms: {', '.join(bad)}"

    allowed = _allowed_numbers(evidence, registry)
    # also allow drill numeric parts not needed since IDs masked; allow 0-100 style? no
    bad_numbers = []
    for raw in _numbers_in_text(response_text):
        token = raw.rstrip("%")
        token_norm = token.replace(",", ".")
        # allow integers that appear as common rounded forms of allowed floats
        # osu! judgement literals are domain words, not invented metrics
        ok = token in {"300", "100", "50"} or token in allowed or token_norm in allowed or token.replace(".", ",") in allowed
        if not ok:
            # allow a rounded integer if any allowed float rounds to it
            try:
                num = float(token_norm)
            except ValueError:
                num = None
            if num is not None:
                # tolerate rounding to int for values present
                rounded_ok = False
                for a in allowed:
                    try:
                        av = float(a.replace(",", "."))
                    except ValueError:
                        continue
                    if abs(av - num) <= 0.05 or (av != 0 and abs(av - num) / max(abs(av), 1) <= 0.01):
                        rounded_ok = True
                        break
                    if round(av) == num or round(av, 1) == num:
                        rounded_ok = True
                        break
                ok = rounded_ok
        if not ok:
            bad_numbers.append(raw)
    if bad_numbers:
        return False, f"numbers not grounded in evidence: {', '.join(bad_numbers[:8])}"

    # evidence reference sanity: legacy requires bullets, human requires a fact paragraph
    if is_legacy:
        if "- " not in clean.split("Доказательства:", 1)[1].split("Почему:", 1)[0]:
            return False, "no evidence bullets"
    elif not any(marker in clean for marker in ("**По цифрам:**", "**По наведению:**", "**Баланс рук:**", "По цифрам:", "Рядом")):
        if not re.search(r"\d", clean):
            return False, "no grounded facts"

    return True, "ok"



