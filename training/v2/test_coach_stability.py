"""Regression test: 8/8 answers must come from the 1.5B model itself, not B0 fallback."""
from __future__ import annotations

import gzip
import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

from coach_engine import analyze  # noqa: E402
from eval_coach_model import QUESTIONS  # noqa: E402

GGUF = ROOT / "models/v2/coach-v2-1p5b-morning-q4.gguf"
MENTION = re.compile(r"@\d|<@|@everyone|@here")


def _cases() -> list[tuple[dict, str, str]]:
    files = sorted((ROOT / "dataset/evidence").rglob("*.json.gz"))
    std = [p for p in files if "std_" in p.name.lower()][:4]
    mn = [p for p in files if "mania_" in p.name.lower()][:4]
    out = []
    for i, p in enumerate(std + mn):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            ev = json.load(fh)
        mode = (ev.get("meta") or {}).get("playmode") or "standard"
        qs = QUESTIONS.get(mode, QUESTIONS["standard"])
        out.append((ev, qs[i % len(qs)], p.name))
    return out


class StabilityTest(unittest.TestCase):
    def test_8_of_8_from_b1_model(self) -> None:
        self.assertTrue(GGUF.is_file(), f"prod GGUF missing: {GGUF}")
        b1 = 0
        for ev, question, name in _cases():
            res = analyze(ev, question=question, engine_mode="auto", gguf_path=str(GGUF))
            text = res.get("text") or ""
            self.assertTrue(res.get("ok"), f"{name}: invalid answer ({res.get('validation')})")
            self.assertFalse(MENTION.search(text), f"{name}: mention leak")
            self.assertRegex(text, r"\*\*Что делать:\*\*", f"{name}: missing action plan")
            if res.get("engine") in {"b1", "b1_local_gguf", "b1_http"}:
                b1 += 1
        self.assertEqual(b1, 8, f"expected 8/8 model-written answers, got {b1}/8")


if __name__ == "__main__":
    unittest.main()
