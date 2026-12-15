# training/v2

Каркас Coach Model v2 (Evidence / V0 / B1 / B0) для `osu!standard` и `osu!mania`.

## Файлы

- `evidence_schema.json` — полиморфный JSON Schema evidence (standard/mania).
- `evidence_types.py` — типы, нормализация и валидация evidence.
- `heuristic_tagger.py` — V0 теггер инцидентов (standard/mania).
- `drill_registry.json` — фиксированный реестр упражнений `D-STD-*` / `D-MN-*`.
- `build_evidence.py` — сборка evidence из score/replay stats/инцидентов.
- `b0_fallback.py` — детерминированный zero-LLM fallback (тот же контракт ответа).
- `coach_v2_prompt.md` — строгий промпт для B1/teacher (только evidence).
- `contract_validator.py` — валидатор ответа (секции, drill ID, режимные запреты, grounded numbers).
- `filter_distillation.py` — фильтр teacher-датасета в чистый SFT JSONL + лог брака.
- `train_sft.py` — SFT/QLoRA обучение собственной B1-micro модели и экспорт в GGUF.
- `coach_engine.py` — каскад `Local GGUF -> HTTP B1 (опц.) -> validator -> B0`.

## Контракт ответа

```text
Вердикт: ...
Доказательства:
- ...
Почему: ...
Упражнение: <ID> — ...
Уверенность: Высокая|Средняя|Низкая|Недостаточно данных
```

## Zero-Lag Gaming (B1-micro)

Профиль собственной модели зафиксирован в `models/v2/model-spec.json`:

- base: `Qwen/Qwen2.5-0.5B-Instruct` (fallback: `SmolLM2-360M-Instruct`)
- артефакт: `models/v2/coach-v2-0.5b-q4.gguf` (`Q4_K_M`)
- инференс: только CPU (`n_gpu_layers=0`), 2 потока (`n_threads=2`)
- приоритет процесса (Windows): `BELOW_NORMAL_PRIORITY_CLASS` для `llama-cli` subprocess
- лимиты: `max_context_tokens=2048`, `max_output_tokens=448`, цель по RAM ~450 MB

Почему это не мешает osu!: GPU полностью остаётся игре; CPU ограничен 2 потоками и фоновым приоритетом, поэтому аудио/ввод/рендер osu! не конкурируют с моделью за те же ресурсы. При отсутствии GGUF или ошибке валидации движок мгновенно отдаёт B0.

## Цикл жизни модели

`Реплеи -> evidence -> синтез teacher -> filter_distillation.py -> train_sft.py -> merge/export GGUF -> coach_engine.py (2 CPU threads, below_normal)`

## Быстрая проверка

```powershell
E:\Python312\python.exe -m py_compile training/v2/evidence_types.py training/v2/heuristic_tagger.py training/v2/build_evidence.py training/v2/b0_fallback.py training/v2/contract_validator.py training/v2/filter_distillation.py training/v2/coach_engine.py training/v2/train_sft.py
```

Smoke (без GGUF): `coach_engine.analyze(...)` должен вернуть валидный B0 fallback.
