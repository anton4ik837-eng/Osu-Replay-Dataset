# Coach Model v2

Цель: собственный лёгкий коуч для `osu!standard` и `osu!mania`, который рассуждает по фактам (`coach_evidence.json`), не галлюцинирует и не мешает игре. Тяжёлые внешние модели не используются в рантайме.

## Zero-Lag Gaming

B1 — собственная микро-модель, а не тяжёлый общий LLM.

- База: `Qwen/Qwen2.5-0.5B-Instruct` (fallback: `HuggingFaceTB/SmolLM2-360M-Instruct`).
- Артефакт: `models/v2/coach-v2-0.5b-q4.gguf` (`Q4_K_M`).
- Runtime: CPU only (`n_gpu_layers=0`), `n_threads=2`, `max_context_tokens=2048`, `max_output_tokens=768`, цель по RAM ~450 MB.
- Windows: локальный `llama-cli` subprocess запускается с `BELOW_NORMAL_PRIORITY_CLASS` (0x00004000).

Почему это безопасно для osu!:
- GPU на 100% остаётся рендеру игры (инференс не трогает видеокарту).
- Только 2 CPU-потока и фоновый приоритет — меньше конкуренции с аудио/вводом/игровыми потоками.
- Малый контекст/ответ и Q4 GGUF дают короткий локальный инференс без тяжёлого сервиса.

## Архитектура

1. **Evidence layer** (`build_evidence.py`, `evidence_types.py`, `evidence_schema.json`) — нормализованный evidence из score/replay stats/инцидентов.
   - `standard`: `aim` object, `mania = null`.
   - `mania`: `mania` object, `aim = null`.
2. **Vision/V0** (`heuristic_tagger.py`) — дешёвый rule-based теггер инцидентов.
   - standard: `underaim`, `overaim`, `reading_panic`, `finger_lock`, `stamina_drain`
   - mania: `jack_lock`, `ln_early_release`, `ln_miss_tail`, `hand_desync`, `outer_finger_weakness`
3. **Brain** (`coach_engine.py`) — каскад `Local GGUF B1 -> HTTP B1 (опц.) -> contract_validator -> B0`.
   - **B1-micro**: собственная локальная GGUF-модель, отвечает только по evidence.
   - **B0** (`b0_fallback.py`): zero-LLM детерминированный fallback с тем же контрактом.
4. **Delivery** — Discord `/coach`, local coach server / local lab API.

## Контракт evidence

`training/v2/evidence_schema.json` — источник истины. Верхний уровень: `schema, meta, summary, tapping, aim, mania, critical_incidents`. `critical_incidents` <= 5. Отсутствующие поля = `null`.

## Drill Registry

`training/v2/drill_registry.json` — фиксированные ID, модель может рекомендовать только их.

- standard: `D-STD-AIM-01`, `D-STD-AIM-02`, `D-STD-TAP-01`, `D-STD-READ-01`, `D-STD-RHY-01`
- mania: `D-MN-JACK-01`, `D-MN-LN-01`, `D-MN-IND-01`, `D-MN-ACC-01`

## Контракт ответа

```text
Вердикт: ...
Доказательства:
- ...
Почему: ...
Упражнение: <ID> — ...
Уверенность: Высокая|Средняя|Низкая|Недостаточно данных
```

## Анти-галлюцинации

- Только факты из evidence; числа в ответе должны быть из evidence/реестра drill.
- Не придумывать метрики/события/карты/моды.
- Drill ID только из реестра и только для текущего playmode.
- Mode-specific термины:
  - mania: запрещены `aim/cursor/mouse/tablet/sens/overshoot/underaim`.
  - standard: запрещены mania-термины (`column/ln/long note/jack/hand desync/release`) как диагностика.
- При нехватке данных — явная низкая уверенность/«Недостаточно данных».

## Валидация и distillation

- `contract_validator.py` — `validate_coach_response(response_text, evidence, drill_registry) -> (bool, str)`.
- `filter_distillation.py` — фильтрует `raw_teacher_responses.jsonl` в `train_clean.jsonl`, пишет лог брака.

## Обучение собственной B1-micro

`training/v2/train_sft.py`:
- вход: `training/v2/train_clean.jsonl`
- база: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA/QLoRA: `r=16`, `lora_alpha=32`, `dropout=0.05`, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- `max_seq_length=768`, `batch_size=4`, `gradient_accumulation_steps=4`
- рекомендованные параметры: epochs=4, lr=1e-4 (batch=4, grad_accum=4);один epoch и lr 2e-4 недообучают контракт
- обучение оффлайн (цель по VRAM < 3.5 GB)
- после обучения: merge LoRA -> конвертация в GGUF -> квантование `Q4_K_M` -> `models/v2/coach-v2-0.5b-q4.gguf`

## Цикл жизни

`Реплеи -> evidence -> синтез teacher -> filter_distillation.py -> train_sft.py -> merge/export GGUF -> coach_engine.py (2 CPU threads, below_normal)`

## Runtime

`coach_engine.analyze(evidence, question=..., engine_mode="auto")`:
- ищет локальный GGUF (`COACH_V2_GGUF_PATH` или `models/v2/coach-v2-0.5b-q4.gguf`);
- если GGUF нет, но есть `COACH_V2_B1_URL`, пробует HTTP B1;
- любой невалидный/ошибочный/таймаутный B1 результат отклоняется валидатором и заменяется B0.

Результат: `engine`, `ok`, `text`, `validation`, `attempts`.

## 9. Несколько реплеев за запрос и накопление ответов игроков

- Worker /coach отбирает до 3 реплеев (основной + наиболее релевантные под вопрос), параллельно загружает .osr и текст карты и отправляет массив 
eplays в локальный API; поле 
eplay сохраняется для обратной совместимости.
- local_coach_server.py извлекает признаки из каждого реплея, а 	raining/v2/aggregate_evidence.py объединяет их: усредняет тайминг/aim/mania-метрики и плотность, суммирует judgement-счётчики, собирает до 5 самых заметных инцидентов и записывает meta.replay_count и meta.maps.
- 	raining/v2/human_answer.py учитывает число реплеев в заголовке ответа; контракт и валидатор остаются теми же, все числа по-прежнему берутся только из evidence.
- 	raining/v2/live_learning.py сохраняет провалидированные ответы игроков в 	raining/v2/live_coach_log.jsonl (формат evidence / question / 	eacher_response, совместимый с 	rain_sft.py), дедуплицирует их и умеет экспортировать офлайн-SFT-выборку через --build-sft. Веса модели в рантайме не обновляются: обучение выполняется отдельным запуском в Colab, а в Discord отображается честный счётчик накопленных примеров и число разобранных реплеев.
