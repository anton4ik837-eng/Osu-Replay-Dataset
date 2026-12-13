# Replay Collector (v2-ready)

Сборщик берёт реплеи только у пользователей с явным согласием Osu Daily Tracker.
Источник согласия: локальный `metadata/consented_players.local.json` или защищённый серверный реестр
`/api/internal/replay-consents` (Bearer `REPLAY_CONSENT_TOKEN`).

## Что делает коллектор

1. Discovery через osu! API v2 (`/users/{id}/scores/{best|recent}`), только разрешённые режимы.
2. Quality Gate до скачивания:
   - отбрасывает RX/AP/AT/CN;
   - отбрасывает accuracy < `--min-acc` (по умолчанию 75.0);
   - отбрасывает идеальные SS (0 miss и 0x100/50), если не указан `--allow-perfect`;
   - отбрасывает короткие/инста-раны (hit_length < 30s или combo < 50).
3. Скачивает `.osr`, проверяет mode byte и sha256, дедуп по score_id и содержимому.
4. Сохраняет реплей с шардингом:
   `replays/{mode}/{sha256[:2]}/{mode}_{sha256}.osr`
5. Опционально строит v2 evidence (`--extract-evidence`):
   - берёт `.osu` через `tools/beatmap_provider.py` (кэш `cache/beatmaps/{beatmap_id}.osu`);
   - генерирует `dataset/evidence/{mode}/{sha256[:2]}/{sha256}.json.gz`.
6. Регистрирует файл в consent-сервисе (`/api/internal/replay-files`) и пишет manifest/state.

## Файлы состояния

- `metadata/replay_collector_state.json` — seen score IDs, sha256, unavailable_until.
- `metadata/replay_download_queue.json` — очередь кандидатов (долговечная).
- `metadata/replay_score_blacklist.json` — score IDs, которые больше не качаем.
- `metadata/consented_players.local.json` — локальный consent (не коммитить).

## Команды

```bash
# Dry-run (без скачивания), проверить Quality Gate
python tools/replay_collector.py --consent-file metadata/consented_players.local.json --limit 30 --dry-run

# Боевой сбор
python tools/replay_collector.py \
  --consent-url https://osu-daily-tracker-oauth.anton4ik837.workers.dev/api/internal/replay-consents \
  --consent-token "$REPLAY_CONSENT_TOKEN" \
  --download --target-new 30 --limit 30 --delay 8 --skip-git-push

# Сбор + авто-evidence для v2
python tools/replay_collector.py --consent-file metadata/consented_players.local.json \
  --download --target-new 30 --extract-evidence --skip-git-push

# Полная очистка по отозванному согласию
python tools/replay_collector.py --consent-file metadata/consented_players.local.json --purge-revoked
```

## Защита Git от раздувания

- `.osu` карты кэшируются локально в `cache/` (в `.gitignore`).
- `dataset/evidence/` генерируется локально (в `.gitignore`).
- В git идут только разрешённые `.osr` и метаданные состояния/манифеста.

## Отзыв согласия

`--purge-revoked` удаляет `.osr` и `.json.gz` evidence отозванных пользователей,
чистит manifest и state, печатает количество файлов и освобождённые байты.
