# Feature schema v1

Пример JSON для одного replay ID:

```json
{
  "schema_version": 1,
  "replay_id": "std_000001",
  "mode": "standard",
  "parser_version": "0.1.0",
  "features": {
    "object_count": 0,
    "hit_count": 0,
    "miss_count": 0,
    "median_offset_ms": null,
    "offset_stddev_ms": null,
    "early_ratio": null,
    "late_ratio": null,
    "unstable_section_count": 0,
    "bpm_estimate": null
  }
}
```

Не записывай nickname, user ID, профиль, IP или точное время игры. Неизвестное значение — null, а не 0. Все поля должны быть воспроизводимы из доступных данных.
