# Labels

One JSON file per replay ID with schema_version, replay_id, targets, confidence, and evidence. Each target is 1–5 or null: timing_level, rhythm_stability, aim_control, reading_consistency, stream_stability, burst_control.

Use the [annotation rubric](RUBRIC.md) for consistent scoring. Do not infer a skill from a replay that does not test it. Use null rather than guessing. Keep evidence short and tied to observable replay data.

Example:
{
  "schema_version": 1,
  "replay_id": "std_000001",
  "targets": {
    "timing_level": 4,
    "rhythm_stability": 3,
    "aim_control": null,
    "reading_consistency": null,
    "stream_stability": 4,
    "burst_control": 3
  },
  "confidence": "medium",
  "evidence": "Judgement based on timing offsets and dense-note sections."
}
