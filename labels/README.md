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

## Observed score-outcome annotations

`outcomes/<replay_id>.json` now contains machine-extracted labels from the `.osr` score header for all 37 currently indexed replays (12 Standard, 25 Mania). These include accuracy, pass state, rank, max combo, misses, and judgement-count totals. They are objective outcomes of each recorded play, not human skill ratings.

Validation on the current index: all 37 records have an accuracy value; all judgement-count sums match `total_hits`; all 37 are failed plays with rank `F`. This dataset therefore currently contains no passed-play examples, which limits any model trained to predict pass outcomes.

The six coaching targets remain null until the matching beatmap and timing/object evidence are available. Do not copy outcome values into `timing_level`, `rhythm_stability`, `aim_control`, `reading_consistency`, `stream_stability`, or `burst_control`.
