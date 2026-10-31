# Feature schema v1

Each processed replay is stored as processed/features/<replay_id>.json:

```json
{
  "schema_version": 1,
  "replay_id": "std_000001",
  "mode": "standard",
  "parser_version": "0.1.0",
  "features": {
    "object_count": 0,
    "matched_count": 0,
    "miss_count": 0,
    "median_abs_offset_ms": null,
    "mean_offset_ms": null,
    "offset_stddev_ms": null,
    "early_ratio": null,
    "late_ratio": null,
    "dense_pair_count": 0,
    "dense_jitter_ms": null,
    "unmatched_press_ratio": null,
    "hold_count": 0,
    "release_miss_ratio": null,
    "stream_count": 0,
    "stream_note_count": 0,
    "stream_offset_stddev_ms": null,
    "burst_count": 0,
    "burst_offset_stddev_ms": null,
    "mean_aim_error_px": null,
    "p95_aim_error_px": null,
    "high_density_hit_rate": null,
    "low_density_hit_rate": null,
    "approach_rate": null,
    "overall_difficulty": null,
    "circle_size": null,
    "bpm_estimate": null
  }
}
```

Rules:
- All feature values must be finite numbers or null. Unknown is null, never zero.
- Counts and ratios must be computed from the parsed replay/map, not guessed from score alone.
- Timing features use matched object-to-press offsets in milliseconds.
- Current Replay Lab export uses adjacent-hit gaps of 0–125 ms for dense-pair jitter and 75–250 ms to group temporal runs; runs of 4+ matched notes are tagged as stream-like and 2–3 as burst-like. These are temporal proxies, not definitive pattern classification; parser changes must version and document them.
- Aim error requires matching replay cursor positions to map object coordinates. If that information is unavailable, use null.
- Density-conditioned hit rates require the beatmap. Do not claim to measure reading skill from timing alone.
- Difficulty fields come from the matching beatmap. If the beatmap cannot be verified, use null.
- Keep nickname, user ID, profile URL, IP, exact play timestamp, and other personal identifiers out of feature files.
- A parser change that alters feature meaning must increment parser_version and be documented.

The trainer uses the union of numeric feature keys found in the dataset. Missing values are imputed from training-split medians only; validation/test data never influences normalisation.
