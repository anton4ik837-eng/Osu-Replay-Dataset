# Coach-video supervision

The model learns from **reviewed observations linked to an exact replay segment**.
It does not treat an MP4 as a magic source of skill labels, and it does not upload
video/audio to this repository.

## What to prepare from a coach video

For each useful point in a video, create one JSON object in
`labels/coach_video_segments.jsonl`:

```json
{
  "schema_version": 1,
  "replay_id": "std_000089",
  "start_ms": 42000,
  "end_ms": 51000,
  "skill": "stream_stability",
  "quality": "weak",
  "coach_note": "The stream becomes uneven in the final part of this section.",
  "recommendation": "Review the last stream phrase and compare the spacing of each press.",
  "source": {
    "video_id": "coach-video-001",
    "timestamp_seconds": 318.5,
    "usage_permission": true
  }
}
```

- `replay_id` must point to an event file in `processed/events/`.
- `start_ms` and `end_ms` are replay/map time in milliseconds, not the video's
  timestamp. Use the video timestamp in `source.timestamp_seconds`.
- `skill` is one of the six supported coaching areas.
- `quality` is `good` or `weak`, based on the coach's assessment of that exact
  segment. Do not infer it from rank or accuracy alone.
- `coach_note` and `recommendation` are short paraphrases, not copied
  transcripts. Keep each under 500 characters.
- `usage_permission` must be true. Use only your own videos or material whose
  creator has explicitly allowed this training use. A publicly viewable video is
  not automatically licensed for model training.

A general tutorial that does not analyse a replay in this dataset can still be
used as a human reference, but it cannot be turned into a replay-specific
good/weak training label. Do not force a tutorial timestamp onto an unrelated
replay.

## Train

After adding enough reviewed examples:

```bash
python training/coach_video_model.py --data-root . --epochs 500
```

The trainer derives numeric features from the annotated replay time window,
combines them with a skill indicator, and trains a small MLP to classify the
segment as good or weak. It uses train/validation/test groups and exports a
model only if test accuracy beats the majority-class baseline.

The split uses `player_group` when the `REPLAY_PLAYER_SALT` Actions secret is
configured. Otherwise it falls back to replay IDs and records
`player_disjoint: false`; that result is not a player-independent evaluation.

## Predict

```bash
python training/coach_video_model.py --data-root . \
  --predict-event-file processed/events/std_000089.json \
  --start-ms 42000 --end-ms 51000

# Optional: limit output to one skill
python training/coach_video_model.py --data-root . \
  --predict-event-file processed/events/std_000089.json \
  --skill stream_stability --start-ms 42000 --end-ms 51000
```

Without --skill, prediction checks all six skills and separates likely strengths
from weak areas. For a weak area, it retrieves a short recommendation from the
nearest permissioned weak training example of the same skill.

The model is an experimental estimate, not a replacement for checking the
actual replay. Add examples from multiple coaches and players, and review
false positives/negatives before relying on recommendations.
