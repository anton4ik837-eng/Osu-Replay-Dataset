# Coach-video annotation pipeline (schema v1)

This repository does not treat raw coach video or an automatic transcript as ground truth.
The pipeline is prepared for videos that the contributor has permission to process.

## Required stages

1. Store source URL, creator, title, publication date, licence/permission basis, and a local source checksum.
2. Extract audio and create a timestamped transcript. Preserve the original timecodes.
3. Split commentary into atomic observations. Each observation must refer to a replay/map time range when the coach identifies one.
4. Map observations to the skill taxonomy below. Keep coach wording separate from normalized labels.
5. Require human review before any observation becomes a supervised target.
6. Keep reviewed video annotations separate from labels inferred from score outcomes.
7. Split train/validation/test by player and, where possible, by coach/source video to prevent leakage.

## Annotation record

```json
{
  "schema_version": 1,
  "source_id": "coach_video_0001",
  "source": {
    "url": "https://example.invalid/video",
    "creator": null,
    "title": null,
    "permission": "pending",
    "content_sha256": null
  },
  "observations": [
    {
      "start_seconds": 0.0,
      "end_seconds": 0.0,
      "replay_id": null,
      "map_time_start_ms": null,
      "map_time_end_ms": null,
      "skill": "timing",
      "assessment": "weakness",
      "evidence_quote": null,
      "normalized_note": null,
      "recommendation": null,
      "rating_1_to_5": null,
      "confidence": "low",
      "review_status": "unreviewed",
      "reviewer": null
    }
  ]
}
```

## Skill taxonomy

`aim`, `timing`, `rhythm`, `streams`, `bursts`, `reading`,
`stamina`, `consistency`, `finger_control`, `snap_aim`.

Use `null` when a coach does not make a defensible assessment. Do not infer a
numeric skill rating from generic praise/criticism. A timestamped comment without
a matching replay segment is qualitative context, not a per-replay label.

## Copyright and quality safeguards

- Do not commit full video/audio or long copyrighted transcript excerpts.
- Store only short evidence excerpts when permission and applicable rules allow;
  prefer normalized paraphrases with source timestamps.
- Permission must be `granted` or a documented lawful basis before automated
  processing. `pending` and `denied` sources are excluded.
- Human review is mandatory for skill labels and recommendations.
- Record disagreements and retain source provenance.
- Never mix this annotation corpus with automatically inferred weak labels
  without an explicit source/confidence field.
