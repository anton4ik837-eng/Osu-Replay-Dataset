# Replay Lab annotation rubric v1

Use this rubric to assign one replay-level label per target. Scores are ordinal: 1 = weak in the tested context, 5 = consistently strong in the tested context. Do not rate overall player skill from one score, pp value, star rating, or completion alone.

## General rules

- Judge only what the replay and matching beatmap actually test.
- Use null when the replay does not contain enough evidence for a target.
- Use confidence `high` only when the target is clearly tested across several sections; `medium` for usable but limited evidence; `low` for a small or ambiguous sample.
- Keep a short evidence note tied to observable sections or metrics.
- Labels describe performance on this replay, not a permanent player ability.

## Score anchors

| Score | Meaning |
|---|---|
| 1 | Frequent, substantial instability; the skill is not reliably demonstrated |
| 2 | Clear recurring weaknesses; successful sections are inconsistent |
| 3 | Mixed performance; functional in parts, with noticeable weaknesses |
| 4 | Mostly consistent; weaknesses are limited or localised |
| 5 | Consistently strong across the tested sections, including the harder parts |

## Target-specific evidence

- `timing_level`: offset magnitude and distribution, early/late bias, and whether timing remains controlled through the map. Do not use accuracy alone.
- `rhythm_stability`: consistency of inter-hit timing and offset variation across different sections and rhythms. Do not confuse a stable offset bias with unstable rhythm.
- `aim_control` (Standard): cursor-to-object error, misses and corrections across varied jump distances/angles. Requires a verified matching beatmap; otherwise null.
- `reading_consistency`: performance across changes in density, spacing, rhythm, and visual complexity. Requires a verified beatmap and sufficiently varied patterns; timing-only evidence is insufficient.
- `stream_stability`: evenness and control across sustained stream sections, including later sections. A few short bursts are not enough; otherwise null.
- `burst_control`: evenness and control in short bursts, including transitions into and out of them. Do not infer it from long streams alone.

## Mode restrictions

- Mania replays must not receive Standard aim-control labels.
- Standard aim-control labels require map-coordinate evidence.
- Reading labels require map context in either mode.
- Stream/burst labels require those patterns to be present in the beatmap and replay.
- A target not exercised by the map must be null, not 1.

## Evidence note example

`stream_stability=4: long stream sections remain even; small offset spread increase near the final section.`
