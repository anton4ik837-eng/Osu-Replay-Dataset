# Replay model training

Replay Lab 2.2.0 Beta can export numeric feature JSON from a fully analysed replay. This trainer never learns directly from raw .osr files; only exported, versioned features are accepted.

## Data

- processed/features/<replay_id>.json: schema_version=1, replay_id, mode (standard/mania), parser_version, features (finite numeric values or null).
- labels/<replay_id>.json: schema_version=1, replay_id, targets, confidence (low/medium/high), evidence.
- splits/train.txt, validation.txt, test.txt: anonymous replay IDs, one per line.

Targets are 1–5 or null: timing_level, rhythm_stability, aim_control, reading_consistency, stream_stability, burst_control.

## Split policy

Split by player, never by individual replay. Keep player-to-split mapping locally; do not commit usernames, osu! IDs, or player hashes. Every replay from one player must stay in one split.

## Train

    python -m pip install -r training/requirements.txt
    python training/train_model.py --data-root . --output models/replay-model.json

Defaults require at least 20 labelled training examples and 5 validation and test examples per target. The MLP is numeric features + mode indicator -> 16 tanh units -> six sigmoid outputs. Normalisation is fitted on train only; validation controls early stopping; test MAE is compared with a train-median baseline.

Do not call the model trained until independent test metrics beat the baseline. Synthetic data is not training data.

## Replay result evaluator

The event extractor now preserves the score header from each `.osr` file without exporting player-identifying fields:

- official accuracy and rank (when available);
- 300/100/50/Geki/Katu/miss counts;
- total score, max combo, full-combo flag, pass state, and mods;
- ruleset-aware accuracy fallback when the parser does not provide accuracy.

Run the lightweight evaluator (Python standard library only):

    python training/evaluate_replay.py --event-file processed/events/std_000001.json

It reports the recorded score outcome plus descriptive key-press timing statistics. These are facts about that play, not a model-generated estimate of the player's general skill. Aim error and hit offsets still require the exact matching beatmap.

## Experimental model available

The repository now builds a usable unsupervised replay-behaviour prototype from parsed event sequences:

- `models/replay-encoder.json`: neural sequence encoder trained without skill labels.
- `models/replay-reference-index.json`: normalized embeddings and observable replay statistics for reference replays.
- `training/analyze_replay.py`: builds the index or compares a new parsed replay with its nearest same-mode neighbours.

Build the index:

    python training/analyze_replay.py --build-index

Analyse an extracted replay event file:

    python training/analyze_replay.py --event-file processed/events/std_000001.json

The output includes the recorded score result, measurable frame/cursor/button statistics, and nearest-neighbour similarity. Similarity is behavioural resemblance, not a skill score or proof that one player is better. For a compact score-result report, use `training/evaluate_replay.py`. Standard aim quality, hit timing, reading, streams and bursts still require verified beatmap matching and reviewed labels.

## Supervised skill scorer status

The six-target supervised MLP remains blocked until feature extraction, human-reviewed labels, and player-disjoint train/validation/test splits exist. The current evaluator can report what happened in a play, but it does not yet rate a player's general aim, reading, timing, stream, or burst skill.

## Evidence-based replay coach (experimental)

Run a replay report:

    python training/coach_replay.py --event-file processed/events/std_000001.json

Optionally save the JSON report:

    python training/coach_replay.py --event-file processed/events/std_000001.json --output reports/std_000001.json

The coach summarizes the recorded score, press-onset intervals, their variability, long gaps, and changes between 8-second sections. It separates observed strengths from weaker areas and attaches the measurements used for each conclusion. Chords count as one onset. Recommendations are deliberately conservative and ask for beatmap review when a cause cannot be identified from the replay alone.

This is a rules-based, evidence-backed coach, not the supervised neural skill model. It does not claim to measure aim accuracy, true hit offsets, reading difficulty, or stream/burst skill without a verified beatmap join. It does not use rank or accuracy alone as a diagnosis. The report's section comparisons are within this replay, not calibrated comparisons against all players.

The coach reports variation in observed key-press intervals, not true timing error: intervals also change with map rhythm and object density. Its section comparison is relative to the same replay. Beatmap identifiers and MD5 hashes are preserved in the neural index to support a later verified `.osu` join.

## Official beatmap checksum lookup

The replay parser extracts a beatmap MD5 for each replay. To resolve these hashes to official beatmap metadata, register an osu! OAuth application using the official [osu! API v2 documentation](https://osu.ppy.sh/docs/), then add repository Actions secrets named `OSU_CLIENT_ID` and `OSU_CLIENT_SECRET`. Never commit or paste the secret values into source files or chat.

The workflow automatically runs `tools/lookup_beatmaps.py` when both secrets are available and stores the results in `metadata/beatmap_lookup.json`. The script uses the official `GET /api/v2/beatmaps/lookup?checksum=...` endpoint. This resolves IDs and metadata; exact object-level analysis still needs the matching original `.osu` file.
