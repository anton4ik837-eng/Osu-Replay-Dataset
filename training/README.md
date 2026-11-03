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

The event extractor now preserves the score header from each .osr file without exporting player-identifying fields: official accuracy and rank (when available), 300/100/50/Geki/Katu/miss counts, total score, max combo, full-combo flag, pass state, and mods.

Run the lightweight evaluator:

    python training/evaluate_replay.py --event-file processed/events/std_000001.json

It reports the recorded score outcome plus descriptive key-press timing statistics. These are facts about that play, not a model-generated estimate of the player's general skill. Aim error and hit offsets still require the exact matching beatmap.

## Experimental neural encoder

- models/replay-encoder.json: self-supervised neural sequence encoder.
- models/replay-reference-index.json: normalized embeddings and observable replay statistics.
- training/analyze_replay.py: builds the index or compares a new parsed replay with nearest same-mode neighbours.

Build the index:

    python training/analyze_replay.py --build-index

Analyse an extracted replay event file:

    python training/analyze_replay.py --event-file processed/events/std_000001.json

Similarity is behavioural resemblance, not a skill score or proof that one player is better. The current encoder is not a skill scorer. Standard aim quality, hit timing, reading, streams and bursts still require verified beatmap matching and reviewed labels.

## Beatmap-aware diagnostic model (first supervised objective model)

The workflow now builds 8-second replay segments from exact-checksum beatmap joins and object-to-input matches, then trains a multi-output neural regressor. Inputs combine replay-frame behaviour with map context (density, rhythm spacing, jump distance, CS/OD/AR, sliders/holds and mode). Targets are measured outcomes: median absolute hit offset, offset spread/bias, miss rate, early-hit ratio, Standard cursor error relative to hit-circle radius, and Mania hold-release error. It also labels stream and burst timing separately: simultaneous Mania chords count as one onset; runs of 4+ distinct onsets with gaps no greater than 250 ms are streams, and runs of 2–3 onsets are bursts. Stream/burst heads are trained only with at least 40 train, 10 validation and 20 held-out test segment labels, so sparse pattern data cannot qualify a new head.

Run locally:

    python training/train_diagnostic_model.py --data-root . --output models/replay-diagnostic-model.json --segments-output processed/diagnostic_segments.jsonl --epochs 600

Use `--patience 0` to disable early stopping; the trainer then applies cosine learning-rate decay over the full epoch budget so long runs do not keep the initial step size throughout. The supervised objective uses equal-weight per-target masked MSE: each target is averaged over its own labelled segments before target losses are combined, so common labels cannot drown out sparse eligible stream, burst or hold targets. The selected checkpoint is still required to improve validation loss; a rejected run does not replace the previous best weights.

The trainer splits by player pseudonym when `REPLAY_PLAYER_SALT` has populated `player_group`. With at least three complete player groups, it keeps players disjoint across train/validation/test even for small cohorts; with 3–5 players, validation/test confidence is limited because each may contain only one independent player. If player identity is missing for any group, it falls back to replay-disjoint splits and marks `player_disjoint=false`. It evaluates every target against a train-median baseline on held-out replays and exposes only target heads that beat that baseline. Failed heads remain in the evaluation report but are excluded from inference; training stops if no head beats the baseline.

Run inference on a new replay after its exact map join and object matching:

    python training/train_diagnostic_model.py --model models/replay-diagnostic-model.json --predict-event-file processed/events/std_000001.json --predict-matched-file processed/matched/std_000001.json --predict-beatmap-file processed/beatmaps/<beatmap-md5>.json

The report returns per-segment model estimates, measured replay evidence, evidence-based strengths/weaknesses, and short recommendations. Stream and burst timing evidence is reported separately when the segment contains enough matching patterns. Strength/weakness labels are limited to the tested segment and use explicit thresholds; they are not permanent player ratings. Replace the sample replay paths with the new replay's matching files.

This is the first learned diagnostic layer, not a calibrated overall-skill score and not an expert coach. The measured segment outcomes are objective training targets; recommendations must still cite the replay evidence and distinguish measured values from model estimates. Human-reviewed skill ratings remain a separate future training task.

## Curated coaching knowledge base

`training/coach_knowledge.json` contains a source-linked diagnostic reference for timing, rhythm stability, aim, reading, streams and bursts. It defines the evidence required before making each claim, common diagnostic patterns, and conclusions the coach must avoid. It is **not** a set of labelled player examples and does not train the neural model by itself. The current replay coach remains conservative until matching beatmap objects, cursor data and hit offsets are available.

## Evidence-based replay coach (experimental)

Run a replay report:

    python training/coach_replay.py --event-file processed/events/std_000001.json

Optionally save the JSON report:

    python training/coach_replay.py --event-file processed/events/std_000001.json --output reports/std_000001.json

The coach summarizes the recorded score, press-onset intervals, their variability, long gaps, and changes between 8-second sections. It separates observed strengths from weaker areas and attaches measurements. Chords count as one onset. Recommendations are conservative and request beatmap review when a cause cannot be identified from the replay alone.

This is a rules-based, evidence-backed coach, not the supervised neural skill model. It does not measure aim accuracy, true hit offsets, reading difficulty, or stream/burst skill without a verified beatmap join. It does not use rank or accuracy alone as a diagnosis. Section comparisons are within this replay, not calibrated against all players.

## Coach-video supervised model (new, experimental)

Coach videos can now supply supervised examples **when the coach discusses a specific replay and a specific time range**. The video itself stays outside GitHub: add short, reviewed paraphrases with video timestamps to `labels/coach_video_segments.jsonl`. The schema and example are in `labels/COACH_VIDEO_SCHEMA.md`.

Train up to 500 epochs:

    python training/coach_video_model.py --data-root . --epochs 500

Predict a labelled skill in a replay segment:

    python training/coach_video_model.py --data-root . --predict-event-file processed/events/std_000089.json --skill stream_stability --start-ms 42000 --end-ms 51000

The model learns a binary good/weak segment classifier from numeric replay-window features plus the skill category. It exports only when held-out test accuracy beats the majority baseline. Player-disjoint splitting requires the `REPLAY_PLAYER_SALT` Actions secret; without it, the artifact explicitly records that split independence is not guaranteed.

Generic tutorial videos that do not analyse a replay in this dataset are useful as human reference material, but they cannot label a particular replay segment. Use only videos you own or whose creators explicitly permit model-training use. Store short paraphrases, not full transcripts or copied video excerpts. Raw video/audio files must not be committed to this repository.

## Exact replay-to-beatmap join

The dataset now follows the same strict matching rule as Replay Lab: read the beatmap MD5 from the .osr header, inspect the .osu files in the matching .osz, and accept only the raw .osu whose MD5 exactly matches. The workflow reuses Replay Lab's existing `/api/me/beatmapset-by-checksum` Worker endpoint (and can use osu! OAuth client-credentials directly as a fallback), downloads the archive temporarily, and writes parsed numeric beatmap data to `processed/beatmaps/<md5>.json`. It does not commit the original .osu, .osz, or audio.

You can also place locally obtained `.osu` or `.osz` files in `beatmaps/source/`; the joiner checks these first and works without API credentials for exact local matches:

    python tools/join_replay_beatmaps.py --data-root . --map-dir beatmaps/source

The join is deliberately checksum-exact. A different difficulty, even from the same set, is not silently substituted. After joining, `tools/analyze_replay_map_matches.py` matches Standard objects to key-press events using the same one-to-one time-and-cursor candidate strategy as Replay Lab, including the ±150 ms search window and CS-derived cursor tolerance. It emits per-object hit offsets, aim error and misses. Mania uses lane/time matching and separately checks hold releases. Mania replays whose checksum points to a Standard map are left unmatched until the app's Standard-to-Mania converter can be ported and parity-tested.

## Official beatmap checksum lookup

The replay parser extracts a beatmap MD5 for each replay. To resolve these hashes to official beatmap metadata, register an osu! OAuth application using the official [osu! API v2 documentation](https://osu.ppy.sh/docs/), then add repository Actions secrets named `OSU_CLIENT_ID` and `OSU_CLIENT_SECRET`. Never commit or paste the secret values into source files or chat.

The workflow automatically runs `tools/lookup_beatmaps.py` when both secrets are available and stores the results in `metadata/beatmap_lookup.json`. This resolves IDs and metadata; exact object-level analysis still needs the matching original .osu file.
