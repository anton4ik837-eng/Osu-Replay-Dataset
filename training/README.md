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

## Experimental model available

The repository now builds a usable unsupervised replay-behaviour prototype from parsed event sequences:

- `models/replay-encoder.json`: neural sequence encoder trained without skill labels.
- `models/replay-reference-index.json`: normalized embeddings and observable replay statistics for reference replays.
- `training/analyze_replay.py`: builds the index or compares a new parsed replay with its nearest same-mode neighbours.

Build the index:

    python training/analyze_replay.py --build-index

Analyse an extracted replay event file:

    python training/analyze_replay.py --event-file processed/events/std_000001.json

The output includes measurable frame/cursor/button statistics and nearest-neighbour similarity. Similarity is not a skill score, rank, accuracy estimate, or proof that one player is better. Standard aim quality, hit timing, reading, streams and bursts still require verified beatmap matching and reviewed labels.

## Supervised skill scorer status

The six-target supervised MLP remains blocked until feature extraction, human-reviewed labels, and player-disjoint train/validation/test splits exist. Do not treat the experimental behaviour encoder as a calibrated skill model.
