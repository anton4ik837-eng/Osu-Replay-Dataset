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

## Current status

There are raw replays but no extracted feature JSON, reviewed labels, or populated splits yet. A real training run is therefore correctly blocked until the parser and annotation stages are ready.
