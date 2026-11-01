# Replay player grouping

`REPLAY_PLAYER_SALT` is read only while extracting replay events. If the Actions secret is added after an extraction run, retrying only the training job cannot populate existing event files.

Run the full `Replay model training checks` workflow so `extract-replay-events` regenerates `processed/events/*.json` with HMAC-SHA256 `player_group` values before player-disjoint validation and training.

The salt must remain private and stable. Never commit it or include it in logs. Changing it creates a new pseudonym namespace and requires regenerating all event files.
