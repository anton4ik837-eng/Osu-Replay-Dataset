# Replay player grouping

Player IDs are optional for model training.

When a replay event contains a valid `player_group` HMAC pseudonym, diagnostic training groups all replays from that player into one split. This prevents known players from appearing in both training and evaluation data.

When `player_group` is absent, the trainer falls back to the replay ID. Training still runs when the dataset has enough usable matched segments and replay groups; the exported model and checkpoint explicitly report `player_disjoint: false`. This is replay-disjoint evaluation, not player-disjoint evaluation. If only some events have player pseudonyms, known players are kept together and unknown events are isolated by replay ID; the overall result is marked non-player-disjoint.

`REPLAY_PLAYER_SALT` is read during event extraction. It must remain private and stable. Never commit it or include it in logs. Changing it creates a new pseudonym namespace and requires regenerating event files.

For new collector downloads, the preferred path is to derive a pseudonym from the consenting account's osu! user ID before the raw replay loses its account context, then attach only that pseudonym to the replay's metadata. Never store or commit the raw user ID in the dataset.
