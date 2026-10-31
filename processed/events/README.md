# Extracted replay events

This folder is generated automatically from raw `.osr` files by
`tools/extract_replay_events.mjs` in GitHub Actions.

Each `<replay_id>.json` contains:
- anonymous replay ID and game mode;
- parser version;
- beatmap ID and MD5 for matching the correct beatmap;
- frame timestamps, intervals, cursor coordinates and button-state flags;
- an optional anonymous player grouping key.

Player names, osu! user IDs, score IDs, and replay MD5 values are never written
to these derived files. `player_group` is an HMAC-SHA256 pseudonym derived from
the player ID and the repository secret `REPLAY_PLAYER_SALT`.

## One-time repository setup

To enable player-disjoint training splits, add an Actions secret:

1. Open the private repository Settings.
2. Open Secrets and variables → Actions.
3. Create a repository secret named `REPLAY_PLAYER_SALT`.
4. Use a long random value and keep it private. Do not commit it or send it in chat.
5. Re-run the **Replay model training checks** workflow.

Until this secret exists, `player_group` remains `null`. The parser still
extracts replay events, but independent player-level splits cannot be built.

## Important limitations

These are parsed replay events, **not model-ready skill features**. A matching
beatmap is required to calculate hit offsets, misses against objects, aim error,
reading difficulty, and reliable stream/burst skill measurements. The extractor
does not guess those values and does not create training labels.

Raw `.osr` files may still contain identifying metadata. Keep this repository
private and only store replays you own or have permission to use.

Generated files are refreshed automatically when replay files or extractor
code change. Do not edit generated JSON files manually.
