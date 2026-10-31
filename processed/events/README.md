# Extracted replay events

This folder is generated automatically from raw `.osr` files by
`tools/extract_replay_events.mjs` in the GitHub Actions workflow.

Each `<replay_id>.json` contains:
- anonymous replay ID and game mode;
- parser version;
- frame timestamps and intervals;
- cursor coordinates where exposed by the parser;
- replay button-state flags where exposed by the parser.

The extractor deliberately omits player names, replay MD5 values, score IDs,
and other `ScoreInfo` fields.

## Important limitations

These are parsed replay events, **not model-ready skill features**. A matching
beatmap is required to calculate hit offsets, misses against objects, aim error,
reading difficulty, and reliable stream/burst skill measurements. The extractor
does not guess those values and does not create training labels.

Raw `.osr` files may still contain identifying metadata. Keep this repository
private and only store replays you own or have permission to use.

Generated files are refreshed automatically when replay files or extractor
code change. Do not edit generated JSON files manually.
