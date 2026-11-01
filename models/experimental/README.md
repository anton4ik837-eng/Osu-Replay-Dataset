# Experimental diagnostic model v1

- Independent model family: `experimental_replay_diagnostic_v1`.
- Initialized from random weights; never loads or merges the main champion.
- Uses the latest `processed/events`, `processed/matched`, and `processed/beatmaps` snapshot from `main` at workflow start.
- First training run establishes a baseline. It does not need to beat the champion.
- Eligible target heads are retained in this research artifact; validation/test metrics and median-baseline comparisons are recorded for later retraining gates.
- Player IDs are optional. Stable `player_group` metadata enables player-disjoint splits; otherwise replay IDs are isolated and the report says so.
- Outputs stay under `models/experimental/`; this workflow never writes champion paths or pushes to `main`.

Run manually with **Actions → Experimental replay diagnostic model v1 → Run workflow**.
