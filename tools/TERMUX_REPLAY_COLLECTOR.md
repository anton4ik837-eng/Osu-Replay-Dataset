# Local replay collection on Android / Termux

The local daemon replaces scheduled GitHub Actions collection. It writes `.osr`
files directly into this checkout's `replays/` folders and keeps collector
state, manifests, ownership metadata, and credentials under the tablet user's
home directory. It does not push replay files to GitHub and does not start
model training.

## One-time setup

From the repository root in Termux:

```bash
python tools/local_replay_collector_daemon.py --configure
```

Enter the osu! OAuth client ID, client secret, and the existing
`REPLAY_CONSENT_TOKEN` when prompted. Secret input is hidden. The config is
stored at `~/.config/osu-replay-collector/credentials.json` with mode 0600.
Never commit or share that file.

## Test one cycle

```bash
python tools/local_replay_collector_daemon.py --once
```

The collector reads the active consent registry from the OAuth Worker every
cycle. Only users with explicit, current consent are eligible. The daemon
remembers which local replay belongs to which consenting user and removes
those locally collected files if that user's consent is withdrawn.

## Continuous collection

```bash
termux-wake-lock
python tools/local_replay_collector_daemon.py
```

Defaults: one cycle every 30 minutes, at most 30 actual replay-download
requests per cycle, score discovery limit 30 per player/mode, and 8 seconds
between API requests. The download cap counts failed and duplicate attempts,
so it cannot exceed 30 requests in a cycle.

Press Ctrl+C to stop. This daemon is independent of the local training daemon;
both can run in separate Termux sessions. Android may still stop background
processes under aggressive battery management, so exempt Termux from battery
optimization if continuous operation is required.

## Data and safety

- No GitHub Actions workflow is started by this daemon.
- No Git push or replay upload is performed.
- Replay files are stored only in the local checkout until separately copied
  or backed up by the owner.
- Collector state and ownership index are outside the repository.
- Active consent is re-fetched before every cycle; withdrawal cleanup only
  touches files created and indexed by this local collector.
