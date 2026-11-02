# Local replay collection on Android / Termux

The local daemon replaces scheduled GitHub Actions collection. It writes `.osr`
files directly into this checkout's `replays/` folders, hashes replay contents
to detect duplicates regardless of filename, and publishes only active-consent
collector-owned files to `origin/main`. Collector state, manifests, ownership
metadata, and credentials stay under the tablet user's home directory. It never
starts model training or GitHub Actions.

## One-time setup

From the repository root in Termux:

```bash
python tools/local_replay_collector_daemon.py --configure
```

Enter the osu! OAuth client ID, client secret, and the existing
`REPLAY_CONSENT_TOKEN` when prompted. Secret input is hidden. The config is
stored at `~/.config/osu-replay-collector/credentials.json` with mode 0600.
Never commit or share that file.

## GitHub publishing access

The tablet checkout must be on the `main` branch and have an `origin`
remote with Git push authentication already configured. Check this before
starting the daemon:

```bash
git branch --show-current
git remote -v
git push --dry-run origin main
```

The dry run must succeed. Do not put a personal access token into the remote
URL or into the collector credentials file.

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
- Before downloading, every existing local `.osr` file is hashed by content.
  A match is skipped even when the existing file has a sequential or otherwise
  different filename.
- New tablet files keep the established SHA-256 filename scheme.
- Before publishing, the daemon re-fetches `origin/main` and stages only paths
  in its ownership index for users with current consent.
- Known local training outputs (the last-trained state, UUID-named local
  checkpoints, and Python bytecode caches) may remain in the working tree.
  They are never staged or committed by the collector. If a remote update
  conflicts with a locally modified tracked training file, Git stops safely.
- Existing remote paths are compared by content. A different-content collision
  stops publication; no existing file is overwritten.
- A concurrent update to `main` is handled with a non-force rebase/push retry.
  If that cannot be completed safely, files and the local commit are retained
  for a later retry.
- Collector state and ownership index are outside the repository.
- Active consent is re-fetched before every cycle; withdrawal cleanup only
  touches files created and indexed by this local collector.
