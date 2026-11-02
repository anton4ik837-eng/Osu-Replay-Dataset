# Termux local-training daemon autostart

This setup starts only `training/local_training_daemon.py`. It does not start
the replay collector, enqueue jobs, or enable the night schedule.

## One-time setup

1. Install the separate **Termux:Boot** Android app from the same trusted
   Termux distribution source as Termux. Open it once after installation.
2. In Termux, run:

   ```sh
   mkdir -p ~/.termux/boot
   cp ~/osu-ai/repo/tools/termux/boot-local-training.sh ~/.termux/boot/20-local-training
   chmod 700 ~/.termux/boot/20-local-training
   ```

3. Start the daemon for the current session (no training is started unless the
   Worker already has a queued local-training job):

   ```sh
   bash ~/.termux/boot/20-local-training
   ```

The script requires the existing device pairing file at
`~/.config/osu-ai-training/device.json`. Logs are written to
`~/osu-ai/logs/local-training-daemon.log`.

## Verify

```sh
pgrep -af local_training_daemon.py
tail -n 40 ~/osu-ai/logs/local-training-daemon.log
```

The daemon polls the Worker for jobs. Keep the night schedule disabled until
the daemon connection and dashboard status have been checked. Android battery
optimization may still stop background work; allow Termux and Termux:Boot to
run in the background if the device offers those settings.
