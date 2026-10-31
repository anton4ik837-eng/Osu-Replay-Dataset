# Local replay preparation

The script in this folder prepares copies of downloaded `.osr` files with neutral filenames. It does not upload anything to GitHub and never deletes or renames the originals.

## Android + Termux

1. Install Termux from its official F-Droid or GitHub distribution.
2. Open Termux and install Python: `pkg update && pkg install python`
3. Download `prepare_replays.py` from this repository to your phone.
4. Put downloaded replay files in one folder, for example `/storage/emulated/0/Download/osr_inbox`.
5. In Termux, allow storage access once: `termux-setup-storage`
6. Preview the operation (adjust paths if needed):
   `python ~/storage/downloads/prepare_replays.py ~/storage/shared/Download/osr_inbox --output ~/storage/shared/Download/ready_to_upload --dry-run`
7. If the preview is correct, run it again without `--dry-run`:
   `python ~/storage/downloads/prepare_replays.py ~/storage/shared/Download/osr_inbox --output ~/storage/shared/Download/ready_to_upload`

The output will look like:
```text
ready_to_upload/
  standard/
    std_000001.osr
  mania/
    mania_000001.osr
```

The script reads the mode byte from each replay header: mode 0 is Standard and mode 3 is Mania. Other modes are skipped. It detects exact duplicate files by SHA-256 and avoids reusing an existing number.

## Upload through GitHub in your browser

1. Open the private [Osu-Replay-Dataset repository](https://github.com/anton4ik837-eng/Osu-Replay-Dataset).
2. Open `replays/standard/` or `replays/mania/`.
3. Choose **Add file → Upload files** and select the prepared files from `ready_to_upload`.
4. Commit the upload. Do not upload the original files from the inbox.

## Privacy limitation — important

This script changes filenames only. The original `.osr` bytes are copied unchanged, so a player name or other identifying metadata embedded inside a replay can remain inside the file. A private repository limits visibility but does not make the replay anonymous. Only upload replays you own or have explicit permission to store and use for model training. If full anonymization is required, do not upload raw `.osr` files; use a reviewed parser/export pipeline that removes identifying fields and verify that the result still parses correctly.

## Desktop

The same script works with Python 3.10+ on Windows, macOS, and Linux:
`python prepare_replays.py ./osr_inbox --output ./ready_to_upload --dry-run`

Remove `--dry-run` to create the copies.