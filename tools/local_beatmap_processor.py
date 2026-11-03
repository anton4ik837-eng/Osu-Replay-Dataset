#!/usr/bin/env python3
"""Incrementally extract, checksum-join and match local replay data on Termux."""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
from dataset_writer_lock import dataset_writer_lock
ROOT=Path(__file__).resolve().parents[1]
CONFIG=Path.home()/".config"/"osu-replay-collector"/"credentials.json"
PROCESSED=("processed/events","processed/beatmaps","processed/matched")
NODE_BIN=shutil.which("node") or shutil.which("nodejs")
NPM_BIN=shutil.which("npm")
def run(cmd,env=None):
    print("\n$ "+" ".join(map(str,cmd)),flush=True)
    p=subprocess.run(cmd,cwd=ROOT,env=env,check=False)
    if p.returncode: raise RuntimeError(f"Команда завершилась с кодом {p.returncode}: {cmd[0]}")
def git(*args,check=True):
    return subprocess.run(["git",*args],cwd=ROOT,check=check,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
def credentials():
    try: data=json.loads(CONFIG.read_text(encoding="utf-8"))
    except Exception as e: raise RuntimeError("Не удалось прочитать локальные секреты; сначала настрой local_replay_collector_daemon.py --configure.") from e
    cid=str(data.get("OSU_CLIENT_ID","")).strip(); secret=str(data.get("OSU_CLIENT_SECRET","")).strip()
    if not cid.isdigit() or not secret: raise RuntimeError("В локальном файле нет OSU_CLIENT_ID/OSU_CLIENT_SECRET.")
    return cid,secret
def cycle(args):
    with dataset_writer_lock():
        if git("branch","--show-current").stdout.decode().strip()!="main": raise RuntimeError("Обработчик работает только в ветке main.")
        status=git("status","--porcelain","--untracked-files=all").stdout.decode().splitlines()
        dirty=[s for s in status if any(s[3:].strip().strip('"').startswith(p+"/") for p in PROCESSED)]
        if dirty: raise RuntimeError("В processed/ уже есть незакоммиченные изменения; цикл остановлен без перезаписи.")
        run(["git","fetch","origin","main"])
        if git("merge","--ff-only","origin/main",check=False).returncode:
            # Local commits may coexist with newer remote dataset commits.
            # Rebase only a clean worktree; never reset or discard user changes.
            dirty_now=git("status","--porcelain","--untracked-files=all").stdout.decode().splitlines()
            if dirty_now:
                raise RuntimeError("main разошлась с origin/main, а рабочая папка содержит незакоммиченные изменения. Ничего не удалено; сначала сохраните изменения.")
            rebased=git("rebase","origin/main",check=False)
            if rebased.returncode:
                git("rebase","--abort",check=False)
                raise RuntimeError("Локальные коммиты конфликтуют с origin/main. Rebase отменён автоматически; локальные коммиты сохранены.")
            print("Локальные коммиты безопасно перенесены поверх origin/main.",flush=True)
        probe=subprocess.run([NODE_BIN,"-e","require.resolve('osu-parsers')"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if probe.returncode: run([NPM_BIN,"install","--no-save","--no-audit","--no-fund","osu-parsers@4.1.7"])
        cid,secret=credentials(); env=os.environ.copy()
        env.update(OSU_CLIENT_ID=cid,OSU_CLIENT_SECRET=secret,OSU_HTTP_RETRIES=str(args.http_retries))
        run([NODE_BIN,"tools/extract_replay_events.mjs"],env)
        run([sys.executable,"tools/join_replay_beatmaps.py","--data-root",".","--map-dir","beatmaps/source","--delay",str(args.delay)],env)
        run([sys.executable,"tools/analyze_replay_map_matches.py","--data-root","."],env)
        run(["git","add","--",*PROCESSED])
        staged=git("diff","--cached","--name-only").stdout.decode().splitlines()
        if any(not any(p.startswith(root+"/") for root in PROCESSED) for p in staged): raise RuntimeError("Staging содержит файлы вне processed/; commit отменён.")
        if not staged:
            print("Новых изменений processed/ нет.",flush=True); return
        run(["git","-c","user.name=Osu Local Beatmap Processor","-c","user.email=osu-local-processor@users.noreply.github.com","commit","-m",f"Process replay dataset ({len(staged)} files)"])
        pushed=git("push","origin","HEAD:main",check=False)
        if pushed.returncode:
            run(["git","fetch","origin","main"])
            if git("rebase","origin/main",check=False).returncode:
                git("rebase","--abort",check=False); raise RuntimeError("Push отклонён; локальный commit сохранён, rebase не удался.")
            run(["git","push","origin","HEAD:main"])
        print(f"Опубликовано файлов processed/: {len(staged)}",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once",action="store_true"); p.add_argument("--interval-minutes",type=int,default=30)
    p.add_argument("--delay",type=float,default=.5); p.add_argument("--http-retries",type=int,default=1)
    a=p.parse_args()
    if not NODE_BIN:
        raise SystemExit("Node.js не найден. В Termux выполни: pkg update && pkg install nodejs -y, затем перезапусти обработчик.")
    if not NPM_BIN:
        raise SystemExit("npm не найден. Переустанови Node.js в Termux: pkg install nodejs -y.")
    if not 5<=a.interval_minutes<=1440 or not 0<=a.http_retries<=4 or not .5<=a.delay<=60: raise SystemExit("Проверь параметры: interval 5–1440, retries 0–4, delay 0.5–60.")
    if not (ROOT/"tools"/"extract_replay_events.mjs").is_file(): raise SystemExit("Запусти из репозитория Osu-Replay-Dataset.")
    print("Локальная обработка запущена. Обучение не запускается. Ctrl+C — остановить.",flush=True)
    while True:
        start=time.monotonic()
        try: cycle(a)
        except KeyboardInterrupt: print("\nОбработчик остановлен."); return 0
        except Exception as e: print(f"ОШИБКА ЦИКЛА: {e}",flush=True)
        if a.once: return 0
        wait=max(0,a.interval_minutes*60-(time.monotonic()-start)); print(f"Следующий цикл через {wait/60:.1f} мин.",flush=True)
        try: time.sleep(wait)
        except KeyboardInterrupt: print("\nОбработчик остановлен."); return 0
if __name__=="__main__": raise SystemExit(main())
