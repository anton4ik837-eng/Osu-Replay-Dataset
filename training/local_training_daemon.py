#!/usr/bin/env python3
"""Local tablet training worker. Pair once, then keep this process running."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API = "https://osu-ai-training-telemetry.anton4ik837.workers.dev"
ROOT = Path(__file__).resolve().parents[1]
TOKEN_PATH = Path.home() / ".config" / "osu-ai-training" / "device.json"
POLL_SECONDS = 12
STOP_POLL_SECONDS = 12


def request_json(method: str, path: str, token: str = "", payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Accept": "application/json", "User-Agent": "Osu-AI-Local-Training-Daemon/1.0"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(API + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read(2_000_000).decode("utf-8")
    except urllib.error.HTTPError as exc:
        raw = exc.read(4000).decode("utf-8", "replace")
        try:
            detail = json.loads(raw).get("error", raw)
        except Exception:
            detail = raw
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError("Worker returned invalid JSON") from None
    if not isinstance(value, dict):
        raise RuntimeError("Worker returned an unexpected response")
    return value


def github_cli_token() -> str:
    result = subprocess.run(["gh", "auth", "token"], cwd=ROOT, text=True,
                            capture_output=True, timeout=15)
    if result.returncode:
        raise RuntimeError("GitHub CLI is not authenticated. Run gh auth login first.")
    token = result.stdout.strip()
    if not token:
        raise RuntimeError("GitHub CLI returned an empty token.")
    return token


def save_device_token(token: str, device_id: str) -> None:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = TOKEN_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps({"token": token, "device_id": device_id}, indent=2), encoding="utf-8")
    try:
        os.chmod(temp, 0o600)
    except OSError:
        pass
    temp.replace(TOKEN_PATH)
    try:
        os.chmod(TOKEN_PATH, 0o600)
    except OSError:
        pass


def pair_device() -> str:
    result = request_json("POST", "/api/device/local-training/pair",
                          github_cli_token(), {"label": "Lenovo Xiaoxin Pad Pro GT · Termux"})
    token = str(result.get("device_token") or "")
    device_id = str(result.get("device_id") or "")
    if not token or not device_id:
        raise RuntimeError("Device pairing response is incomplete.")
    save_device_token(token, device_id)
    print("Планшет привязан к панели обучения.", flush=True)
    return token


def load_device_token(force_pair: bool = False) -> str:
    if not force_pair:
        try:
            saved = json.loads(TOKEN_PATH.read_text(encoding="utf-8"))
            token = str(saved.get("token") or "")
            if token:
                return token
        except (OSError, ValueError, TypeError):
            pass
    return pair_device()


def post_event(token: str, payload: dict) -> None:
    last_error = None
    for attempt in range(3):
        try:
            request_json("POST", "/api/device/local-training/event", token, payload)
            return
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"Telemetry delivery failed after retries: {last_error}")


def send_failure(token: str, run_id: str, message: str, stopped: bool = False) -> None:
    post_event(token, {
        "event": "failed", "run_id": run_id, "run_attempt": 1, "trial": 1,
        "error": message[:1000], "job_status": "stopped" if stopped else "failed",
        "status": "stopped" if stopped else "failure"
    })


def prepare_training(job: dict) -> tuple[list[str], dict[str, str], Path, Path, Path]:
    run_id = str(job["run_id"])
    cfg = job.get("config") or {}
    mode = str(cfg.get("training_mode", "continue"))
    epochs = int(cfg.get("epochs", 200))
    patience = int(cfg.get("patience", 20))
    trials = int(cfg.get("trials", 1))
    learning_rate = float(cfg.get("learning_rate", 0.00025))
    if "hidden_units" not in cfg:
        raise ValueError("Задание не содержит hidden_units. Запуск отменён, чтобы не подменять выбранные 64 нейрона значением 32.")
    hidden_units = int(cfg["hidden_units"])
    if mode not in ("continue", "fresh") or not 50 <= epochs <= 400 or not 0 <= patience <= 50 or not 1 <= trials <= 5 or not 0.00001 <= learning_rate <= 0.005 or not 16 <= hidden_units <= 512:
        raise ValueError("Server sent invalid training parameters (hidden_units must be explicitly set to an integer from 16 to 512).")

    init_model = None
    if mode == "continue":
        last_trained = ROOT / "models" / "replay-diagnostic-last-trained.json"
        incumbent = ROOT / "models" / "replay-diagnostic-model.json"
        init_model = last_trained if last_trained.is_file() else incumbent
        if init_model.is_file():
            try:
                saved = json.loads(init_model.read_text(encoding="utf-8"))
                saved_hidden = int((saved.get("architecture") or {}).get("hidden") or 0)
                if not saved_hidden:
                    saved_weights = saved.get("weights") or {}
                    saved_hidden = len(saved_weights.get("b1") or [])
                if saved_hidden > hidden_units:
                    print(f"АРХИТЕКТУРА: задание запросило {hidden_units}, но чекпоинт содержит {saved_hidden}. Сохраняю {saved_hidden} нейронов; уменьшение запрещено.", flush=True)
                    hidden_units = saved_hidden
            except Exception as exc:
                raise ValueError(f"Не удалось проверить архитектуру исходного чекпоинта: {exc}") from exc

    checkpoint = ROOT / "models" / "checkpoints" / run_id
    checkpoint.mkdir(parents=True, exist_ok=False)
    candidate = checkpoint / "replay-diagnostic-model.candidate.json"
    segments = checkpoint / "diagnostic_segments.jsonl"
    telemetry = checkpoint / "telemetry.jsonl"
    log = checkpoint / "training.log"

    command = [
        sys.executable, str(ROOT / "training" / "train_diagnostic_model.py"),
        "--data-root", ".", "--output", str(candidate.relative_to(ROOT)),
        "--segments-output", str(segments.relative_to(ROOT)),
        "--epochs", str(epochs), "--hidden", str(hidden_units), "--patience", str(patience), "--trials", str(trials),
        "--learning-rate", str(learning_rate), "--telemetry-log", str(telemetry.relative_to(ROOT))
    ]
    if mode == "continue" and init_model is not None and init_model.is_file():
        command.extend(["--init-model", str(init_model.relative_to(ROOT))])

    env = dict(os.environ)
    env["LOCAL_TRAINING_RUN_ID"] = run_id
    env["LOCAL_TRAINING_RUN_ATTEMPT"] = "1"
    # Older local trainer checkouts also read the standard Actions variables.
    # The Worker strips run_url for local-* IDs, so no fake Actions link is published.
    env["GITHUB_RUN_ID"] = run_id
    env["GITHUB_RUN_ATTEMPT"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return command, env, checkpoint, telemetry, candidate


def print_training_event(event: dict) -> None:
    kind = event.get("event")
    if kind == "started":
        print("\\n" + "=" * 54, flush=True)
        print("ОБУЧЕНИЕ НА ПЛАНШЕТЕ: СТАРТ", flush=True)
        print(f"Реплеев: {event.get('replay_count', '?')} | Сегментов: {event.get('segment_count', '?')} | "
              f"Игроков-групп: {event.get('player_group_count', '?')}", flush=True)
        print(f"Эпох: {event.get('total_epochs', '?')} | Попыток: {event.get('trials', '?')} | "
              f"Warm start: {'да' if event.get('warm_started') else 'нет'}", flush=True)
        splits = event.get("split_summary") or {}
        if splits:
            print("Разделение: " + " | ".join(
                f"{name}: {data.get('player_groups', '?')} групп / {data.get('segments', '?')} сегм."
                for name, data in splits.items()), flush=True)
        print("=" * 54, flush=True)
    elif kind == "epoch":
        epoch = event.get("epoch", "?")
        total = event.get("total_epochs", "?")
        train_loss = event.get("train_loss")
        val_loss = event.get("validation_loss")
        lr = event.get("learning_rate")
        def fmt(value):
            return f"{value:.6f}" if isinstance(value, (int, float)) else "—"
        print(f"[Попытка {event.get('trial', 1)}] Эпоха {epoch}/{total} | "
              f"train loss: {fmt(train_loss)} | val loss: {fmt(val_loss)}"
              + (f" | LR: {fmt(lr)}" if lr is not None else ""), flush=True)
    elif kind == "completed":
        print("Тренер завершил эпохи; проверяю candidate-модель и сохранение чекпоинта…", flush=True)
    elif kind in ("failed", "error"):
        print(f"Событие тренера {kind}: {event.get('error', event)}", file=sys.stderr, flush=True)


def forward_events(token: str, run_id: str, telemetry: Path, offset: int,
                   hold_completed: bool = True) -> tuple[int, dict | None]:
    pending = None
    if not telemetry.exists():
        return offset, pending
    with telemetry.open("r", encoding="utf-8") as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line:
                break
            offset = stream.tell()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("run_id") != run_id:
                continue
            print_training_event(event)
            if event.get("event") == "completed" and hold_completed:
                pending = event
                continue
            post_event(token, event)
    return offset, pending


def check_stop(token: str, run_id: str) -> bool:
    result = request_json("GET", "/api/device/local-training/stop?run_id=" + run_id, token)
    return bool(result.get("stop_requested"))


def execute_job(token: str, job: dict) -> None:
    run_id = str(job["run_id"])
    try:
        command, env, checkpoint, telemetry, candidate = prepare_training(job)
    except Exception as exc:
        send_failure(token, run_id, f"Не удалось подготовить локальное обучение: {type(exc).__name__}: {exc}")
        raise
    log_path = checkpoint / "training.log"
    print(f"\\nПолучено задание: {run_id}", flush=True)
    print(f"Лог: {log_path}", flush=True)
    print("Подготовка датасета и запуск тренера…", flush=True)
    offset = 0
    pending_completed = None
    stop_requested = False
    last_stop_check = 0.0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                try:
                    offset, pending = forward_events(token, run_id, telemetry, offset, True)
                    if pending:
                        pending_completed = pending
                    now = time.monotonic()
                    if now - last_stop_check >= STOP_POLL_SECONDS:
                        last_stop_check = now
                        if check_stop(token, run_id):
                            stop_requested = True
                            process.terminate()
                            try:
                                process.wait(timeout=12)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait(timeout=5)
                            break
                except Exception as exc:
                    print(f"Связь с панелью временно недоступна: {exc}", file=sys.stderr, flush=True)
                time.sleep(3)
        except KeyboardInterrupt:
            stop_requested = True
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

        exit_code = process.wait()
        try:
            offset, pending = forward_events(token, run_id, telemetry, offset, True)
            if pending:
                pending_completed = pending
        except Exception as exc:
            print(f"Не удалось дочитать телеметрию: {exc}", file=sys.stderr, flush=True)

    if stop_requested:
        send_failure(token, run_id, "Остановлено владельцем через сайт.", stopped=True)
        print("Обучение остановлено по команде сайта.", flush=True)
        return
    if exit_code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        send_failure(token, run_id, f"Тренер завершился с кодом {exit_code}. {tail}")
        print(f"Ошибка обучения, код {exit_code}. Лог: {log_path}", file=sys.stderr, flush=True)
        return
    if not candidate.is_file():
        send_failure(token, run_id, "Тренер завершился без candidate checkpoint.")
        raise RuntimeError("Candidate checkpoint was not created.")

    model = json.loads(candidate.read_text(encoding="utf-8"))
    if model.get("model_type") != "objective_replay_outcome_evaluator" or not model.get("weights"):
        send_failure(token, run_id, "Candidate checkpoint failed model validation.")
        raise RuntimeError("Candidate checkpoint validation failed.")

    # Run the independent paired test quality gate before promotion. It can
    # replace only heads that beat the incumbent by >=1%, preserving other heads.
    training = model.get("training", {})
    last_trained = ROOT / "models" / "replay-diagnostic-last-trained.json"
    active_model = ROOT / "models" / "replay-diagnostic-model.json"
    promoted_model = candidate
    quality_report = checkpoint / "quality-gate-report.json"
    if active_model.is_file():
        merged_candidate = checkpoint / "replay-diagnostic-model.merged.json"
        gate_command = [
            sys.executable, str(ROOT / "training" / "compare_models.py"),
            "--data-root", ".", "--incumbent", str(active_model.relative_to(ROOT)),
            "--candidate", str(candidate.relative_to(ROOT)),
            "--merged-output", str(merged_candidate.relative_to(ROOT)),
            "--report-output", str(quality_report.relative_to(ROOT)),
            "--min-relative-improvement", "0.01"
        ]
        gate = subprocess.run(gate_command, cwd=ROOT, text=True, capture_output=True)
        if gate.returncode != 0:
            detail = (gate.stderr or gate.stdout)[-2000:]
            send_failure(token, run_id, "Независимая проверка качества не завершилась: " + detail)
            raise RuntimeError("Independent model quality gate failed: " + detail)
        report = json.loads(quality_report.read_text(encoding="utf-8"))
        promoted = bool(report.get("promotion_allowed") and merged_candidate.is_file())
        if promoted:
            promoted_model = merged_candidate
    else:
        # First model has no incumbent; require a real validation improvement.
        promoted = bool(training.get("validation_improved") and int(training.get("best_epoch") or 0) > 0
                        and float(training.get("validation_improvement") or 0.0) > 1e-8)
        report = {"quality_gate": "first_model_validation" if promoted else "rejected",
                  "promotion_allowed": promoted}
        quality_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if promoted:
        if last_trained.exists():
            shutil.copy2(last_trained, checkpoint / "previous-last-trained.backup.json")
        if active_model.exists():
            shutil.copy2(active_model, checkpoint / "previous-active-model.backup.json")
        shutil.copy2(promoted_model, last_trained)
        shutil.copy2(promoted_model, active_model)
    manifest = {
        "run_id": run_id, "executor": "local-tablet", "training_mode": (job.get("config") or {}).get("training_mode"),
        "candidate": str(candidate.relative_to(ROOT)),
        "warm_start_checkpoint": str(last_trained.relative_to(ROOT)) if promoted else (str(last_trained.relative_to(ROOT)) if last_trained.exists() else None),
        "active_model": str(active_model.relative_to(ROOT)),
        "active_model_modified": promoted, "promoted": promoted,
        "promotion_reason": "independent_test_quality_gate_passed" if promoted else "quality_gate_rejected",
        "quality_gate_report": str(quality_report.relative_to(ROOT)),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training": training
    }
    (checkpoint / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    final_event = pending_completed or {
        "event": "completed", "run_id": run_id, "run_attempt": 1, "trial": int((job.get("config") or {}).get("trials", 1)),
        "epoch": model.get("training", {}).get("best_epoch", 0),
        "best_epoch": model.get("training", {}).get("best_epoch"),
        "total_epochs": len(model.get("training", {}).get("epoch_history", [])),
        "validation_loss": model.get("training", {}).get("validation_loss"),
        "replay_count": sum(model.get("training", {}).get("replay_counts", {}).values()),
        "segment_count": sum(model.get("training", {}).get("segment_counts", {}).values()),
        "warm_started": model.get("training", {}).get("warm_started"),
        "player_disjoint": model.get("training", {}).get("player_disjoint"),
        "metrics": model.get("training", {}).get("objective_test_metrics", {}),
        "validation_metrics": model.get("training", {}).get("validation_head_selection", {})
    }
    final_event["event"] = "completed"
    final_event["run_id"] = run_id
    final_event["run_attempt"] = 1
    final_event["promoted"] = promoted
    final_event["promotion_status"] = "promoted" if promoted else "rejected_no_validation_gain"
    final_event["validation_improved"] = bool(training.get("validation_improved"))
    final_event["validation_improvement"] = training.get("validation_improvement")
    final_event["weight_delta_l2"] = training.get("weight_delta_l2")
    final_event["weight_delta_max"] = training.get("weight_delta_max")
    post_event(token, final_event)
    print(f"Обучение завершено. Candidate сохранён: {candidate}", flush=True)
    if promoted:
        print("Подтверждено улучшение: обновлены warm-start checkpoint и активная модель.", flush=True)
    else:
        print("Candidate отклонён: validation не показал улучшения. Обе рабочие модели сохранены без изменений.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="store_true", help="Renew the local device pairing.")
    parser.add_argument("--once", action="store_true", help="Poll once, then exit.")
    args = parser.parse_args()
    if not (ROOT / "training" / "train_diagnostic_model.py").is_file():
        print("Run this script from the Osu-Replay-Dataset checkout.", file=sys.stderr)
        return 2

    token = load_device_token(args.pair)
    print("Локальный агент подключён. Ожидаю задание с сайта…", flush=True)
    print(f"Проверка очереди каждые {POLL_SECONDS} сек. Для остановки агента нажми Ctrl+C.", flush=True)
    while True:
        try:
            response = request_json("GET", "/api/device/local-training/next", token)
            job = response.get("job")
            if job:
                execute_job(token, job)
            elif args.once:
                return 0
        except RuntimeError as exc:
            message = str(exc)
            if "401" in message or "expired device token" in message.lower():
                token = pair_device()
            else:
                print(f"Связь с сервером: {message}", file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            print("Local training agent stopped.", flush=True)
            return 0
        except Exception as exc:
            print(f"Ошибка локального агента: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
