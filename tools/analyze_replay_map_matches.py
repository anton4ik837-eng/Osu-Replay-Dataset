#!/usr/bin/env python3
"""Create beatmap-aware object-to-input matches for exact-checksum Standard replays."""
import argparse
import json
import math
from pathlib import Path

KEYS = ("left1", "right1", "left2", "right2", "smoke")


def rising_edge_presses(frames, hard_rock=False):
    previous = {key: False for key in KEYS}
    presses = []
    for frame in frames:
        buttons = frame.get("buttons") or {}
        if not isinstance(buttons, dict):
            continue
        for key in KEYS:
            down = bool(buttons.get(key, False))
            if down and not previous[key]:
                x, y, at = frame.get("x"), frame.get("y"), frame.get("time")
                if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, at)):
                    presses.append({"time": float(at), "x": float(x), "y": 384.0 - float(y) if hard_rock else float(y), "key": key})
            previous[key] = down
    return sorted(presses, key=lambda event: event["time"])


def assign_objects(objects, presses, radius):
    tolerance = max(30.0, radius * 2.0)
    candidates = []
    for obj in objects:
        choices = []
        for index, press in enumerate(presses):
            delta = press["time"] - obj["time"]
            if abs(delta) > 150:
                continue
            distance = math.hypot(press["x"] - obj["x"], press["y"] - obj["y"])
            if distance > tolerance:
                continue
            choices.append({"event": index, "score": abs(delta) + distance / tolerance * 35.0})
        choices.sort(key=lambda item: (item["score"], item["event"]))
        candidates.append(choices)

    owner = [-1] * len(presses)
    assigned = [-1] * len(objects)

    def augment(object_index, visited):
        for candidate in candidates[object_index]:
            press_index = candidate["event"]
            if press_index in visited:
                continue
            visited.add(press_index)
            previous_owner = owner[press_index]
            if previous_owner == -1 or augment(previous_owner, visited):
                owner[press_index] = object_index
                assigned[object_index] = press_index
                return True
        return False

    order = sorted(range(len(objects)), key=lambda i: (
        len(candidates[i]),
        candidates[i][0]["score"] if candidates[i] else float("inf"),
        objects[i]["time"],
    ))
    for object_index in order:
        augment(object_index, set())

    rows = []
    for index, obj in enumerate(objects):
        press_index = assigned[index]
        if press_index < 0:
            rows.append({
                "object_index": index + 1, "time": obj["time"], "type": obj["type"],
                "x": obj["x"], "y": obj["y"], "end_time": obj["end_time"],
                "miss": True, "offset_ms": None, "aim_error_px": None,
            })
            continue
        press = presses[press_index]
        rows.append({
            "object_index": index + 1, "time": obj["time"], "type": obj["type"],
            "x": obj["x"], "y": obj["y"], "end_time": obj["end_time"],
            "miss": False, "offset_ms": round(press["time"] - obj["time"], 3),
            "aim_error_px": round(math.hypot(press["x"] - obj["x"], press["y"] - obj["y"]), 3),
            "press_time": press["time"], "press_key": press["key"],
        })
    used = {index for index in assigned if index >= 0}
    return rows, len(presses) - len(used)


def mania_transitions(frames, key_count):
    lanes = max(1, min(10, int(key_count or 1)))
    mask = (1 << lanes) - 1
    previous = 0
    presses, releases = [[] for _ in range(lanes)], [[] for _ in range(lanes)]
    for frame in frames:
        raw = frame.get("x")
        if not isinstance(raw, (int, float)) or not math.isfinite(raw):
            continue
        down = int(round(raw)) & mask
        pressed, released = down & ~previous, previous & ~down
        for lane in range(lanes):
            bit = 1 << lane
            if pressed & bit:
                presses[lane].append(float(frame["time"]))
            if released & bit:
                releases[lane].append(float(frame["time"]))
        previous = down
    return presses, releases


def timed_assignment(objects, event_times, window):
    candidates = []
    for obj in objects:
        candidates.append(sorted(
            [(i, abs(at - obj["time"])) for i, at in enumerate(event_times)
             if abs(at - obj["time"]) <= window],
            key=lambda item: (item[1], item[0])
        ))
    owner, assigned = [-1] * len(event_times), [-1] * len(objects)

    def augment(object_index, visited):
        for event_index, _ in candidates[object_index]:
            if event_index in visited:
                continue
            visited.add(event_index)
            previous_owner = owner[event_index]
            if previous_owner == -1 or augment(previous_owner, visited):
                owner[event_index] = object_index
                assigned[object_index] = event_index
                return True
        return False

    for object_index in sorted(range(len(objects)), key=lambda i: (
        len(candidates[i]), candidates[i][0][1] if candidates[i] else float("inf"), objects[i]["time"]
    )):
        augment(object_index, set())
    return assigned


def analyze_mania(event, beatmap):
    keys = int(beatmap.get("keys") or 0)
    if not 1 <= keys <= 10:
        raise ValueError("mania beatmap has invalid key count")
    presses, releases = mania_transitions(event.get("frames") or [], keys)
    objects = beatmap.get("objects", [])
    rows = []
    for lane in range(keys):
        lane_objects = [obj for obj in objects if int(obj.get("column", -1)) == lane]
        lane_press_times = presses[lane]
        assignment = timed_assignment(lane_objects, lane_press_times, 150)
        for obj_index, obj in enumerate(lane_objects):
            event_index = assignment[obj_index]
            if event_index < 0:
                rows.append({"time": obj["time"], "lane": lane, "type": obj["type"], "miss": True, "offset_ms": None})
                continue
            press_time = lane_press_times[event_index]
            row = {"time": obj["time"], "lane": lane, "type": obj["type"], "miss": False,
                   "offset_ms": round(press_time - obj["time"], 3), "press_time": press_time}
            if obj.get("type") == "hold":
                lane_release_times = releases[lane]
                release_candidates = [(i, abs(at - obj["end_time"])) for i, at in enumerate(lane_release_times)
                                      if at >= press_time and abs(at - obj["end_time"]) <= 250]
                if release_candidates:
                    release_index, _ = min(release_candidates, key=lambda item: (item[1], item[0]))
                    row["release_offset_ms"] = round(lane_release_times[release_index] - obj["end_time"], 3)
                    row["release_miss"] = False
                else:
                    row["release_offset_ms"] = None
                    row["release_miss"] = True
            rows.append(row)
    rows.sort(key=lambda row: row["time"])
    return {"rows": rows, "matched_count": sum(not row["miss"] for row in rows),
            "miss_count": sum(row["miss"] for row in rows),
            "release_miss_count": sum(bool(row.get("release_miss")) for row in rows),
            "unmatched_press_count": sum(len(lane) for lane in presses) - sum(not row["miss"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.data_root
    events_dir = root / "processed" / "events"
    maps_dir = root / "processed" / "beatmaps"
    output_dir = root / "processed" / "matched"
    output_dir.mkdir(parents=True, exist_ok=True)
    joined = skipped = failed = 0

    for event_path in sorted(events_dir.glob("*.json")):
        try:
            event = json.loads(event_path.read_text(encoding="utf-8"))
            checksum = str(event.get("beatmap_md5") or "").lower()
            map_path = maps_dir / (checksum + ".json")
            if not map_path.exists():
                skipped += 1
                continue
            beatmap = json.loads(map_path.read_text(encoding="utf-8"))
            if beatmap.get("beatmap_md5") != checksum:
                raise ValueError("beatmap checksum does not match replay header")
            if event.get("mode") == "standard" and beatmap.get("mode") == "standard":
                mods = str((event.get("score_result") or {}).get("mods") or "").upper()
                hard_rock = "HR" in mods or "HARDROCK" in mods
                objects = [obj for obj in beatmap.get("objects", []) if obj.get("type") != "spinner"]
                presses = rising_edge_presses(event.get("frames") or [], hard_rock=hard_rock)
                rows, unmatched = assign_objects(objects, presses, 54.4 - 4.48 * float(beatmap.get("circle_size") or 5))
                matched = [row for row in rows if not row["miss"]]
                offsets = [row["offset_ms"] for row in matched]
                aim = [row["aim_error_px"] for row in matched]
                payload = {
                    "schema_version": 1, "replay_id": event.get("replay_id"), "beatmap_md5": checksum,
                    "match_method": "exact_osr_md5_plus_one_to_one_time_and_cursor", "mode": "standard",
                    "object_count": len(objects), "matched_count": len(matched),
                    "miss_count": len(rows) - len(matched), "unmatched_press_count": unmatched,
                    "median_abs_offset_ms": sorted(abs(x) for x in offsets)[len(offsets)//2] if offsets else None,
                    "mean_offset_ms": sum(offsets) / len(offsets) if offsets else None,
                    "mean_aim_error_px": sum(aim) / len(aim) if aim else None, "rows": rows,
                }
            elif event.get("mode") == "mania" and beatmap.get("mode") == "mania":
                result = analyze_mania(event, beatmap)
                payload = {"schema_version": 1, "replay_id": event.get("replay_id"), "beatmap_md5": checksum,
                           "match_method": "exact_osr_md5_plus_lane_and_time", "mode": "mania",
                           "object_count": len(result["rows"]), **result}
            else:
                skipped += 1
                continue
            (output_dir / (event_path.stem + ".json")).write_text(
                json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8"
            )
            joined += 1
        except Exception as error:
            failed += 1
            print("FAIL", event_path.name, str(error)[:200])
    print(json.dumps({"matched_replays": joined, "skipped_without_exact_standard_map": skipped, "failed": failed}, indent=2))
    if failed:
        print("NOTICE: some replay matches failed; successfully processed matches were retained.")


if __name__ == "__main__":
    main()
