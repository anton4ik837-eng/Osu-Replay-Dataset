#!/usr/bin/env python3
"""Train a beatmap-aware replay diagnostic model from verified object matches.

Targets are measured outcomes (timing, misses, aim error, hold releases), not
subjective player-skill ratings. Splits are player-disjoint when player_group
is available; otherwise they are replay-disjoint and explicitly marked.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from .replay_ids import is_valid_replay_id
except ImportError:  # Direct script execution from the training directory.
    from replay_ids import is_valid_replay_id

FEATURES = (
    "mode_standard", "mode_mania", "log_object_count", "object_density_hz",
    "bpm_base", "circle_size", "overall_difficulty", "approach_rate",
    "slider_ratio", "hold_ratio", "key_count", "map_gap_median_ms",
    "map_gap_iqr_ms", "map_gap_cv", "fast_gap_ratio_125ms",
    "medium_gap_ratio_250ms", "chord_ratio", "jump_distance_mean_norm",
    "jump_distance_p90_norm", "jump_distance_cv", "lane_change_ratio",
    "frame_count_log", "frame_interval_median_ms", "frame_interval_iqr_ms",
    "press_rate_hz", "press_gap_median_ms", "press_gap_cv",
    "long_press_gap_ratio", "key_switch_rate", "cursor_coverage",
    "cursor_step_mean_norm", "cursor_step_p90_norm", "cursor_speed_p95_norm",
    "cursor_x_std_norm", "cursor_y_std_norm",
)
TARGETS = (
    "timing_abs_median_ms", "timing_offset_std_ms", "timing_bias_ms",
    "miss_rate", "early_ratio", "aim_error_radius_ratio",
    "hold_release_abs_median_ms", "hold_release_miss_rate",
    "stream_timing_abs_median_ms", "stream_timing_offset_std_ms", "stream_timing_bias_ms",
    "burst_timing_abs_median_ms", "burst_timing_offset_std_ms", "burst_timing_bias_ms",
)
RANGES = {
    "timing_abs_median_ms": (0.0, 150.0),
    "timing_offset_std_ms": (0.0, 100.0),
    "timing_bias_ms": (-150.0, 150.0),
    "miss_rate": (0.0, 1.0),
    "early_ratio": (0.0, 1.0),
    "aim_error_radius_ratio": (0.0, 3.0),
    "hold_release_abs_median_ms": (0.0, 250.0),
    "hold_release_miss_rate": (0.0, 1.0),
    "stream_timing_abs_median_ms": (0.0, 150.0),
    "stream_timing_offset_std_ms": (0.0, 100.0),
    "stream_timing_bias_ms": (-150.0, 150.0),
    "burst_timing_abs_median_ms": (0.0, 150.0),
    "burst_timing_offset_std_ms": (0.0, 100.0),
    "burst_timing_bias_ms": (-150.0, 150.0),
}
BUTTONS = ("left1", "right1", "left2", "right2", "smoke")


def target_minimums(name):
    """Minimum labelled segments required in train, validation and test."""
    if name.startswith(("stream_", "burst_")):
        return 40, 10, 20
    if name.startswith("hold_release_"):
        return 20, 3, 2
    return 20, 3, 5


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else 0.0


def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return 0.0, 0.0, 0.0
    med = float(np.median(a))
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25))
    mean = float(np.mean(a))
    cv = float(np.std(a) / abs(mean)) if abs(mean) > 1e-9 else 0.0
    return med, iqr, cv


def rising_edges(event, mode, keys):
    frames = event.get("frames") or []
    times, lanes, coords, intervals, switches = [], [], [], [], 0
    if mode == "standard":
        previous = {key: False for key in BUTTONS}
        last_key = None
        for frame in frames:
            state = frame.get("buttons")
            if not isinstance(state, dict):
                continue
            active = [key for key in BUTTONS if bool(state.get(key, False))]
            new = [key for key in active if not previous[key]]
            if new and finite(frame.get("time")):
                times.append(float(frame["time"]))
                key = new[0]
                if last_key is not None and key != last_key:
                    switches += 1
                last_key = key
            for key in BUTTONS:
                previous[key] = bool(state.get(key, False))
            if finite(frame.get("x")) and finite(frame.get("y")) and finite(frame.get("time")):
                coords.append((float(frame["time"]), float(frame["x"]), float(frame["y"])))
            if finite(frame.get("interval")) and float(frame["interval"]) > 0:
                intervals.append(float(frame["interval"]))
    else:
        lane_count = max(1, min(10, int(keys or 1)))
        mask = (1 << lane_count) - 1
        previous = 0
        for frame in frames:
            raw = frame.get("x")
            if not finite(raw) or not finite(frame.get("time")):
                continue
            down = int(round(raw)) & mask
            pressed = down & ~previous
            for lane in range(lane_count):
                if pressed & (1 << lane):
                    times.append(float(frame["time"]))
                    lanes.append(lane)
            switches += int((down ^ previous).bit_count())
            previous = down
            if finite(frame.get("interval")) and float(frame["interval"]) > 0:
                intervals.append(float(frame["interval"]))
    times.sort()
    return times, lanes, coords, intervals, switches


def bucket_frames(event):
    result={}
    for frame in event.get("frames") or []:
        if finite(frame.get("time")):
            result.setdefault(int(float(frame["time"])//8000),[]).append(frame)
    return result


def feature_vector(event, beatmap, objects, start, end, frame_subset=None):
    mode = event["mode"]
    keys = beatmap.get("keys") or 0
    local = [o for o in objects if start <= float(o.get("time", -1)) < end]
    if len(local) < 5:
        return None
    local.sort(key=lambda o: float(o["time"]))
    object_times = [float(o["time"]) for o in local]
    unique_times = sorted(set(object_times))
    gaps = [b-a for a,b in zip(unique_times, unique_times[1:]) if b > a]
    gap_med, gap_iqr, gap_cv = stats(gaps)
    fast = sum(g <= 125 for g in gaps) / len(gaps) if gaps else 0.0
    medium = sum(g <= 250 for g in gaps) / len(gaps) if gaps else 0.0
    counts = [o.get("type") for o in local]
    slider_ratio = counts.count("slider") / len(local) if mode == "standard" else 0.0
    hold_ratio = counts.count("hold") / len(local) if mode == "mania" else 0.0
    chord_ratio = 1.0 - len(unique_times) / len(local)
    density = len(local) / max((end-start)/1000.0, .001)
    jump = []
    if mode == "standard":
        for a,b in zip(local, local[1:]):
            if all(finite(a.get(k)) and finite(b.get(k)) for k in ("x","y")):
                jump.append(math.hypot(float(b["x"])-float(a["x"]), float(b["y"])-float(a["y"])) / 512.0)
        lane_changes = 0.0
    else:
        cols = [int(o.get("column", 0)) for o in local]
        lane_changes = sum(a != b for a,b in zip(cols, cols[1:])) / max(len(cols)-1, 1)
    jump_med, jump_iqr, jump_cv = stats(jump)

    if frame_subset is None:
        frame_subset = [f for f in (event.get("frames") or [])
                        if finite(f.get("time")) and start <= float(f["time"]) < end]
    all_times, all_lanes, all_coords, frame_intervals, switches = rising_edges({"frames":frame_subset}, mode, keys)
    press_times = all_times
    press_gaps = [b-a for a,b in zip(press_times, press_times[1:]) if b > a]
    pg_med, pg_iqr, pg_cv = stats(press_gaps)
    local_intervals = [float(f["interval"]) for f in frame_subset
                       if finite(f.get("interval")) and float(f["interval"]) > 0]
    coords = [(x,y) for t,x,y in all_coords]
    steps, speeds = [], []
    for a,b in zip(all_coords, all_coords[1:]):
        if b[0] > a[0]:
            dt = (b[0]-a[0])/1000.0
            dist = math.hypot(b[1]-a[1], b[2]-a[2])/512.0
            steps.append(dist)
            speeds.append(dist/max(dt,.001))
    xstd = float(np.std([p[0] for p in coords])/512.0) if coords else 0.0
    ystd = float(np.std([p[1] for p in coords])/384.0) if coords else 0.0
    frame_med, frame_iqr, _ = stats(local_intervals)
    long_ratio = sum(g > max(2.5*pg_med,250.0) for g in press_gaps)/len(press_gaps) if press_gaps and pg_med else 0.0
    key_switch_rate = switches/max(len(frame_subset)-1,1)
    radius = max(30.0, 54.4 - 4.48*float(beatmap.get("circle_size") or 0))
    vec = [
        float(mode=="standard"), float(mode=="mania"), math.log1p(len(local)), density,
        float(beatmap.get("bpm_base") or 0), float(beatmap.get("circle_size") or 0),
        float(beatmap.get("overall_difficulty") or 0), float(beatmap.get("approach_rate") or 0),
        slider_ratio, hold_ratio, float(keys or 0), gap_med, gap_iqr, gap_cv,
        fast, medium, chord_ratio,
        float(np.mean(jump)) if jump else 0.0, percentile(jump,90), jump_cv,
        lane_changes, math.log1p(len(frame_subset)), frame_med, frame_iqr,
        len(press_times)/max((end-start)/1000.0,.001), pg_med, pg_cv, long_ratio,
        key_switch_rate, len(coords)/max(len(frame_subset),1),
        float(np.mean(steps)) if steps else 0.0, percentile(steps,90),
        percentile(speeds,95), xstd, ystd,
    ]
    if len(vec) != len(FEATURES) or not np.isfinite(vec).all():
        raise ValueError(f"{event['replay_id']} produced invalid feature vector.")
    return vec, radius, local


def classify_skill_patterns(rows):
    """Return distinct-onset stream and burst groups from matched map objects.

    Simultaneous Mania chords count as one onset. A run continues while
    consecutive onsets are no more than 250 ms apart: 4+ onsets are streams,
    while 2–3 onsets are bursts. This is a deterministic map-pattern label,
    not a subjective skill judgement.
    """
    timed = [row for row in rows if finite(row.get("time"))]
    timed.sort(key=lambda row: float(row["time"]))
    onsets = []
    for row in timed:
        timestamp = float(row["time"])
        if onsets and abs(timestamp - onsets[-1][0]) <= 0.5:
            onsets[-1][1].append(row)
        else:
            onsets.append([timestamp, [row]])

    runs, current = [], []
    for onset in onsets:
        if current and onset[0] - current[-1][0] > 250.0:
            if len(current) >= 2:
                runs.append(current)
            current = []
        current.append(onset)
    if len(current) >= 2:
        runs.append(current)

    streams, bursts = [], []
    for run in runs:
        flattened = [row for _, chord in run for row in chord]
        if len(run) >= 4:
            streams.extend(flattened)
        elif len(run) in (2, 3):
            bursts.extend(flattened)
    return streams, bursts


def target_vector(rows, radius):
    offsets = [float(r["offset_ms"]) for r in rows if not r.get("miss") and finite(r.get("offset_ms"))]
    misses = sum(bool(r.get("miss")) for r in rows)
    targets = {name: None for name in TARGETS}
    if offsets:
        targets["timing_abs_median_ms"] = float(np.median(np.abs(offsets)))
        targets["timing_offset_std_ms"] = float(np.std(offsets))
        targets["timing_bias_ms"] = float(np.mean(offsets))
        targets["early_ratio"] = sum(x < 0 for x in offsets)/len(offsets)
    targets["miss_rate"] = misses/max(len(rows),1)
    aim = [float(r["aim_error_px"])/radius for r in rows
           if not r.get("miss") and finite(r.get("aim_error_px"))]
    if aim:
        targets["aim_error_radius_ratio"] = float(np.median(aim))
    holds = [r for r in rows if r.get("type")=="hold"]
    releases = [r for r in holds if finite(r.get("release_offset_ms"))]
    if releases:
        targets["hold_release_abs_median_ms"] = float(np.median([abs(float(r["release_offset_ms"])) for r in releases]))
    if holds:
        targets["hold_release_miss_rate"] = sum(bool(r.get("release_miss")) for r in holds)/len(holds)

    stream_rows, burst_rows = classify_skill_patterns(rows)
    for prefix, pattern_rows in (("stream", stream_rows), ("burst", burst_rows)):
        pattern_offsets = [
            float(row["offset_ms"]) for row in pattern_rows
            if not row.get("miss") and finite(row.get("offset_ms"))
        ]
        if pattern_offsets:
            targets[f"{prefix}_timing_abs_median_ms"] = float(np.median(np.abs(pattern_offsets)))
            targets[f"{prefix}_timing_offset_std_ms"] = float(np.std(pattern_offsets))
            targets[f"{prefix}_timing_bias_ms"] = float(np.mean(pattern_offsets))
    return targets


def build_dataset(root):
    event_dir, match_dir, map_dir = (root/"processed"/x for x in ("events","matched","beatmaps"))
    samples, groups, counts = [], {}, {"matched_replays":0,"segments":0,"skipped":0}
    for match_path in sorted(match_dir.glob("*.json")):
        if match_path.name=="README.md":
            continue
        match=json.loads(match_path.read_text(encoding="utf-8"))
        rid=match.get("replay_id")
        mode=match.get("mode")
        if not is_valid_replay_id(rid, mode):
            counts["skipped"]+=1; continue
        event_path=event_dir/f"{rid}.json"
        map_path=map_dir/f"{match.get('beatmap_md5')}.json"
        if not event_path.is_file() or not map_path.is_file():
            counts["skipped"]+=1; continue
        event=json.loads(event_path.read_text(encoding="utf-8"))
        beatmap=json.loads(map_path.read_text(encoding="utf-8"))
        if event.get("replay_id")!=rid or event.get("mode")!=mode or mode not in ("standard","mania") or beatmap.get("mode")!=mode:
            counts["skipped"]+=1; continue
        rows=match.get("rows") or []
        objects=beatmap.get("objects") or []
        if not rows or not objects:
            counts["skipped"]+=1; continue
        frame_bins=bucket_frames(event)
        row_by_bin={}
        for row in rows:
            if finite(row.get("time")):
                row_by_bin.setdefault(int(float(row["time"])//8000),[]).append(row)
        max_time=max(float(o.get("time",0)) for o in objects)
        max_bin=int(max_time//8000)
        player_group=event.get("player_group")
        group=player_group if isinstance(player_group,str) and player_group else rid
        groups.setdefault(group,{"ids":[],"modes":{"standard":0,"mania":0}})
        groups[group]["ids"].append(rid); groups[group]["modes"][mode]+=1
        replay_samples=0
        for bucket in range(max_bin+1):
            start,end=bucket*8000,(bucket+1)*8000
            result=feature_vector(event,beatmap,objects,start,end,frame_bins.get(bucket,[]))
            if result is None:
                continue
            vec,radius,local=result
            local_rows=row_by_bin.get(bucket,[])
            if len(local_rows)<5:
                continue
            targets=target_vector(local_rows,radius)
            if not any(v is not None for v in targets.values()):
                continue
            samples.append({"replay_id":rid,"group":group,"mode":mode,"start_ms":start,"end_ms":end,
                            "features":vec,"targets":targets,"object_count":len(local)})
            replay_samples+=1
        if replay_samples:
            counts["matched_replays"]+=1
    used_groups={sample["group"] for sample in samples}
    groups={key:value for key,value in groups.items() if key in used_groups}
    counts["segments"]=len(samples)
    counts["standard_segments"]=sum(sample["mode"]=="standard" for sample in samples)
    counts["mania_segments"]=sum(sample["mode"]=="mania" for sample in samples)
    return samples,groups,counts


def ensure_independent_split_groups(samples, groups):
    """Keep known players disjoint even for small cohorts.

    Three distinct player groups are enough to reserve one group for each of
    train/validation/test. With 3–5 players the evaluation is low-confidence
    because validation/test contain very few independent players, but it is
    still more honest than splitting replays from the same player across sets.
    If any group is a replay-ID fallback (std_*/mania_*), player identity is
    incomplete and the function falls back to replay-disjoint grouping.
    """
    has_complete_player_groups = (
        len(groups) >= 3
        and all(not str(group).startswith(("std_", "mania_")) for group in groups)
    )
    if has_complete_player_groups:
        return samples, groups, True
    replay_groups = {}
    for sample in samples:
        mode_prefix = "std" if sample.get("mode") == "standard" else "mania"
        group = f"{mode_prefix}_{sample['replay_id']}"
        sample["group"] = group
        entry = replay_groups.setdefault(group, {"ids": [], "modes": {"standard": 0, "mania": 0}})
        if sample["replay_id"] not in entry["ids"]:
            entry["ids"].append(sample["replay_id"])
            entry["modes"][sample["mode"]] += 1
    return samples, replay_groups, False


def split_groups(samples,groups,seed):
    """Balance segment volume, mode and target-label coverage without player leakage."""
    rng=random.Random(seed)
    names=("train","validation","test")
    ratios={"train":0.70,"validation":0.15,"test":0.15}
    modes=("standard","mania")
    targets=tuple(TARGETS)
    dimensions=("groups","segments")+tuple(f"mode:{m}" for m in modes)+tuple(f"target:{t}" for t in targets)
    group_vectors={}
    group_sizes={}
    for group,data in groups.items():
        ids=set(data["ids"])
        selected=[s for s in samples if s["replay_id"] in ids]
        vector={key:0 for key in dimensions}
        vector["groups"]=1
        vector["segments"]=len(selected)
        for sample in selected:
            vector[f"mode:{sample['mode']}"]+=1
            for target,value in sample.get("targets",{}).items():
                if value is not None:
                    vector[f"target:{target}"]+=1
        group_vectors[group]=vector
        group_sizes[group]=len(selected)
    totals={key:sum(v[key] for v in group_vectors.values()) for key in dimensions}
    target_counts={key:sum(1 for v in group_vectors.values() if v[key]>0)
                   for key in dimensions if key.startswith("target:")}
    # A target present in fewer than three independent player groups cannot
    # be represented in all three splits; keep the limitation explicit.
    weights={}
    for key in dimensions:
        if key=="groups":
            # Keep validation/test representative in independent players, not just segments.
            # A handful of prolific players must not monopolize the held-out splits.
            weights[key]=2.0
        elif key=="segments":
            weights[key]=0.35
        elif key.startswith("mode:"):
            weights[key]=0.75
        else:
            groups_with_labels=target_counts[key]
            weights[key]=2.5 if groups_with_labels>=3 else 1.0
    best=None
    best_score=float("inf")
    entries=list(group_vectors)
    # Multiple deterministic restarts reduce sensitivity to player ordering.
    for attempt in range(96):
        order=entries[:]
        rng.shuffle(order)
        order.sort(key=lambda g:(
            sum(1.0/max(target_counts[k],1) for k in dimensions
                if k.startswith("target:") and group_vectors[g][k]>0),
            group_sizes[g]
        ),reverse=True)
        assigned={name:[] for name in names}
        current={name:{key:0 for key in dimensions} for name in names}
        # Reserve at least three independent groups per split whenever the
        # dataset has enough groups. A one-group seed is insufficient: after a
        # very large player lands in validation/test, the greedy optimizer can
        # send every remaining group to train.
        minimum_groups = min(3, len(order) // len(names))
        seed_groups = order[:minimum_groups * len(names)]
        for index, group in enumerate(seed_groups):
            name = names[index % len(names)]
            assigned[name].append(group)
            for key in dimensions:
                current[name][key] += group_vectors[group][key]

        for group in order[len(seed_groups):]:
            scores={}
            for name in names:
                score=0.0
                for key in dimensions:
                    expected=totals[key]*ratios[name]
                    proposed=current[name][key]+group_vectors[group][key]
                    score+=weights[key]*((proposed-expected)/max(expected,1.0))**2
                score+=0.15*((len(assigned[name])+1)-len(entries)*ratios[name])**2/max(len(entries)*ratios[name],1.0)
                scores[name]=score
            chosen=min(names,key=lambda n:(scores[n],rng.random()))
            assigned[chosen].append(group)
            for key in dimensions:
                current[chosen][key]+=group_vectors[group][key]
        # Penalize target heads absent from a split when enough independent
        # player groups exist to distribute them.
        score=0.0
        for name in names:
            for key in dimensions:
                expected=totals[key]*ratios[name]
                score+=weights[key]*((current[name][key]-expected)/max(expected,1.0))**2
            for key,count in target_counts.items():
                if count>=3 and current[name][key]==0:
                    score+=12.0
        if any(not assigned[name] for name in names):
            score+=1e6
        if score<best_score:
            best_score=score
            best=assigned
    by={name:[s for s in samples if s["group"] in set(best[name])] for name in names}
    player_disjoint=all(bool(g) and not g.startswith("std_") and not g.startswith("mania_") for g in groups)
    return by,player_disjoint


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def forward(x,p):
    h=np.tanh(x@p["w1"]+p["b1"])
    return h, h@p["w2"]+p["b2"]


def warm_start_parameters(previous, feature_mean, feature_scale, target_names, seed, hidden=32):
    """Warm-start an equal-width model or expand it while preserving its predictions."""
    rng=np.random.default_rng(seed)
    n=len(FEATURES); out=len(target_names)
    p={"w1":rng.normal(0,math.sqrt(2/(n+hidden)),(n,hidden)),
       "b1":np.zeros(hidden),
       "w2":rng.normal(0,math.sqrt(2/(hidden+out)),(hidden,out)),
       "b2":np.zeros(out)}
    if not previous:
        return p, False
    if previous.get("feature_names") != list(FEATURES):
        raise ValueError("Warm-start checkpoint feature schema differs from the current trainer.")
    old_targets=list(previous.get("target_names", []))
    old_norm=previous.get("normalization", {})
    old_mean=np.asarray(old_norm.get("feature_mean", []),dtype=float)
    old_scale=np.asarray(old_norm.get("feature_scale", []),dtype=float)
    old_weights={k:np.asarray(v,dtype=float) for k,v in previous.get("weights",{}).items()}
    if old_mean.shape!=(n,) or old_scale.shape!=(n,) or any(k not in old_weights for k in ("w1","b1","w2","b2")):
        raise ValueError("Warm-start checkpoint is missing compatible normalization or weights.")
    old_hidden=old_weights["w1"].shape[1] if old_weights["w1"].ndim==2 else 0
    if old_weights["w1"].shape!=(n,old_hidden) or old_weights["b1"].shape!=(old_hidden,):
        raise ValueError("Warm-start checkpoint hidden-layer weights are malformed.")
    if old_hidden>hidden:
        raise ValueError(f"Cannot shrink a {old_hidden}-unit checkpoint to {hidden} units; choose {old_hidden} or a larger architecture.")
    old_scale=np.where(old_scale<1e-8,1.0,old_scale)
    new_scale=np.where(np.asarray(feature_scale,dtype=float)<1e-8,1.0,np.asarray(feature_scale,dtype=float))
    # Copy old units into the expanded layer. New units start with zero output
    # weights, so any supported wider model initially reproduces the old model.
    p["w1"][:,:old_hidden]=(new_scale/old_scale)[:,None]*old_weights["w1"]
    p["b1"][:old_hidden]=old_weights["b1"]+((np.asarray(feature_mean)-old_mean)/old_scale)@old_weights["w1"]
    p["w2"][:]=0.0
    p["b2"][:]=0.0
    old_w2=old_weights["w2"]; old_b2=old_weights["b2"]
    # Checkpoints created while target eligibility changed can contain stale
    # target_names metadata or a partially written output head. Preserve every
    # head whose name and both weight/bias entries are present; initialize
    # newly eligible targets independently instead of aborting the whole run.
    if old_w2.ndim!=2 or old_w2.shape[0]!=old_hidden or old_b2.ndim!=1:
        raise ValueError("Warm-start checkpoint output weights are malformed.")
    effective_old_targets=old_targets
    if old_w2.shape[1]==len(TARGETS) and old_b2.shape[0]==len(TARGETS) and len(old_targets)!=len(TARGETS):
        # The active checkpoint may have stale target_names metadata while its
        # eight output columns still follow the trainer's canonical TARGETS order.
        effective_old_targets=list(TARGETS)
        print(
            "ПРЕДУПРЕЖДЕНИЕ: target_names checkpoint устарел; "
            "восстанавливаю порядок 8 выходов по канонической схеме TARGETS.",
            flush=True,
        )
    compatible_head_count=min(old_w2.shape[1],old_b2.shape[0],len(effective_old_targets))
    if compatible_head_count<=0:
        raise ValueError("Warm-start checkpoint has no compatible output heads.")
    if old_w2.shape[1]!=len(effective_old_targets) or old_b2.shape[0]!=len(effective_old_targets):
        print(
            "ПРЕДУПРЕЖДЕНИЕ: checkpoint содержит несовпадающие выходные головы "
            f"(names={len(effective_old_targets)}, weights={old_w2.shape[1]}, biases={old_b2.shape[0]}). "
            f"Сохраняю {compatible_head_count} совместимых голов.",
            flush=True,
        )
    old_index={name:i for i,name in enumerate(effective_old_targets[:compatible_head_count])}
    for j,name in enumerate(target_names):
        if name in old_index:
            k=old_index[name]
            p["w2"][:old_hidden,j]=old_w2[:,k]
            p["b2"][j]=old_b2[k]
        else:
            p["w2"][:,j]=rng.normal(0,math.sqrt(2/(hidden+out)),hidden)
    return p, True

def target_balanced_mse(prediction, targets, mask):
    """Average per-target MSE so frequent labels cannot drown out sparse heads."""
    counts=np.asarray(mask,dtype=float).sum(axis=0)
    valid=counts>0
    if not np.any(valid):
        return 0.0
    squared=((np.asarray(prediction)-np.asarray(targets))**2)*mask
    per_target=squared.sum(axis=0)/np.maximum(counts,1.0)
    return float(np.mean(per_target[valid]))


def train(x,y,mask,xv,yv,mv,epochs,seed,hidden=32,initial_params=None,patience=20,learning_rate=0.00025,on_epoch=None):
    """Train with equal per-target weighting and validation-safe checkpointing.

    The old global masked-MSE denominator made common targets dominate sparse
    heads. Each target now contributes its own mean error, then all labelled
    targets receive equal weight. Minibatch gradients are scaled to estimate
    that same full-dataset objective.
    """
    rng=np.random.default_rng(seed); n=x.shape[1]; out=y.shape[1]
    if initial_params is None:
        p={"w1":rng.normal(0,math.sqrt(2/(n+hidden)),(n,hidden)),"b1":np.zeros(hidden),
           "w2":rng.normal(0,math.sqrt(2/(hidden+out)),(hidden,out)),"b2":np.zeros(out)}
    else:
        p={k:np.asarray(v,dtype=float).copy() for k,v in initial_params.items()}
    train_counts=np.asarray(mask,dtype=float).sum(axis=0)
    active_count=max(int(np.count_nonzero(train_counts)),1)
    target_gradient_scale=len(x)/(np.maximum(train_counts,1.0)*active_count)
    _,initial_validation=forward(xv,p)
    best_loss=target_balanced_mse(initial_validation,yv,mv)
    best_epoch=0
    best={k:v.copy() for k,v in p.items()}
    epoch_history=[]
    stale=0
    adam_m={k:np.zeros_like(v) for k,v in p.items()}
    adam_v={k:np.zeros_like(v) for k,v in p.items()}
    step=0
    initial_learning_rate=float(learning_rate)
    min_learning_rate=initial_learning_rate*0.1
    batch_size=min(64,max(16,len(x)))
    for epoch in range(1,epochs+1):
        if patience <= 0:
            progress=(epoch-1)/max(epochs-1,1)
            learning_rate=min_learning_rate+0.5*(initial_learning_rate-min_learning_rate)*(1+math.cos(math.pi*progress))
        order=rng.permutation(len(x))
        for start in range(0,len(order),batch_size):
            ix=order[start:start+batch_size]
            h,z=forward(x[ix],p)
            err=(z-y[ix])*mask[ix]
            dz=2*err*(target_gradient_scale*len(x)/len(ix))[None,:]
            dh=(dz@p["w2"].T)*(1-h*h)
            grads={"w1":x[ix].T@dh,"b1":dh.sum(0),"w2":h.T@dz,"b2":dz.sum(0)}
            norm=math.sqrt(sum(float(np.sum(g*g)) for g in grads.values()))
            if norm>1.0:
                factor=1.0/norm
                grads={k:g*factor for k,g in grads.items()}
            step+=1
            for k in p:
                adam_m[k]=.9*adam_m[k]+.1*grads[k]
                adam_v[k]=.999*adam_v[k]+.001*(grads[k]**2)
                mh=adam_m[k]/(1-.9**step)
                vh=adam_v[k]/(1-.999**step)
                p[k]-=learning_rate*mh/(np.sqrt(vh)+1e-8)
                if k in ("w1","w2"):
                    p[k]*=(1.0-learning_rate*1e-4)
        _,zt=forward(x,p)
        train_loss=target_balanced_mse(zt,y,mask)
        _,zv=forward(xv,p)
        loss=target_balanced_mse(zv,yv,mv)
        epoch_record={"epoch":epoch,"train_loss":train_loss,"validation_loss":loss,
                      "learning_rate":learning_rate}
        epoch_history.append(epoch_record)
        if on_epoch is not None:
            on_epoch(epoch_record)
        if loss<best_loss-1e-8:
            best_loss=loss
            best_epoch=epoch
            stale=0
            best={k:v.copy() for k,v in p.items()}
        else:
            stale+=1
            if patience > 0 and stale in (max(3,patience//3), max(6,2*patience//3)):
                learning_rate=max(learning_rate*0.5,min_learning_rate)
            if patience > 0 and stale>=patience:
                break
    return best,best_epoch,best_loss,epoch_history


def assess_segment(measured, mode):
    """Describe objectively strong/weak indicators without inventing skill ratings."""
    rules = {
        "timing_abs_median_ms": (20.0, 40.0, "Точный тайминг", "Большая ошибка тайминга"),
        "timing_offset_std_ms": (20.0, 35.0, "Ровный тайминг", "Нестабильный тайминг"),
        "miss_rate": (0.01, 0.03, "Мало пропусков", "Повышенное число пропусков"),
        "stream_timing_abs_median_ms": (20.0, 40.0, "Точный тайминг на стримах", "Большая ошибка тайминга на стримах"),
        "stream_timing_offset_std_ms": (20.0, 35.0, "Ровный тайминг на стримах", "Нестабильный тайминг на стримах"),
        "burst_timing_abs_median_ms": (20.0, 40.0, "Точный тайминг на бурстах", "Большая ошибка тайминга на бурстах"),
        "burst_timing_offset_std_ms": (20.0, 35.0, "Ровный тайминг на бурстах", "Нестабильный тайминг на бурстах"),
    }
    if mode == "standard":
        rules["aim_error_radius_ratio"] = (0.20, 0.35, "Точное позиционирование", "Неточный контроль курсора")
    if mode == "mania":
        rules["hold_release_abs_median_ms"] = (30.0, 50.0, "Хороший контроль отпускания hold", "Неточное отпускание hold")
        rules["hold_release_miss_rate"] = (0.01, 0.05, "Стабильное отпускание hold", "Частые ошибки отпускания hold")
    strengths, weaknesses, mixed = [], [], []
    labels = {
        "timing_abs_median_ms": ("Точный тайминг", "Большая ошибка тайминга"),
        "timing_offset_std_ms": ("Ровный тайминг", "Нестабильный тайминг"),
        "miss_rate": ("Мало пропусков", "Повышенное число пропусков"),
        "aim_error_radius_ratio": ("Точное позиционирование", "Неточный контроль курсора"),
        "hold_release_abs_median_ms": ("Хороший контроль отпускания hold", "Неточное отпускание hold"),
        "hold_release_miss_rate": ("Стабильное отпускание hold", "Частые ошибки отпускания hold"),
        "stream_timing_abs_median_ms": ("Точный тайминг на стримах", "Большая ошибка тайминга на стримах"),
        "stream_timing_offset_std_ms": ("Ровный тайминг на стримах", "Нестабильный тайминг на стримах"),
        "burst_timing_abs_median_ms": ("Точный тайминг на бурстах", "Большая ошибка тайминга на бурстах"),
        "burst_timing_offset_std_ms": ("Ровный тайминг на бурстах", "Нестабильный тайминг на бурстах"),
    }
    for name,(good,weak,_,_) in rules.items():
        value=measured.get(name)
        if not finite(value): continue
        positive,negative=labels[name]
        if value <= good: strengths.append(positive)
        elif value >= weak: weaknesses.append(negative)
        else: mixed.append(name)
    return {"strengths":strengths,"weaknesses":weaknesses,
            "mixed_or_inconclusive":mixed,
            "basis":"Измерения этого участка; это не постоянная оценка навыка игрока."}


def active_target_names(model):
    """Return only output heads validated against the held-out baseline."""
    allowed=set(model.get("active_target_names", model.get("baseline_wins", [])) or [])
    return [name for name in TARGETS if name in allowed]


def predict_report(event, match, beatmap, model):
    if event.get("mode") != match.get("mode") or event.get("mode") != beatmap.get("mode"):
        raise ValueError("Replay, matched data and beatmap modes differ.")
    rows=match.get("rows") or []
    objects=beatmap.get("objects") or []
    mean=np.asarray(model["normalization"]["feature_mean"],dtype=float)
    scale=np.asarray(model["normalization"]["feature_scale"],dtype=float)
    weights={k:np.asarray(v,dtype=float) for k,v in model["weights"].items()}
    active=active_target_names(model)
    output=[]
    frame_bins=bucket_frames(event)
    for bucket in range(int(max(float(o.get("time",0)) for o in objects)//8000)+1):
        start,end=bucket*8000,(bucket+1)*8000
        result=feature_vector(event,beatmap,objects,start,end,frame_bins.get(bucket,[]))
        local_rows=[r for r in rows if finite(r.get("time")) and start<=float(r["time"])<end]
        if result is None or len(local_rows)<5:
            continue
        vector,radius,_=result
        estimates={}
        head_models=model.get("head_models") or {}
        if head_models:
            for name in active:
                if name not in head_models: continue
                if event.get("mode")=="standard" and name.startswith("hold_release_"): continue
                if event.get("mode")=="mania" and name=="aim_error_radius_ratio": continue
                head=head_models[name]
                hm=np.asarray(head["normalization"]["feature_mean"],dtype=float)
                hs=np.asarray(head["normalization"]["feature_scale"],dtype=float)
                hw={k:np.asarray(v,dtype=float) for k,v in head["weights"].items()}
                _,hz=forward(((np.asarray(vector)-hm)/hs)[None,:],hw)
                lo,hi=model["target_ranges"][name]
                estimates[name]=round(float(np.clip(hz[0,0],0,1))*(hi-lo)+lo,3)
        else:
            h,z=forward(((np.asarray(vector)-mean)/scale)[None,:],weights)
            for j,name in enumerate(TARGETS):
                if name not in active: continue
                if event.get("mode")=="standard" and name.startswith("hold_release_"): continue
                if event.get("mode")=="mania" and name=="aim_error_radius_ratio": continue
                lo,hi=model["target_ranges"][name]
                estimates[name]=round(float(np.clip(z[0,j],0,1))*(hi-lo)+lo,3)
        measured=target_vector(local_rows,radius)
        advice=[]
        bias=measured.get("timing_bias_ms")
        spread=measured.get("timing_offset_std_ms")
        miss=measured.get("miss_rate")
        aim=measured.get("aim_error_radius_ratio")
        if bias is not None and abs(bias)>=15:
            advice.append("Поздние нажатия" if bias>0 else "Ранние нажатия")
        if spread is not None and spread>=30:
            advice.append("Проверь равномерность тайминга внутри этого участка")
        if miss is not None and miss>=.03:
            advice.append("Разбери пропуски отдельно: сравни плотность и ритмический рисунок проблемных нот")
        if aim is not None and aim>=.35:
            advice.append("Проверь точность позиционирования курсора относительно радиуса объектов")
        release=measured.get("hold_release_abs_median_ms")
        if release is not None and release>=35:
            advice.append("Проверь отпускание hold-нот и удержание до конца")
        stream_spread=measured.get("stream_timing_offset_std_ms")
        if stream_spread is not None and stream_spread>=35:
            advice.append("На стримах тайминг менее ровный: сравни начало, середину и конец быстрых серий")
        stream_bias=measured.get("stream_timing_bias_ms")
        if stream_bias is not None and abs(stream_bias)>=15:
            advice.append("На стримах есть постоянное смещение: " + ("поздние" if stream_bias>0 else "ранние") + " нажатия")
        burst_spread=measured.get("burst_timing_offset_std_ms")
        if burst_spread is not None and burst_spread>=35:
            advice.append("На коротких бурстах разброс тайминга выше: проверь первые и последние ноты серии")
        burst_bias=measured.get("burst_timing_bias_ms")
        if burst_bias is not None and abs(burst_bias)>=15:
            advice.append("На бурстах есть постоянное смещение: " + ("поздние" if burst_bias>0 else "ранние") + " нажатия")
        output.append({"segment_ms":[start,end],"objects":len(local_rows),
                       "model_estimates":estimates,"measured_replay_evidence":measured,
                       "assessment":assess_segment(measured,event.get("mode")),
                       "recommendations":advice})
    if not output:
        raise ValueError("No sufficiently populated diagnostic segments in this replay.")
    return {"replay_id":event.get("replay_id"),"mode":event.get("mode"),
            "model":model.get("model_name"),"model_version":model.get("model_version"),
            "segments":output,
            "note":"Model estimates are predictions of measurable outcomes, not calibrated player-skill scores. Strengths and weaknesses are objective segment-level indicators; recommendations are grounded in the measured values for this replay."}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predict-event-file",type=Path)
    ap.add_argument("--predict-matched-file",type=Path)
    ap.add_argument("--predict-beatmap-file",type=Path)
    ap.add_argument("--model",type=Path,default=Path("models/replay-diagnostic-model.json"))
    ap.add_argument("--data-root",type=Path,default=Path("."))
    ap.add_argument("--output",type=Path,default=Path("models/replay-diagnostic-model.json"))
    ap.add_argument("--segments-output",type=Path,default=Path("processed/diagnostic_segments.jsonl"))
    ap.add_argument("--epochs",type=int,default=200)
    ap.add_argument("--hidden",type=int,default=64,help="Hidden-layer width (16–512); larger widths expand a checkpoint while preserving its learned function.")
    ap.add_argument("--patience",type=int,default=20,help="Stop after this many epochs without validation improvement; 0 disables early stopping.")
    ap.add_argument("--learning-rate",type=float,default=0.00025,help="Initial Adam learning rate; reduced automatically on validation plateau.")
    ap.add_argument("--telemetry-log",type=Path,default=None,help="Append live epoch events to a local JSONL file.")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--trials",type=int,default=5)
    ap.add_argument("--init-model",type=Path,default=None,
                    help="Previous training checkpoint to continue from.")
    args=ap.parse_args()
    if not 16 <= args.hidden <= 512:
        raise ValueError("Hidden-layer width must be an integer from 16 to 512.")
    if not math.isfinite(args.learning_rate) or not 0.00001<=args.learning_rate<=0.005:
        raise ValueError("Learning rate must be between 0.00001 and 0.005.")
    if args.predict_event_file or args.predict_matched_file or args.predict_beatmap_file:
        if not (args.predict_event_file and args.predict_matched_file and args.predict_beatmap_file):
            raise ValueError("Prediction requires event, matched and beatmap files.")
        model_path=args.model
        model_path=model_path if model_path.is_absolute() else Path.cwd()/model_path
        model=json.loads(model_path.read_text(encoding="utf-8"))
        event=json.loads(args.predict_event_file.read_text(encoding="utf-8"))
        match=json.loads(args.predict_matched_file.read_text(encoding="utf-8"))
        beatmap=json.loads(args.predict_beatmap_file.read_text(encoding="utf-8"))
        print(json.dumps(predict_report(event,match,beatmap,model),ensure_ascii=False,indent=2))
        return
    root=args.data_root.resolve()
    samples,groups,counts=build_dataset(root)
    original_player_group_count=len(groups)
    samples,groups,player_grouping=ensure_independent_split_groups(samples,groups)
    if len(samples)<60 or len(groups)<3:
        raise ValueError(f"Insufficient data even after split fallback: {counts}, groups={len(groups)}; at least 3 independent groups are required.")
    if not player_grouping:
        print(f"ПРЕДУПРЕЖДЕНИЕ: найдено только {original_player_group_count} групп игроков; использую разделение по реплеям. Между выборками могут встречаться разные реплеи одного игрока.", flush=True)
    splits,player_disjoint=split_groups(samples,groups,args.seed)
    if any(len(splits[n])<8 for n in ("train","validation","test")):
        raise ValueError(f"Split segment counts: { {name: len(rows) for name, rows in splits.items()} }; player_disjoint={player_disjoint}.")
    names=list(FEATURES); all_target_names=list(TARGETS)
    xraw={n:np.asarray([s["features"] for s in splits[n]],dtype=float) for n in splits}
    yraw={n:np.zeros((len(splits[n]),len(all_target_names))) for n in splits}
    masks={n:np.zeros_like(yraw[n]) for n in splits}
    for n in splits:
        for i,s in enumerate(splits[n]):
            for j,t in enumerate(all_target_names):
                value=s["targets"].get(t)
                if value is not None:
                    lo,hi=RANGES[t]; yraw[n][i,j]=np.clip((float(value)-lo)/(hi-lo),0,1); masks[n][i,j]=1
    eligible=[]; skipped_targets={}
    for j,t in enumerate(all_target_names):
        ct={n:int(masks[n][:,j].sum()) for n in splits}
        minimum_train, minimum_validation, minimum_test = target_minimums(t)
        if (ct["train"]>=minimum_train and ct["validation"]>=minimum_validation
                and ct["test"]>=minimum_test):
            eligible.append(j)
        else:
            skipped_targets[t]={"counts":ct,"required":{"train":minimum_train,
                "validation":minimum_validation,"test":minimum_test}}
    if not eligible:
        raise ValueError(f"No target has enough labels across train/validation/test splits: {skipped_targets}")
    target_names=[all_target_names[j] for j in eligible]
    yraw={n:values[:,eligible] for n,values in yraw.items()}
    masks={n:values[:,eligible] for n,values in masks.items()}
    med=np.median(xraw["train"],axis=0); mean=xraw["train"].mean(0); scale=xraw["train"].std(0); scale[scale<1e-8]=1
    x={n:(xraw[n]-mean)/scale for n in splits}
    y={n:yraw[n] for n in splits}
    previous_model=None
    init_path=args.init_model
    if init_path is not None:
        init_path=init_path if init_path.is_absolute() else root/init_path
        if init_path.is_file():
            previous_model=json.loads(init_path.read_text(encoding="utf-8"))
            if previous_model.get("model_type")!="objective_replay_outcome_evaluator":
                raise ValueError("Warm-start file is not a compatible replay evaluator.")
            saved_hidden=int((previous_model.get("architecture") or {}).get("hidden") or 0)
            if not saved_hidden:
                saved_hidden=len((previous_model.get("weights") or {}).get("b1") or [])
            if not 16 <= saved_hidden <= 512:
                raise ValueError(f"Cannot determine checkpoint architecture safely (hidden={saved_hidden}); supported checkpoint widths are 16–512.")
            if args.hidden < saved_hidden:
                print(f"АРХИТЕКТУРА: запрос {args.hidden}, чекпоинт {saved_hidden}. Автоматически сохраняю {saved_hidden} нейронов.",flush=True)
                args.hidden=saved_hidden
    initial_params,warm_started=warm_start_parameters(
        previous_model,mean,scale,target_names,args.seed,hidden=args.hidden
    )
    telemetry_path=args.telemetry_log or (Path(os.environ["TELEMETRY_LOG"]) if os.environ.get("TELEMETRY_LOG") else None)
    run_id=os.environ.get("LOCAL_TRAINING_RUN_ID") or os.environ.get("GITHUB_RUN_ID","")
    run_attempt=int(os.environ.get("LOCAL_TRAINING_RUN_ATTEMPT",os.environ.get("GITHUB_RUN_ATTEMPT","1")))
    def emit_live(event, **values):
        if telemetry_path is None:
            return
        cycle_value=os.environ.get("TRAINING_CYCLE","")
        timestamp=datetime.now(timezone.utc).isoformat()
        record={"event":event,"run_id":run_id,"run_attempt":run_attempt,
                "run_url":(os.environ.get("GITHUB_SERVER_URL","https://github.com")+"/"+
                    os.environ.get("GITHUB_REPOSITORY","")+"/actions/runs/"+run_id) if os.environ.get("GITHUB_RUN_ID") else None,
                "cycle":int(cycle_value) if cycle_value.isdigit() else None,
                "timestamp":timestamp,
                **({"started_at":timestamp} if event=="started" else {}),
                **({"finished_at":timestamp} if event in ("completed","failed") else {}),
                **values}
        telemetry_path.parent.mkdir(parents=True,exist_ok=True)
        with telemetry_path.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
            stream.flush()
    # Publish measurable dataset/model facts with the live telemetry.
    raw_replay_counts = {
        mode: sum(1 for _ in folder.glob("*.osr")) if folder.exists() else 0
        for mode, folder in (("standard", root / "replays" / "standard"),
                             ("mania", root / "replays" / "mania"))
    }
    raw_replay_files = sum(raw_replay_counts.values())
    event_files = list((root / "processed" / "events").glob("*.json"))
    extracted_event_counts = {
        mode: sum(1 for path in event_files if path.stem.startswith(prefix))
        for mode, prefix in (("standard", "std_"), ("mania", "mania_"))
    }
    extracted_events = len(event_files)
    split_summary = {
        name: {
            "replays": len({sample["replay_id"] for sample in rows}),
            "segments": len(rows),
            "player_groups": len({sample["group"] for sample in rows}),
        } for name, rows in splits.items()
    }
    label_coverage = {
        target: {
            name: int(sum(1 for sample in splits[name] if sample["targets"].get(target) is not None))
            for name in splits
        } for target in all_target_names
    }
    encoder_summary = {}
    encoder_path = root / "models" / "replay-encoder.json"
    if encoder_path.exists():
        try:
            encoder_payload = json.loads(encoder_path.read_text(encoding="utf-8"))
            encoder_training = encoder_payload.get("training", {})
            encoder_summary = {
                "model_name": encoder_payload.get("model_name"),
                "validation_reconstruction_mse": encoder_training.get("validation_reconstruction_mse"),
                "validation_mean_baseline_mse": encoder_training.get("validation_mean_baseline_mse"),
                "beats_validation_baseline": encoder_training.get("beats_validation_baseline"),
                "train_replays": len(encoder_training.get("train_replays", [])),
                "validation_replays": len(encoder_training.get("validation_replays", [])),
                "best_epoch": encoder_training.get("best_epoch"),
                "epochs": encoder_training.get("epochs"),
            }
        except (OSError, ValueError, TypeError):
            encoder_summary = {"available": False}
    emit_live("started",total_epochs=args.epochs,trials=args.trials,initial_learning_rate=args.learning_rate,
              replay_count=counts.get("matched_replays",0),segment_count=counts.get("segments",0),
              warm_started=warm_started,player_disjoint=player_disjoint,
              raw_replay_files=raw_replay_files,raw_replay_counts=raw_replay_counts,
              extracted_event_files=extracted_events,extracted_event_counts=extracted_event_counts,
              dataset_counts=counts,split_summary=split_summary,
              player_group_count=len(groups),feature_count=len(FEATURES),
              target_candidate_count=len(all_target_names),target_label_coverage=label_coverage,
              skipped_targets=skipped_targets,encoder=encoder_summary,
              architecture={"type":"MLP","input":len(FEATURES),"hidden":args.hidden,
                            "output":len(target_names),"activation":"tanh","output_activation":"linear"})
    # Compare candidates against the exact warm-start weights on this validation split.
    _, initial_validation_prediction = forward(x["validation"], initial_params)
    initial_validation_loss = target_balanced_mse(
        initial_validation_prediction, y["validation"], masks["validation"]
    )
    trials=[]
    for trial in range(args.trials):
        trial_seed=args.seed+trial
        trial_params,trial_epoch,trial_loss,trial_history=train(
            x["train"],y["train"],masks["train"],
            x["validation"],y["validation"],masks["validation"],
            args.epochs,trial_seed,hidden=args.hidden,initial_params=initial_params,patience=args.patience,learning_rate=args.learning_rate,
            on_epoch=lambda record, trial_index=trial+1: emit_live("epoch",trial=trial_index,
                epoch=record["epoch"],total_epochs=args.epochs,train_loss=record["train_loss"],
                validation_loss=record["validation_loss"],learning_rate=record["learning_rate"])
        )
        trials.append((trial_loss,trial_seed,trial_params,trial_epoch,trial_history))
    val_loss,selected_seed,params,epoch,epoch_history=min(trials,key=lambda item:item[0])
    validation_improvement = initial_validation_loss - float(val_loss)
    validation_improved = bool(epoch > 0 and validation_improvement > 1e-8)
    delta_arrays = [np.asarray(params[k],dtype=float)-np.asarray(initial_params[k],dtype=float) for k in params]
    weight_delta_l2 = float(math.sqrt(sum(float(np.sum(delta*delta)) for delta in delta_arrays)))
    weight_delta_max = float(max((float(np.max(np.abs(delta))) for delta in delta_arrays),default=0.0))
    # Select heads using validation only. The test split remains untouched
    # until the independent promotion quality gate evaluates the candidate.
    _,val_pred=forward(x["validation"],params)
    _,pred=forward(x["test"],params)
    report={}; validation_report={}; active=[]
    for j,t in enumerate(target_names):
        val_mask=masks["validation"][:,j]>0
        val_actual=y["validation"][val_mask,j]
        val_estimate=np.clip(val_pred[val_mask,j],0,1)
        train_values=y["train"][masks["train"][:,j]>0,j]
        val_baseline=np.full(len(val_actual),float(np.median(train_values)))
        lo,hi=RANGES[t]
        val_mae=float(np.mean(np.abs(val_estimate-val_actual)))*(hi-lo)
        val_base=float(np.mean(np.abs(val_baseline-val_actual)))*(hi-lo)
        validation_report[t]={"segments":int(val_mask.sum()),"mae":round(val_mae,4),
                              "baseline_mae":round(val_base,4),"beats_baseline":val_mae<val_base}
        if val_mae < val_base:
            active.append(t)
        mask=masks["test"][:,j]>0
        actual=y["test"][mask,j]
        estimate=np.clip(pred[mask,j],0,1)
        baseline=np.full(len(actual),float(np.median(train_values)))
        mae=float(np.mean(np.abs(estimate-actual)))*(hi-lo)
        base=float(np.mean(np.abs(baseline-actual)))*(hi-lo)
        report[t]={"test_segments":int(mask.sum()),"mae":round(mae,4),
                   "baseline_mae":round(base,4),"beats_baseline":mae<base}
    print(json.dumps({"diagnostic_dataset":counts,"groups":len(groups),"player_disjoint":player_disjoint,"skipped_targets":skipped_targets,"target_label_groups":{t:sum(1 for g in groups if any(s["group"]==g and s["targets"].get(t) is not None for s in samples)) for t in all_target_names},"splits":{n:{"segments":len(splits[n]),"replays":len({s["replay_id"] for s in splits[n]})} for n in splits},"target_metrics":report},ensure_ascii=False,indent=2))
    # Always export the training result, even when validation rejects every head.
    # The quality gate will preserve the incumbent and reject promotion; this keeps
    # the run auditable without exposing unvalidated predictions at inference time.
    output=args.output if args.output.is_absolute() else root/args.output
    output.parent.mkdir(parents=True,exist_ok=True)
    payload={
      "model_name":"Replay Lab replay outcome evaluator","model_version":"0.3.0",
      "model_type":"objective_replay_outcome_evaluator","model_stage":"continued_training" if warm_started else "first_trainable_evaluator","trained":True,
      "feature_names":names,"target_names":list(target_names),"active_target_names":active,"target_ranges":RANGES,
      "baseline_wins":active,
      "architecture":{"hidden":args.hidden,"activation":"tanh","output":"linear"},
      "normalization":{"feature_mean":mean.tolist(),"feature_scale":scale.tolist()},
      "weights":{k:v.tolist() for k,v in params.items()},
      "training":{"seed":selected_seed,"trials":args.trials,"hidden_units":args.hidden,"best_epoch":epoch,"validation_loss":val_loss,
        "initial_validation_loss":initial_validation_loss,"validation_improvement":validation_improvement,
        "loss_strategy":"equal_weight_per_target_masked_mse",
        "train_target_label_counts":{name:int(masks["train"][:,j].sum()) for j,name in enumerate(target_names)},
        "validation_improved":validation_improved,"weight_delta_l2":weight_delta_l2,"weight_delta_max":weight_delta_max,
        "epoch_history":epoch_history,"warm_started":warm_started,"initial_checkpoint":str(init_path) if warm_started else None,
        "segment_counts":{n:len(splits[n]) for n in splits},
        "replay_counts":{n:len({s["replay_id"] for s in splits[n]}) for n in splits},
        "player_group_counts":{n:len({s["group"] for s in splits[n]}) for n in splits},
        "player_disjoint":player_disjoint,"validation_head_selection":validation_report,"objective_test_metrics":report,
        "limitations":["Training continues from the previous checkpoint when one is available; otherwise weights are initialized from scratch.","The historical champion comparison is scheduled after five continued training cycles.",
          "Targets are measured replay outcomes, not expert skill ratings.",
          "Recommendations must distinguish measured evidence from model estimates.",
          "Player-disjoint evaluation requires a stable player_group; legacy replays without one are isolated by replay ID.",
          "A single replay is not a permanent player-skill rating."]}}
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    seg=args.segments_output if args.segments_output.is_absolute() else root/args.segments_output
    seg.parent.mkdir(parents=True,exist_ok=True)
    with seg.open("w",encoding="utf-8") as f:
        for s in samples: f.write(json.dumps({k:v for k,v in s.items() if k!="group"},ensure_ascii=False)+"\n")
    parameter_count = int(sum(np.asarray(value).size for value in params.values()))
    emit_live("completed",trial=args.trials,epoch=len(epoch_history),total_epochs=args.epochs,
              best_epoch=epoch,validation_loss=val_loss,replay_count=counts.get("matched_replays",0),
              segment_count=counts.get("segments",0),warm_started=warm_started,
              player_disjoint=player_disjoint,metrics=report,
              validation_metrics=validation_report,active_target_names=active,
              parameter_count=parameter_count,selected_seed=selected_seed,
              initial_validation_loss=initial_validation_loss,validation_improvement=validation_improvement,
              validation_improved=validation_improved,weight_delta_l2=weight_delta_l2,
              weight_delta_max=weight_delta_max,status="candidate_ready")
    print(json.dumps({"output":str(output),"segments_output":str(seg),"dataset":counts,
      "groups":len(groups),"player_disjoint":player_disjoint,
      "splits":{n:{"segments":len(splits[n]),"replays":len({s["replay_id"] for s in splits[n]})} for n in splits},
      "best_epoch":epoch,"selected_seed":selected_seed,"trials":args.trials,"active_targets":active,"test_metrics":report},ensure_ascii=False,indent=2))


if __name__=="__main__":
    try: main()
    except (OSError,ValueError,json.JSONDecodeError) as exc:
        import traceback
        print(f"DIAGNOSTIC TRAINING STOPPED: {type(exc).__name__}: {exc}",file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(2)