from __future__ import annotations

import lzma
import math
import statistics
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from heuristic_tagger import annotate_incidents
from evidence_types import hit_radius_px


def _read_uleb128(data: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[offset]
        offset += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
        if shift > 63:
            break
    return result, offset


def _read_osu_string(data: bytes, offset: int) -> tuple[str, int]:
    if offset >= len(data):
        return "", offset
    flag = data[offset]
    offset += 1
    if flag == 0x00:
        return "", offset
    if flag != 0x0B:
        return "", offset
    length, offset = _read_uleb128(data, offset)
    s = data[offset:offset + length].decode("utf-8", errors="ignore")
    return s, offset + length


@dataclass
class ReplayFrame:
    t: int
    x: float
    y: float
    keys: int


def parse_osr(osr_path: Path) -> dict[str, Any]:
    data = Path(osr_path).read_bytes()
    off = 0
    mode = data[off]; off += 1
    version = struct.unpack_from('<I', data, off)[0]; off += 4
    beatmap_md5, off = _read_osu_string(data, off)
    player, off = _read_osu_string(data, off)
    replay_md5, off = _read_osu_string(data, off)
    count_300, count_100, count_50, count_geki, count_katu, count_miss = struct.unpack_from('<hhhhhh', data, off); off += 12
    score = struct.unpack_from('<i', data, off)[0]; off += 4
    max_combo = struct.unpack_from('<h', data, off)[0]; off += 2
    perfect = data[off]; off += 1
    mods = struct.unpack_from('<i', data, off)[0]; off += 4
    life_bar, off = _read_osu_string(data, off)
    timestamp = struct.unpack_from('<q', data, off)[0]; off += 8
    replay_len = struct.unpack_from('<i', data, off)[0]; off += 4
    compressed = data[off:off + replay_len]
    frames: list[ReplayFrame] = []
    if replay_len > 0 and compressed:
        try:
            raw = lzma.decompress(compressed).decode('utf-8', errors='ignore')
        except Exception:
            raw = ''
        t = 0
        for part in raw.split(','):
            part = part.strip()
            if not part:
                continue
            pieces = part.split('|')
            if len(pieces) < 4:
                continue
            try:
                dt = int(float(pieces[0]))
                x = float(pieces[1]); y = float(pieces[2]); keys = int(float(pieces[3]))
            except Exception:
                continue
            if dt == -12345:
                # seed frame
                frames.append(ReplayFrame(t=t, x=x, y=y, keys=keys))
                continue
            t += dt
            frames.append(ReplayFrame(t=t, x=x, y=y, keys=keys))
    return {
        'mode': int(mode), 'version': version, 'beatmap_md5': beatmap_md5,
        'mods': int(mods), 'count_300': int(count_300), 'count_100': int(count_100),
        'count_50': int(count_50), 'count_geki': int(count_geki), 'count_katu': int(count_katu),
        'count_miss': int(count_miss), 'score': int(score), 'max_combo': int(max_combo),
        'frames': frames,
    }


def parse_osu(osu_path: Path) -> dict[str, Any]:
    text = Path(osu_path).read_text(encoding='utf-8', errors='ignore')
    section = None
    general: dict[str, str] = {}
    difficulty: dict[str, str] = {}
    timing: list[dict[str, float]] = []
    hitobjects: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('//'):
            continue
        if line.startswith('[') and line.endswith(']'):
            section = line.lower()
            continue
        if section in ('[general]', '[difficulty]', '[metadata]') and ':' in line:
            k, v = line.split(':', 1)
            key = k.strip().lower()
            val = v.strip()
            if section == '[difficulty]':
                difficulty[key] = val
            else:
                general[key] = val
        elif section == '[timingpoints]':
            parts = line.split(',')
            if len(parts) >= 2:
                try:
                    time_ms = float(parts[0]); beat_len = float(parts[1])
                    uninherited = int(parts[6]) if len(parts) > 6 else 1
                    timing.append({'time': time_ms, 'beat_length': beat_len, 'uninherited': uninherited})
                except Exception:
                    pass
        elif section == '[hitobjects]':
            parts = line.split(',')
            if len(parts) < 5:
                continue
            try:
                x = int(float(parts[0])); y = int(float(parts[1])); t = int(float(parts[2]))
                obj_type = int(parts[3])
            except Exception:
                continue
            obj: dict[str, Any] = {'x': x, 'y': y, 'time': t, 'type': obj_type}
            if obj_type & 2:  # slider
                try:
                    obj['slides'] = int(parts[6]) if len(parts) > 6 else 1
                    obj['length'] = float(parts[7]) if len(parts) > 7 else 0.0
                except Exception:
                    pass
            if obj_type & 8:  # spinner
                try:
                    obj['end_time'] = int(float(parts[5]))
                except Exception:
                    pass
            if obj_type & 128:  # mania hold
                try:
                    end_part = parts[5].split(':', 1)[0]
                    obj['end_time'] = int(float(end_part))
                except Exception:
                    pass
            hitobjects.append(obj)
    beat_len = None
    for tp in timing:
        if tp.get('uninherited', 1) == 1 and float(tp.get('beat_length', 0)) > 0:
            beat_len = float(tp['beat_length'])
            break
    bpm = round(60000.0 / beat_len, 3) if beat_len else None
    return {
        'general': general, 'difficulty': difficulty, 'timing_points': timing,
        'hitobjects': hitobjects, 'bpm': bpm,
        'mode': int(float(general.get('mode', '0') or 0)),
        'cs': float(difficulty.get('circlesize', 5) or 5),
        'od': float(difficulty.get('overalldifficulty', 5) or 5),
        'ar': float(difficulty.get('approachrate', difficulty.get('overalldifficulty', 5)) or 5),
    }


def _od_windows_std(od: float, mods: int) -> dict[str, float]:
    w300 = 80 - 6 * od
    w100 = 140 - 8 * od
    w50 = 200 - 10 * od
    if mods & 64 or mods & 512:  # DT/NC
        w300 /= 1.5; w100 /= 1.5; w50 /= 1.5
    elif mods & 256:  # HT
        w300 /= 0.75; w100 /= 0.75; w50 /= 0.75
    return {'300': max(0.0, w300), '100': max(0.0, w100), '50': max(0.0, w50)}


def _od_windows_mania(od: float, mods: int) -> dict[str, float]:
    # osu!mania judgement windows (approx ScoreV1)
    w300 = 64 - 3 * od
    w200 = 97 - 3 * od
    w100 = 127 - 3 * od
    w50 = 151 - 3 * od
    wmiss = 188 - 3 * od
    scale = 1.5 if (mods & 64 or mods & 512) else (0.75 if mods & 256 else 1.0)
    return {k: max(0.0, v / scale) for k, v in {'300': w300, '200': w200, '100': w100, '50': w50, 'miss': wmiss}.items()}


def _frame_at(frames: list[ReplayFrame], time_ms: int) -> ReplayFrame | None:
    if not frames:
        return None
    lo, hi = 0, len(frames) - 1
    ans = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if frames[mid].t <= time_ms:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return frames[ans]


def _key_presses(frames: list[ReplayFrame]) -> list[tuple[int, int]]:
    presses: list[tuple[int, int]] = []
    prev = 0
    for f in frames:
        now = int(f.keys)
        new = now & (~prev)
        if new:
            presses.append((int(f.t), new))
        prev = now
    return presses


def _scope_notes(notes: list[dict[str, Any]], window: tuple[float, float] | None) -> tuple[list[dict[str, Any]], bool]:
    """Keep only notes inside the requested fragment; fall back if too few notes."""
    if not window:
        return notes, False
    start_ms, end_ms = window
    scoped = [o for o in notes if start_ms <= float(o.get('time', 0)) <= end_ms]
    if len(scoped) < 6:
        return notes, False
    return scoped, True


def _std_analyze(osu: dict[str, Any], osr: dict[str, Any], window: tuple[float, float] | None = None) -> dict[str, Any]:
    mods = int(osr.get('mods') or 0)
    od = float(osu.get('od', 5))
    cs = float(osu.get('cs', 5))
    windows = _od_windows_std(od, mods)
    radius = hit_radius_px(cs) or (54.4 - 4.48 * cs)
    all_notes = [o for o in osu.get('hitobjects', []) if not (int(o.get('type', 0)) & 8)]
    all_notes.sort(key=lambda x: int(x['time']))
    notes, window_applied = _scope_notes(all_notes, window)
    frames: list[ReplayFrame] = osr.get('frames') or []
    presses = [(t, k) for t, k in _key_presses(frames) if k & (1 | 2 | 4 | 8 | 16 | 32)]

    offsets: list[float] = []
    snap_errors: list[float] = []
    used_press: set[int] = set()
    incidents: list[dict[str, Any]] = []
    k1 = 0
    k2 = 0
    overs = 0
    unders = 0
    aim_total = 0

    for note in notes:
        nt = int(note['time'])
        nx = float(note['x']); ny = float(note['y'])
        best_i = None
        best_off = None
        for i, (pt, keys) in enumerate(presses):
            if i in used_press:
                continue
            off = pt - nt
            if off < -windows['50'] - 20:
                continue
            if off > windows['50'] + 20:
                break
            if best_off is None or abs(off) < abs(best_off):
                best_off = off
                best_i = i
        if best_i is None:
            fr = _frame_at(frames, nt)
            dist = math.hypot((fr.x if fr else 0.0) - nx, (fr.y if fr else 0.0) - ny) if fr else None
            incidents.append({
                'time_ms': nt,
                'object_type': 'slider' if int(note.get('type', 0)) & 2 else 'circle',
                'judgement': 'miss',
                'offset_ms': None,
                'cursor_distance_px': round(dist, 2) if dist is not None else None,
                'hit_radius_px': round(radius, 2),
            })
            continue
        used_press.add(best_i)
        pt, keys = presses[best_i]
        off = float(pt - nt)
        offsets.append(off)
        if keys & (1 | 4):
            k1 += 1
        if keys & (2 | 8 | 16 | 32):
            k2 += 1
        fr = _frame_at(frames, pt)
        dist = math.hypot(fr.x - nx, fr.y - ny) if fr else 0.0
        snap_errors.append(dist)
        aim_total += 1
        fr_before = _frame_at(frames, pt - 100)
        aoff = abs(off)
        if aoff <= windows['300']:
            judgement = '300'
        elif aoff <= windows['100']:
            judgement = '100'
        else:
            judgement = '50'
        passed_target = False
        toward = None
        dot = None
        if fr_before and fr:
            d_before = math.hypot(fr_before.x - nx, fr_before.y - ny)
            d_after = dist
            moved_toward = d_after < d_before - 2
            passed_target = d_after > radius and d_before < d_after - 2
            toward = moved_toward
            dot = (nx - fr_before.x) * (fr.x - fr_before.x) + (ny - fr_before.y) * (fr.y - fr_before.y)
            if passed_target:
                overs += 1
            elif d_after > radius and moved_toward:
                unders += 1
        if judgement in ('50', '100') or dist > radius:
            incidents.append({
                'time_ms': nt,
                'object_type': 'slider' if int(note.get('type', 0)) & 2 else 'circle',
                'judgement': judgement,
                'offset_ms': round(off, 2),
                'cursor_distance_px': round(dist, 2),
                'hit_radius_px': round(radius, 2),
                'cursor_toward_target': toward,
                'cursor_to_target_dot': round(dot, 2) if dot is not None else None,
                'cursor_passed_target': passed_target,
            })

    mean_off = statistics.fmean(offsets) if offsets else None
    std_off = statistics.pstdev(offsets) if len(offsets) > 1 else (0.0 if offsets else None)
    ur = (std_off * 10) if std_off is not None else None

    stamina_slope = None
    if len(offsets) >= 12:
        xs = list(range(len(offsets)))
        mx = statistics.fmean(xs); my = statistics.fmean(offsets)
        denom = sum((x - mx) ** 2 for x in xs) or 1.0
        stamina_slope = sum((x - mx) * (y - my) for x, y in zip(xs, offsets)) / denom

    scoped_frames = (
        [f for f in frames if window[0] - 400 <= f.t <= window[1] + 400]
        if window_applied else frames
    )
    speeds: list[float] = []
    for a, b in zip(scoped_frames, scoped_frames[1:]):
        dt = (b.t - a.t) / 1000.0
        if dt > 0:
            speeds.append(math.hypot(b.x - a.x, b.y - a.y) / dt)
    speed_var = statistics.pvariance(speeds) if len(speeds) > 1 else None

    tagged = annotate_incidents(incidents, playmode='standard', limit=5)
    return {
        'ok': True,
        'playmode': 'standard',
        'focus_window_ms': [window[0], window[1]] if window_applied else None,
        'window_applied': window_applied,
        'beatmap': {'cs': cs, 'od': od, 'bpm': osu.get('bpm')},
        'replay_stats': {
            'mean_offset_ms': round(mean_off, 3) if mean_off is not None else None,
            'std_dev_ms': round(std_off, 3) if std_off is not None else None,
            'ur': round(ur, 3) if ur is not None else None,
            'finger_ratio_k1_k2': round((k1 / max(1, k2)), 4) if (k1 + k2) > 0 else None,
            'stamina_decay_slope': round(stamina_slope, 6) if stamina_slope is not None else None,
            'avg_snap_error_px': round(statistics.fmean(snap_errors), 3) if snap_errors else None,
            'cursor_speed_variance': round(speed_var, 3) if speed_var is not None else None,
            'overshoot_ratio': round(overs / max(1, aim_total), 4) if aim_total else None,
            'undershoot_ratio': round(unders / max(1, aim_total), 4) if aim_total else None,
        },
        'incidents': tagged,
    }


def _mania_column(x: float, key_count: int) -> int:
    # osu!mania x is in 0..512 space
    col = int(math.floor(x * key_count / 512.0))
    return max(0, min(key_count - 1, col))


def _mania_pressed_columns(keys: int, key_count: int) -> list[int]:
    # common replay encoding: bitmask in keys for columns (K1..K7 etc)
    cols = []
    for i in range(min(key_count, 32)):
        if keys & (1 << i):
            cols.append(i)
    return cols


def _mania_analyze(osu: dict[str, Any], osr: dict[str, Any], window: tuple[float, float] | None = None) -> dict[str, Any]:
    mods = int(osr.get('mods') or 0)
    od = float(osu.get('od', 5))
    key_count = int(float((osu.get('cs') or 4)))
    key_count = max(1, min(18, key_count))
    windows = _od_windows_mania(od, mods)
    hit_window = windows['50']

    notes = []
    for o in osu.get('hitobjects', []):
        col = _mania_column(float(o.get('x', 0)), key_count)
        t = int(o.get('time', 0))
        obj_type = int(o.get('type', 0))
        end_time = int(o.get('end_time', t)) if (obj_type & 128) else None
        notes.append({'column': col, 'time': t, 'end_time': end_time, 'type': obj_type})
    notes.sort(key=lambda n: (n['time'], n['column']))
    notes, window_applied = _scope_notes(notes, window)

    frames: list[ReplayFrame] = osr.get('frames') or []
    # build press/release events per column
    prev_cols: set[int] = set()
    press_events: list[tuple[int, int]] = []  # (time, col)
    release_events: list[tuple[int, int]] = []
    for f in frames:
        cols = set(_mania_pressed_columns(int(f.keys), key_count))
        # fallback if no bitmask but x changes (rare)
        if not cols and int(f.keys) > 0:
            cols = {_mania_column(float(f.x), key_count)}
        for c in sorted(cols - prev_cols):
            press_events.append((int(f.t), c))
        for c in sorted(prev_cols - cols):
            release_events.append((int(f.t), c))
        prev_cols = cols

    by_col: dict[int, list[int]] = {i: [] for i in range(key_count)}
    for t, c in press_events:
        by_col.setdefault(c, []).append(t)
    rel_by_col: dict[int, list[int]] = {i: [] for i in range(key_count)}
    for t, c in release_events:
        rel_by_col.setdefault(c, []).append(t)

    used_press = {i: set() for i in range(key_count)}
    used_release = {i: set() for i in range(key_count)}
    offsets: list[float] = []
    col_offsets: dict[int, list[float]] = {i: [] for i in range(key_count)}
    ln_release_offsets: list[float] = []
    incidents: list[dict[str, Any]] = []

    for note in notes:
        col = int(note['column'])
        nt = int(note['time'])
        press_list = by_col.get(col, [])
        best_i = None
        best_off = None
        for i, pt in enumerate(press_list):
            if i in used_press[col]:
                continue
            off = pt - nt
            if off < -hit_window - 20:
                continue
            if off > hit_window + 20:
                break
            if best_off is None or abs(off) < abs(best_off):
                best_off = off
                best_i = i
        if best_i is None:
            incidents.append({
                'time_ms': nt, 'object_type': 'long_note' if note.get('end_time') is not None else 'note',
                'column': col, 'judgement': 'miss', 'offset_ms': None,
            })
            continue
        used_press[col].add(best_i)
        off = float(best_off)
        offsets.append(off)
        col_offsets[col].append(off)
        aoff = abs(off)
        if aoff <= windows['300']:
            judgement = '300'
        elif aoff <= windows['200']:
            judgement = '200'
        elif aoff <= windows['100']:
            judgement = '100'
        else:
            judgement = '50'
        if judgement in ('50', '100', '200'):
            incidents.append({
                'time_ms': nt, 'object_type': 'long_note' if note.get('end_time') is not None else 'note',
                'column': col, 'judgement': judgement, 'offset_ms': round(off, 2),
            })
        # LN release
        if note.get('end_time') is not None:
            end_t = int(note['end_time'])
            rel_list = rel_by_col.get(col, [])
            best_r = None
            best_roff = None
            for i, rt in enumerate(rel_list):
                if i in used_release[col]:
                    continue
                roff = rt - end_t
                if roff < -windows['miss'] - 40:
                    continue
                if roff > windows['miss'] + 40:
                    break
                if best_roff is None or abs(roff) < abs(best_roff):
                    best_roff = roff
                    best_r = i
            if best_r is None:
                incidents.append({
                    'time_ms': end_t, 'object_type': 'long_note', 'column': col,
                    'judgement': 'miss', 'release_offset_ms': None, 'tail_released': False,
                })
            else:
                used_release[col].add(best_r)
                roff = float(best_roff)
                ln_release_offsets.append(roff)
                if roff < -windows['50']:
                    incidents.append({
                        'time_ms': end_t, 'object_type': 'long_note', 'column': col,
                        'judgement': '50', 'release_offset_ms': round(roff, 2),
                        'release_window_50_ms': round(windows['50'], 2), 'tail_released': True,
                    })

    mean_off = statistics.fmean(offsets) if offsets else None
    std_off = statistics.pstdev(offsets) if len(offsets) > 1 else (0.0 if offsets else None)
    ur = (std_off * 10) if std_off is not None else None

    column_bias = []
    column_ur = []
    for i in range(key_count):
        vals = col_offsets.get(i) or []
        column_bias.append(round(statistics.fmean(vals), 3) if vals else None)
        column_ur.append(round(statistics.pstdev(vals) * 10, 3) if len(vals) > 1 else (0.0 if vals else None))

    left = [abs(v) for v in column_bias[:max(1, key_count // 2)] if v is not None]
    right = [abs(v) for v in column_bias[max(1, key_count // 2):] if v is not None]
    hand_balance = None
    if left and right:
        hand_balance = round(statistics.fmean(left) / max(0.001, statistics.fmean(right)), 4)

    tagged = annotate_incidents(incidents, playmode='mania', key_count=key_count, limit=5)
    return {
        'ok': True,
        'playmode': 'mania',
        'focus_window_ms': [window[0], window[1]] if window_applied else None,
        'window_applied': window_applied,
        'beatmap': {'cs': key_count, 'od': od, 'bpm': osu.get('bpm'), 'key_count': key_count},
        'replay_stats': {
            'mean_offset_ms': round(mean_off, 3) if mean_off is not None else None,
            'std_dev_ms': round(std_off, 3) if std_off is not None else None,
            'ur': round(ur, 3) if ur is not None else None,
            'key_count': key_count,
            'column_bias_ms': column_bias,
            'column_ur': column_ur,
            'ln_release_mean_offset_ms': round(statistics.fmean(ln_release_offsets), 3) if ln_release_offsets else None,
            'hand_balance_ratio': hand_balance,
        },
        'incidents': tagged,
    }


def extract_replay_features(
    osr_path: Path,
    osu_path: Path,
    playmode: str | None = None,
    window_ms: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    window: tuple[float, float] | None = None
    if isinstance(window_ms, (tuple, list)) and len(window_ms) == 2:
        try:
            start, end = float(window_ms[0]), float(window_ms[1])
            if end > start >= 0:
                window = (start, end)
        except (TypeError, ValueError):
            pass
    osr = parse_osr(Path(osr_path))
    osu = parse_osu(Path(osu_path))
    mode = playmode or ('mania' if int(osr.get('mode', 0)) == 3 or int(osu.get('mode', 0)) == 3 else 'standard')
    if mode not in ('standard', 'mania'):
        mode = 'mania' if int(osr.get('mode', 0)) == 3 else 'standard'
    if mode == 'mania':
        result = _mania_analyze(osu, osr, window)
    else:
        result = _std_analyze(osu, osr, window)
    result['source'] = {'osr': str(osr_path), 'osu': str(osu_path)}
    return result
