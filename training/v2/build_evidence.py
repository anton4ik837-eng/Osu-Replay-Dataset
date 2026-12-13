from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evidence_types import CoachEvidence, Meta, Summary, Tapping, Aim, ManiaStats, CriticalIncident, normalize_bias, hit_radius_px, normalize_evidence, validate_evidence
from heuristic_tagger import annotate_incidents


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_extract(osr_path: Path | None, osu_path: Path | None, playmode: str | None):
    if not osr_path or not osu_path:
        return None
    try:
        from deep_replay_extractor import extract_replay_features
        return extract_replay_features(Path(osr_path), Path(osu_path), playmode or "standard")
    except Exception:
        return None


def build_evidence(
    *,
    player: str | None,
    playmode: str | None,
    score: dict[str, Any],
    beatmap: dict[str, Any] | None = None,
    replay_stats: dict[str, Any] | None = None,
    incidents: list[dict[str, Any]] | None = None,
    osr_path: str | Path | None = None,
    osu_path: str | Path | None = None,
) -> dict[str, Any]:
    beatmap = beatmap or {}
    replay_stats = replay_stats or {}
    mode = "standard" if playmode in {"standard", "osu"} else playmode

    deep = _safe_extract(Path(osr_path) if osr_path else None, Path(osu_path) if osu_path else None, mode)
    data_quality = "metadata_only"
    if deep and isinstance(deep, dict) and deep.get("ok"):
        data_quality = "deep"
        # merge: deep fills missing/real metrics
        for k, v in (deep.get("replay_stats") or {}).items():
            if v is not None:
                replay_stats[k] = v
        for k, v in (deep.get("beatmap") or {}).items():
            if v is not None and beatmap.get(k) is None:
                beatmap[k] = v
        if deep.get("incidents"):
            incidents = deep.get("incidents")
        if deep.get("playmode"):
            mode = deep.get("playmode")
    elif osr_path or osu_path:
        # extraction attempted but failed
        data_quality = "metadata_only"

    cs = beatmap.get("cs")
    radius = hit_radius_px(cs)
    mean_offset = replay_stats.get("mean_offset_ms")

    evidence = CoachEvidence(
        meta=Meta(
            player=player,
            playmode=mode,
            mod_str=score.get("mod_str") or score.get("mods"),
            bpm=beatmap.get("bpm"),
            ar=beatmap.get("ar"),
            od=beatmap.get("od"),
            cs=cs,
            star_rating=beatmap.get("star_rating") or beatmap.get("difficulty_rating"),
        ),
        summary=Summary(
            score=score.get("score"),
            accuracy=score.get("accuracy"),
            combo=score.get("combo") or score.get("max_combo"),
            max_combo=score.get("max_combo"),
            count_300=(score.get("statistics") or {}).get("count_300") or score.get("count_300"),
            count_100=(score.get("statistics") or {}).get("count_100") or score.get("count_100"),
            count_50=(score.get("statistics") or {}).get("count_50") or score.get("count_50"),
            count_miss=(score.get("statistics") or {}).get("count_miss") or score.get("count_miss"),
            ur=replay_stats.get("ur"),
        ),
        tapping=Tapping(
            mean_offset_ms=mean_offset,
            std_dev_ms=replay_stats.get("std_dev_ms"),
            bias=normalize_bias(mean_offset),
            finger_ratio_k1_k2=replay_stats.get("finger_ratio_k1_k2"),
            stamina_decay_slope=replay_stats.get("stamina_decay_slope"),
        ),
        aim=Aim(
            avg_snap_error_px=replay_stats.get("avg_snap_error_px"),
            cursor_speed_variance=replay_stats.get("cursor_speed_variance"),
            overshoot_ratio=replay_stats.get("overshoot_ratio"),
            undershoot_ratio=replay_stats.get("undershoot_ratio"),
        ) if mode == "standard" else None,
        mania=ManiaStats(
            key_count=replay_stats.get("key_count") or beatmap.get("key_count") or beatmap.get("cs"),
            column_bias_ms=replay_stats.get("column_bias_ms"),
            column_ur=replay_stats.get("column_ur"),
            ln_release_mean_offset_ms=replay_stats.get("ln_release_mean_offset_ms"),
            hand_balance_ratio=replay_stats.get("hand_balance_ratio"),
        ) if mode == "mania" else None,
        critical_incidents=[],
        data_quality=data_quality,
    )

    prepared = []
    for incident in incidents or []:
        item = dict(incident)
        if mode == "standard":
            item.setdefault("hit_radius_px", radius)
        prepared.append(item)
    key_count = (evidence.mania.key_count if evidence.mania else None)
    for item in annotate_incidents(prepared, playmode=mode or "standard", key_count=key_count, limit=5):
        evidence.critical_incidents.append(
            CriticalIncident(**{k: item.get(k) for k in CriticalIncident.__annotations__.keys()})
        )

    result = evidence.to_dict()
    result = normalize_evidence(result)
    # preserve data_quality through normalize
    if data_quality:
        result["data_quality"] = data_quality
    errors = validate_evidence(result)
    if errors:
        raise ValueError("invalid evidence: " + "; ".join(errors))
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--score-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--player")
    parser.add_argument("--playmode")
    parser.add_argument("--beatmap-json")
    parser.add_argument("--replay-stats-json")
    parser.add_argument("--incidents-json")
    parser.add_argument("--osr-path")
    parser.add_argument("--osu-path")
    args = parser.parse_args()

    score = _load_json(Path(args.score_json))
    beatmap = _load_json(Path(args.beatmap_json)) if args.beatmap_json else {}
    replay_stats = _load_json(Path(args.replay_stats_json)) if args.replay_stats_json else {}
    incidents = _load_json(Path(args.incidents_json)) if args.incidents_json else []
    if isinstance(incidents, dict):
        incidents = incidents.get("critical_incidents", [])
    evidence = build_evidence(
        player=args.player,
        playmode=args.playmode,
        score=score,
        beatmap=beatmap,
        replay_stats=replay_stats,
        incidents=incidents,
        osr_path=args.osr_path,
        osu_path=args.osu_path,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if str(out).endswith('.gz'):
        import gzip
        out.write_bytes(gzip.compress(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode("utf-8")))
    else:
        out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
