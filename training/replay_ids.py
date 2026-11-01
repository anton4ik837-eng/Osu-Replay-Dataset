"""Canonical replay filename validation shared by all training entry points."""
import re

_PATTERNS = {
    "standard": re.compile(r"std_(?:[0-9a-f]{32}|[0-9]{6}|[0-9]{6}_[0-9a-f]{12})", re.IGNORECASE),
    "mania": re.compile(r"mania_(?:[0-9a-f]{32}|[0-9]{6}|[0-9]{6}_[0-9a-f]{12})", re.IGNORECASE),
}

def is_valid_replay_id(replay_id, mode):
    """Accept only IDs produced by the extractor's supported filename formats."""
    pattern = _PATTERNS.get(mode)
    return isinstance(replay_id, str) and pattern is not None and pattern.fullmatch(replay_id) is not None
