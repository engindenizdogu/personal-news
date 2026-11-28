"""Exclusion list (config/exclude.yml): items left out of training and scoring.

The split is not changed; stages that train or score (pnews.graph, pnews.agreement, the models)
drop these items. Entries come from titles, sources and text only, never from labels or ratings.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REASONS = {"report_section_page", "duplicate"}


def load_exclusions(path: Path | None) -> dict[str, str]:
    """item_id -> reason. A missing path (None) means no exclusions."""
    if path is None:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not data.get("version"):
        raise ValueError(f"{path}: missing version")
    out: dict[str, str] = {}
    for row in data.get("items") or []:
        iid, reason = row.get("item_id"), row.get("reason")
        if not isinstance(iid, str) or not re.fullmatch(r"[0-9a-f]{16}", iid):
            raise ValueError(f"{path}: bad item_id {iid!r}")
        if reason not in REASONS:
            raise ValueError(f"{path}: unknown reason {reason!r} for {iid}")
        if iid in out:
            raise ValueError(f"{path}: {iid} listed twice")
        if reason == "duplicate" and not row.get("duplicate_of"):
            raise ValueError(f"{path}: duplicate {iid} needs duplicate_of")
        out[iid] = reason
    return out
