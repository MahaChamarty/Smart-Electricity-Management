"""Populate and validate config/registry.yaml from observed training-split loads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from emgmt.config import RESTRICTED_AUTO_CONTROL_KEYWORDS, RegistryConfig, load_registry
from emgmt.data.quality import LoadQualityThreshold
from emgmt.io.ingest import LoadMeta


def _is_restricted(zone: str, load: str, load_class: str) -> bool:
    haystack = f"{zone} {load} {load_class}".lower()
    return any(kw in haystack for kw in RESTRICTED_AUTO_CONTROL_KEYWORDS)


def build_registry_entries(
    loads_meta: list[LoadMeta],
    thresholds: dict[str, LoadQualityThreshold],
) -> list[dict[str, Any]]:
    """Build registry dict entries from load metadata and training-fitted rated power.

    Part B.10:
    - Set auto_control_allowed to true only for lighting and AC units (unless restricted).
    - Plug loads stay false until explicitly marked non-essential by a human.
    """
    entries: list[dict[str, Any]] = []
    for meta in sorted(loads_meta, key=lambda m: (m.building, m.floor, m.zone, m.load)):
        thresh = thresholds.get(meta.load)
        rated_w = thresh.rated_power_w if thresh is not None else 0.0
        allow_auto = (
            meta.load_class in ("ac", "lighting")
            and not _is_restricted(meta.zone, meta.load, meta.load_class)
        )
        entries.append(
            {
                "building": meta.building,
                "floor": meta.floor,
                "zone": meta.zone,
                "load": meta.load,
                "class": meta.load_class,
                "rated_power_w": round(float(rated_w), 2),
                "auto_control_allowed": bool(allow_auto),
            }
        )
    return entries


def write_and_validate_registry(
    entries: list[dict[str, Any]],
    output_path: Path,
) -> RegistryConfig:
    """Write registry YAML and validate it against the Pydantic RegistryConfig schema."""
    payload = {"loads": entries}
    header = (
        "# Auto-generated from observed training-split maximum power (M2).\n"
        "# auto_control_allowed is true only for non-restricted AC and lighting loads;\n"
        "# plug loads remain false until a human marks them non-essential.\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        header + yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return load_registry(output_path)
