"""Privacy-preserving 3-source occupancy resolver (camera -> aggregate -> schedule)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from emgmt.config import SENSITIVE_AREA_KEYWORDS, OccupancyConfig

TRUST_ORDER = ("camera", "aggregate", "schedule")


def is_sensitive_zone(
    zone: str,
    sensitive_keywords: tuple[str, ...] | list[str] = SENSITIVE_AREA_KEYWORDS,
) -> bool:
    """Return True if a zone matches restricted private/sensitive area keywords."""
    zl = str(zone).lower()
    return any(str(kw).lower() in zl for kw in sensitive_keywords)


@dataclass
class SourceReading:
    """Single aggregated occupancy reading for a zone at a simulated timestamp."""

    zone: str
    source: str  # 'camera' | 'aggregate' | 'schedule'
    count: int
    occupied: bool
    timestamp: pd.Timestamp
    confidence: float = 1.0
    is_demo_only: bool = False
    is_live_override: bool = False


@dataclass
class ZoneOccupancyState:
    """Resolved occupancy decision for one zone with full fallback & override metadata."""

    zone: str
    occupied: bool
    active_source: str  # 'camera' | 'aggregate' | 'schedule'
    count: int | None
    schedule_occupied: bool
    live_override: bool = False
    is_demo_only: bool = False
    fallback_used: bool = False
    fallback_from: str | None = None
    fallback_reason: str | None = None
    disagreement: bool = False
    single_reading_blocked: bool = False
    can_auto_control: bool = False
    consecutive_same_state: int = 0
    note: str = ""


@dataclass
class OccupancyResolver:
    """Maintains zone occupancy state across trust tiers with TTL expiry & debounce."""

    config: OccupancyConfig = field(default_factory=OccupancyConfig)

    # Latest readings per zone
    _camera_readings: dict[str, SourceReading] = field(default_factory=dict)
    _camera_streak: dict[str, tuple[bool, int]] = field(default_factory=dict)
    _agg_readings: dict[str, SourceReading] = field(default_factory=dict)
    _agg_streak: dict[str, tuple[bool, int]] = field(default_factory=dict)

    def reset(self) -> None:
        self._camera_readings.clear()
        self._camera_streak.clear()
        self._agg_readings.clear()
        self._agg_streak.clear()

    def is_camera_permitted(self, zone: str, allow_override_enable: bool = False) -> bool:
        """Camera counting is off by default and excluded for sensitive zones."""
        if is_sensitive_zone(zone, self.config.sensitive_zone_keywords):
            return False
        if not self.config.camera_enabled and not allow_override_enable:
            return False
        return str(zone) in set(self.config.opted_in_camera_zones)

    def ingest_camera_reading(
        self,
        zone: str,
        count: int,
        timestamp: pd.Timestamp,
        confidence: float = 1.0,
        is_demo_only: bool = True,
        allow_if_opted_in: bool = False,
    ) -> bool:
        """Ingest one numeric camera count (no frames/images). Returns False if rejected."""
        z = str(zone)
        if not self.is_camera_permitted(z, allow_override_enable=allow_if_opted_in):
            return False
        if float(confidence) < self.config.camera_confidence_threshold:
            # Drop low-confidence frame burst without poisoning state; let TTL expire naturally
            return False

        occ = int(count) > 0
        prev = self._camera_streak.get(z)
        if prev is not None and prev[0] == occ:
            streak = prev[1] + 1
        else:
            streak = 1
        self._camera_streak[z] = (occ, streak)

        self._camera_readings[z] = SourceReading(
            zone=z,
            source="camera",
            count=max(0, int(count)),
            occupied=occ,
            timestamp=pd.Timestamp(timestamp),
            confidence=float(confidence),
            is_demo_only=bool(is_demo_only),
        )
        return True

    def ingest_aggregate_reading(
        self,
        zone: str,
        count: int,
        timestamp: pd.Timestamp,
    ) -> None:
        """Ingest aggregate sensor/badge count per zone."""
        z = str(zone)
        occ = int(count) > 0
        prev = self._agg_streak.get(z)
        if prev is not None and prev[0] == occ:
            streak = prev[1] + 1
        else:
            streak = 1
        self._agg_streak[z] = (occ, streak)
        self._agg_readings[z] = SourceReading(
            zone=z,
            source="aggregate",
            count=max(0, int(count)),
            occupied=occ,
            timestamp=pd.Timestamp(timestamp),
        )

    def resolve(
        self,
        zone: str,
        sim_now: pd.Timestamp,
        schedule_occupied: bool,
        allow_demo_camera: bool = False,
    ) -> ZoneOccupancyState:
        """Resolve occupancy using trust order: camera -> aggregate -> schedule."""
        z = str(zone)
        now = pd.Timestamp(sim_now)
        ttl = self.config.camera_ttl_seconds
        req_debounce = self.config.camera_debounce_bins

        cam = self._camera_readings.get(z)
        cam_streak_val = self._camera_streak.get(z, (False, 0))[1]
        agg = self._agg_readings.get(z)
        agg_streak_val = self._agg_streak.get(z, (False, 0))[1]

        # Validate aggregate reading freshness
        agg_valid = False
        if agg is not None:
            agg_age = (now - agg.timestamp).total_seconds()
            if 0.0 <= agg_age <= max(ttl, 900.0):
                agg_valid = True

        # Check camera tier eligibility, expiry, debounce, and cross-source agreement
        fallback_from: str | None = None
        fallback_reason: str | None = None
        disagreement = False
        single_reading_blocked = False

        cam_permitted = self.is_camera_permitted(z, allow_override_enable=allow_demo_camera)
        if cam is not None and cam_permitted:
            age_sec = (now - cam.timestamp).total_seconds()
            if age_sec > ttl:
                fallback_from = "camera"
                fallback_reason = (
                    f"Camera count expired after {age_sec:.0f}s without detections (TTL={ttl:.0f}s)"
                )
            elif cam_streak_val < req_debounce:
                single_reading_blocked = True
                fallback_from = "camera"
                fallback_reason = (
                    f"Single/unconfirmed camera reading ({cam_streak_val}/{req_debounce} bins); "
                    "waiting before acting"
                )
            elif agg_valid and agg is not None and (cam.occupied != agg.occupied):
                disagreement = True
                fallback_from = "camera"
                fallback_reason = (
                    f"Sources disagree (camera={cam.count}, aggregate={agg.count}); "
                    "falling back to aggregate count"
                )
            else:
                live_ov = bool(cam.occupied != schedule_occupied)
                note = (
                    f"LIVE OVERRIDE ({'occupied' if cam.occupied else 'empty'} vs schedule)"
                    if live_ov
                    else "Matches schedule"
                )
                return ZoneOccupancyState(
                    zone=z,
                    occupied=cam.occupied,
                    active_source="camera",
                    count=cam.count,
                    schedule_occupied=schedule_occupied,
                    live_override=live_ov,
                    is_demo_only=cam.is_demo_only,
                    fallback_used=False,
                    can_auto_control=(not cam.occupied) and (cam_streak_val >= req_debounce),
                    consecutive_same_state=cam_streak_val,
                    note=note,
                )

        # Tier 2: Aggregate zone count
        if agg_valid and agg is not None:
            if agg_streak_val < req_debounce and not disagreement:
                single_reading_blocked = True
                fallback_from = fallback_from or "aggregate"
                fallback_reason = fallback_reason or (
                    f"Single aggregate reading ({agg_streak_val}/{req_debounce} bins); "
                    "holding schedule"
                )
            else:
                live_ov = bool(agg.occupied != schedule_occupied)
                return ZoneOccupancyState(
                    zone=z,
                    occupied=agg.occupied,
                    active_source="aggregate",
                    count=agg.count,
                    schedule_occupied=schedule_occupied,
                    live_override=live_ov,
                    is_demo_only=False,
                    fallback_used=fallback_from is not None,
                    fallback_from=fallback_from,
                    fallback_reason=fallback_reason,
                    disagreement=disagreement,
                    single_reading_blocked=single_reading_blocked,
                    can_auto_control=(not agg.occupied) and (agg_streak_val >= req_debounce),
                    consecutive_same_state=agg_streak_val,
                    note=fallback_reason or "Using aggregate zone count",
                )

        # Tier 3: Schedule fallback
        return ZoneOccupancyState(
            zone=z,
            occupied=bool(schedule_occupied),
            active_source="schedule",
            count=None,
            schedule_occupied=bool(schedule_occupied),
            live_override=False,
            is_demo_only=False,
            fallback_used=fallback_from is not None,
            fallback_from=fallback_from,
            fallback_reason=fallback_reason or "Schedule baseline (no live zone sensor)",
            disagreement=disagreement,
            single_reading_blocked=single_reading_blocked,
            can_auto_control=not bool(schedule_occupied),
            consecutive_same_state=1,
            note=fallback_reason or "Schedule expectation",
        )


def resolve_zone_occupancy(
    zone: str,
    sim_now: pd.Timestamp,
    schedule_occupied: bool,
    camera_reading: SourceReading | None = None,
    aggregate_reading: SourceReading | None = None,
    config: OccupancyConfig | None = None,
    allow_demo_camera: bool = False,
) -> dict[str, Any]:
    """Stateless helper wrapping OccupancyResolver for single-zone inspection/tests."""
    cfg = config or OccupancyConfig()
    resolver = OccupancyResolver(config=cfg)
    if camera_reading is not None:
        # Populate enough streak entries only if caller tagged streak >= debounce explicitly
        resolver.ingest_camera_reading(
            zone,
            camera_reading.count,
            camera_reading.timestamp,
            confidence=camera_reading.confidence,
            is_demo_only=camera_reading.is_demo_only,
            allow_if_opted_in=allow_demo_camera,
        )
    if aggregate_reading is not None:
        resolver.ingest_aggregate_reading(
            zone, aggregate_reading.count, aggregate_reading.timestamp
        )
    st = resolver.resolve(zone, sim_now, schedule_occupied, allow_demo_camera=allow_demo_camera)
    return {
        "zone": st.zone,
        "occupied": st.occupied,
        "active_source": st.active_source,
        "count": st.count,
        "schedule_occupied": st.schedule_occupied,
        "live_override": st.live_override,
        "is_demo_only": st.is_demo_only,
        "fallback_used": st.fallback_used,
        "fallback_from": st.fallback_from,
        "fallback_reason": st.fallback_reason,
        "disagreement": st.disagreement,
        "single_reading_blocked": st.single_reading_blocked,
        "can_auto_control": st.can_auto_control,
    }
