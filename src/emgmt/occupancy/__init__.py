"""Privacy-preserving occupancy resolution and optional local camera counter."""

from emgmt.occupancy.camera_counter import CameraZoneCounter, topic_occupancy
from emgmt.occupancy.resolver import (
    OccupancyResolver,
    SourceReading,
    ZoneOccupancyState,
    is_sensitive_zone,
    resolve_zone_occupancy,
)

__all__ = [
    "CameraZoneCounter",
    "OccupancyResolver",
    "SourceReading",
    "ZoneOccupancyState",
    "is_sensitive_zone",
    "resolve_zone_occupancy",
    "topic_occupancy",
]
