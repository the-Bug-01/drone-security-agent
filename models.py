"""Core data types shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional


# Property layout: zone -> (lat, lon, restricted_at_night, description)
# The property is a fictional warehouse campus; coordinates are near Pune.
BASE_LAT, BASE_LON = 18.5590, 73.7868

ZONES: dict[str, dict] = {
    "dock":           {"lat": BASE_LAT + 0.00000, "lon": BASE_LON + 0.00000, "restricted": False, "label": "Drone dock"},
    "main_gate":      {"lat": BASE_LAT + 0.00110, "lon": BASE_LON - 0.00080, "restricted": True,  "label": "Main gate"},
    "garage":         {"lat": BASE_LAT + 0.00040, "lon": BASE_LON + 0.00090, "restricted": True,  "label": "Garage"},
    "parking_lot":    {"lat": BASE_LAT + 0.00085, "lon": BASE_LON + 0.00020, "restricted": False, "label": "Parking lot"},
    "loading_bay":    {"lat": BASE_LAT - 0.00060, "lon": BASE_LON + 0.00110, "restricted": True,  "label": "Warehouse loading bay"},
    "office_entrance":{"lat": BASE_LAT + 0.00030, "lon": BASE_LON - 0.00040, "restricted": False, "label": "Office entrance"},
    "north_fence":    {"lat": BASE_LAT + 0.00160, "lon": BASE_LON + 0.00050, "restricted": True,  "label": "North perimeter fence"},
    "backyard":       {"lat": BASE_LAT - 0.00090, "lon": BASE_LON - 0.00050, "restricted": True,  "label": "Backyard"},
}

# Zones where vehicles must never be parked (fire lanes etc.)
NO_PARKING_ZONES = {"loading_bay", "main_gate"}
GEOFENCE_CEILING_M = 120.0


@dataclass
class Telemetry:
    ts: datetime
    zone: str
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float
    heading_deg: float
    speed_mps: float
    wind_mps: float
    mission: str  # e.g. "patrol-07"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return d


@dataclass
class Frame:
    frame_id: int
    ts: datetime
    description: str
    telemetry: Telemetry
    # Ground truth from the simulator, used only for evaluation, never by the agent.
    truth_objects: list[str] = field(default_factory=list)
    truth_alerts: list[str] = field(default_factory=list)


@dataclass
class Detection:
    """One object the extractor found in one frame."""
    obj_type: str                 # person | vehicle | animal | package | door
    label: str                    # human readable, e.g. "blue Ford F150"
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    vehicle_class: Optional[str] = None  # truck, sedan, suv, van ...
    action: Optional[str] = None  # entering, exiting, loitering, parked, climbing ...
    attributes: list[str] = field(default_factory=list)  # hoodie, flashlight, lights off
    count: int = 1
    confidence: float = 0.8
    entity_id: Optional[str] = None  # filled in by memory (cross-frame re-identification)
    source: str = "rules"            # which extractor produced it: rules | llm | rules-fallback

    def signature(self) -> str:
        """Stable key used to re-identify the same object across frames."""
        if self.obj_type == "vehicle":
            parts = [self.color, self.make, self.model or self.vehicle_class]
            return "vehicle:" + "-".join(p.lower() for p in parts if p) if any(parts) else "vehicle:unknown"
        if self.obj_type == "person":
            attrs = sorted(a for a in self.attributes if a in PERSON_REID_ATTRS)
            return "person:" + ("-".join(attrs) if attrs else "unknown")
        return f"{self.obj_type}:{(self.color or '')}{self.label.lower().replace(' ', '-')}"


PERSON_REID_ATTRS = {"dark hoodie", "hi-vis vest", "uniform", "red jacket", "backpack", "flashlight"}


@dataclass
class Alert:
    rule_id: str
    severity: str  # critical | high | medium | low
    ts: datetime
    zone: str
    message: str
    recommendation: str
    frame_ids: list[int] = field(default_factory=list)
    entity_id: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return d


@dataclass
class LogEntry:
    ts: datetime
    frame_id: int
    zone: str
    text: str
    entity_id: Optional[str] = None
