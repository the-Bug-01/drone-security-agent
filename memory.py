"""Cross-frame memory: re-identifies objects across frames and keeps per-entity history.

This is what lets the agent say "the blue Ford F150 entered twice today" or
"the person in the dark hoodie has been at the gate for 7 minutes" instead of
judging each frame in isolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from models import Detection, Frame

# Two sightings of the same entity further apart than this start a new "visit".
VISIT_GAP = timedelta(minutes=20)


@dataclass
class Sighting:
    ts: datetime
    frame_id: int
    zone: str
    action: str | None


@dataclass
class Entity:
    entity_id: str
    obj_type: str
    label: str
    signature: str
    sightings: list[Sighting] = field(default_factory=list)
    entries: int = 0   # vehicle entries through the main gate
    exits: int = 0

    @property
    def first_seen(self) -> datetime:
        return self.sightings[0].ts

    @property
    def last_seen(self) -> datetime:
        return self.sightings[-1].ts

    def current_visit(self) -> list[Sighting]:
        """Sightings since the last gap longer than VISIT_GAP."""
        visit = [self.sightings[-1]]
        for s in reversed(self.sightings[:-1]):
            if visit[0].ts - s.ts > VISIT_GAP:
                break
            visit.insert(0, s)
        return visit

    def dwell(self, zone: str | None = None) -> timedelta:
        """How long the entity has been continuously present (optionally in one zone)."""
        visit = self.current_visit()
        if zone:
            in_zone = []
            for s in reversed(visit):
                if s.zone != zone:
                    break
                in_zone.insert(0, s)
            visit = in_zone or visit[-1:]
        return visit[-1].ts - visit[0].ts

    def visits(self) -> int:
        n = 1
        for a, b in zip(self.sightings, self.sightings[1:]):
            if b.ts - a.ts > VISIT_GAP:
                n += 1
        return n

    def summary(self) -> str:
        zones = sorted({s.zone for s in self.sightings})
        extra = f", entered {self.entries}x" if self.entries else ""
        return (f"{self.label}: seen {len(self.sightings)}x between {self.first_seen:%H:%M} and "
                f"{self.last_seen:%H:%M} at {', '.join(zones)}{extra}")


class Memory:
    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self._counter: dict[str, int] = {}

    def _new_id(self, obj_type: str) -> str:
        self._counter[obj_type] = self._counter.get(obj_type, 0) + 1
        return f"{obj_type[:3].upper()}-{self._counter[obj_type]:02d}"

    def _match(self, det: Detection, frame: Frame) -> Entity | None:
        sig = det.signature()
        unknown = sig.endswith(":unknown") or sig.endswith(":")
        # 1) exact signature match (strong re-identification cue such as colour+make+model or clothing)
        if not unknown and det.obj_type in {"vehicle", "person"}:
            for e in self.entities.values():
                if e.signature == sig:
                    return e
        # 2) partial match for vehicles: same class, compatible colour, seen recently (e.g. "van leaving")
        if det.obj_type == "vehicle":
            for e in reversed(list(self.entities.values())):
                if e.obj_type != "vehicle" or frame.ts - e.last_seen > VISIT_GAP:
                    continue
                es = e.signature
                cls = (det.model or det.vehicle_class or "").lower()
                if cls and cls in es and (not det.color or det.color in es):
                    return e
        # 3) weak match: same type in the same zone within a few minutes (anonymous people, packages, animals)
        for e in reversed(list(self.entities.values())):
            if e.obj_type == det.obj_type and e.sightings[-1].zone == frame.telemetry.zone \
                    and frame.ts - e.last_seen <= (timedelta(hours=4) if det.obj_type == "package" else VISIT_GAP):
                if unknown or e.signature == sig or det.obj_type in {"package", "animal", "door"}:
                    return e
        return None

    def observe(self, frame: Frame, detections: list[Detection]) -> list[Entity]:
        touched = []
        for det in detections:
            ent = self._match(det, frame)
            if ent is None:
                ent = Entity(self._new_id(det.obj_type), det.obj_type, det.label, det.signature())
                self.entities[ent.entity_id] = ent
            elif len(det.label) > len(ent.label):  # keep the most descriptive label seen so far
                ent.label = det.label
            if det.action == "entering" and frame.telemetry.zone == "main_gate":
                ent.entries += 1
            if det.action == "exiting" and frame.telemetry.zone == "main_gate":
                ent.exits += 1
            ent.sightings.append(Sighting(frame.ts, frame.frame_id, frame.telemetry.zone, det.action))
            det.entity_id = ent.entity_id
            touched.append(ent)
        return touched

    def by_type(self, obj_type: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.obj_type == obj_type]

    def context_lines(self) -> list[str]:
        return [e.summary() for e in self.entities.values()]
