"""Rule engine for security and drone-safety alerts.

Each rule is a small function registered with metadata. Rules see the current
frame, its detections and the cross-frame memory, so they can reason over time
(dwell, repeat visits) and not only over the single frame.
A cooldown stops one ongoing situation from raising the same alert every frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Callable

from memory import Memory
from models import GEOFENCE_CEILING_M, NO_PARKING_ZONES, ZONES, Alert, Detection, Frame

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
COOLDOWN = timedelta(minutes=30)

# Tunable thresholds (shown in the dashboard).
CONFIG = {
    "night_start": time(22, 0),
    "night_end": time(5, 0),
    "loiter_minutes": 5,
    "unattended_package_minutes": 120,
    "low_battery_pct": 20.0,
    "max_wind_mps": 12.0,
    "repeat_vehicle_entries": 2,
}


def is_night(ts: datetime) -> bool:
    t = ts.time()
    return t >= CONFIG["night_start"] or t < CONFIG["night_end"]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def zlabel(zone: str) -> str:
    return ZONES.get(zone, {}).get("label", zone)


@dataclass
class Rule:
    rule_id: str
    severity: str
    description: str
    fn: Callable[[Frame, list[Detection], Memory], list[tuple[str, str, str | None]]]
    # fn returns a list of (message, recommendation, entity_id)


RULES: list[Rule] = []


def rule(rule_id: str, severity: str, description: str):
    def deco(fn):
        RULES.append(Rule(rule_id, severity, description, fn))
        return fn
    return deco


# ---------------------------------------------------------------- security rules
@rule("perimeter_breach", "critical", "Person climbing or crossing the perimeter fence")
def _perimeter(frame, dets, mem):
    out = []
    for d in dets:
        if d.obj_type == "person" and (d.action == "climbing" or frame.telemetry.zone.endswith("fence")):
            out.append((f"Perimeter breach: {d.label} {d.action or 'at'} {zlabel(frame.telemetry.zone)}",
                        "Dispatch security to the north fence now; keep the drone tracking the intruder and record.", d.entity_id))
    return out


@rule("loitering", "high", f"Person stays in one zone for {CONFIG['loiter_minutes']}+ minutes")
def _loitering(frame, dets, mem):
    out = []
    for d in dets:
        if d.obj_type != "person" or not d.entity_id:
            continue
        ent = mem.entities[d.entity_id]
        mins = ent.dwell(frame.telemetry.zone).total_seconds() / 60
        if mins >= CONFIG["loiter_minutes"] and d.action not in {"exiting", "running"}:
            when = " at night" if is_night(frame.ts) else ""
            out.append((f"{cap(d.label)} loitering at {zlabel(frame.telemetry.zone)} for {mins:.0f} min{when}",
                        "Hover and record a face-level clip, trigger the gate speaker warning, notify the guard.", d.entity_id))
    return out


@rule("night_restricted_person", "high", "Person in a restricted zone at night (22:00-05:00)")
def _night_person(frame, dets, mem):
    zone = frame.telemetry.zone
    if not (is_night(frame.ts) and ZONES.get(zone, {}).get("restricted")):
        return []
    return [(f"{cap(d.label)} in restricted {zlabel(zone)} at night ({frame.ts:%H:%M})",
             "Turn on the spotlight, follow the person, and alert on-call security.", d.entity_id)
            for d in dets if d.obj_type == "person"]


@rule("night_vehicle", "high", "Vehicle in a restricted zone at night, worse with lights off")
def _night_vehicle(frame, dets, mem):
    zone = frame.telemetry.zone
    if not (is_night(frame.ts) and ZONES.get(zone, {}).get("restricted")):
        return []
    out = []
    for d in dets:
        if d.obj_type == "vehicle":
            lights = " with lights off" if "lights off" in d.attributes else ""
            out.append((f"Unknown {d.label}{lights} at {zlabel(zone)} at night",
                        "Capture the licence plate, log the vehicle, and check it against the expected deliveries list.", d.entity_id))
    return out


@rule("repeat_vehicle", "medium", "Same vehicle enters the property repeatedly in one day")
def _repeat_vehicle(frame, dets, mem):
    out = []
    for d in dets:
        if d.obj_type == "vehicle" and d.action == "entering" and d.entity_id:
            ent = mem.entities[d.entity_id]
            if ent.entries >= CONFIG["repeat_vehicle_entries"]:
                out.append((f"{ent.label} entered {ent.entries} times today (latest {frame.ts:%H:%M})",
                            "Confirm the vehicle is on the authorised list; if not, flag for review.", d.entity_id))
    return out


@rule("no_parking", "medium", "Vehicle parked in a fire lane / no-parking zone")
def _no_parking(frame, dets, mem):
    zone = frame.telemetry.zone
    if zone not in NO_PARKING_ZONES:
        return []
    business_hours = time(6, 0) <= frame.ts.time() < time(20, 0)
    out = []
    for d in dets:
        if d.obj_type != "vehicle" or d.action not in {"parked", "lingering"}:
            continue
        # Lesson from the quiet-day control run: a box truck or van docked at the loading bay during
        # business hours is a delivery, not a fire-lane violation.
        if zone == "loading_bay" and business_hours and d.vehicle_class in {"truck", "van"}:
            continue
        out.append((f"{cap(d.label)} parked in no-parking zone at {zlabel(zone)}",
                    "Notify facilities to move the vehicle; keep the fire lane clear.", d.entity_id))
    return out


@rule("unattended_package", "medium", f"Package left unattended for {CONFIG['unattended_package_minutes']}+ minutes")
def _package(frame, dets, mem):
    out = []
    for d in dets:
        if d.obj_type == "package" and d.action == "unattended" and d.entity_id:
            ent = mem.entities[d.entity_id]
            mins = (frame.ts - ent.first_seen).total_seconds() / 60
            if mins >= CONFIG["unattended_package_minutes"]:
                out.append((f"Package unattended at {zlabel(frame.telemetry.zone)} for {mins:.0f} min",
                            "Ask reception to collect or inspect the package.", d.entity_id))
    return out


@rule("door_open_night", "medium", "Door, shutter or gate left open at night")
def _door(frame, dets, mem):
    if not (is_night(frame.ts) or frame.ts.time() >= time(20, 0)):
        return []
    return [(f"{cap(d.label)} left open at {frame.ts:%H:%M}",
             "Notify facilities to close and lock it; re-check on the next patrol.", d.entity_id)
            for d in dets if d.obj_type == "door" and d.action == "open"]


# ---------------------------------------------------------------- drone safety rules
@rule("low_battery", "high", f"Drone battery below {CONFIG['low_battery_pct']:.0f}%")
def _battery(frame, dets, mem):
    b = frame.telemetry.battery_pct
    if b < CONFIG["low_battery_pct"]:
        return [(f"Drone battery low ({b:.0f}%) on {frame.telemetry.mission}",
                 "Return to dock now and hand over coverage to the next scheduled mission.", None)]
    return []


@rule("geofence_altitude", "high", f"Drone above the {GEOFENCE_CEILING_M:.0f} m altitude ceiling")
def _altitude(frame, dets, mem):
    a = frame.telemetry.altitude_m
    if a > GEOFENCE_CEILING_M:
        return [(f"Drone altitude {a:.0f} m exceeds {GEOFENCE_CEILING_M:.0f} m ceiling",
                 "Descend below the ceiling immediately; review the mission plan.", None)]
    return []


@rule("high_wind", "medium", f"Wind above {CONFIG['max_wind_mps']:.0f} m/s")
def _wind(frame, dets, mem):
    w = frame.telemetry.wind_mps
    if w > CONFIG["max_wind_mps"]:
        return [(f"High wind {w:.1f} m/s at {zlabel(frame.telemetry.zone)}",
                 "Shorten the patrol and return to dock if gusts persist.", None)]
    return []


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None):
        self.rules = rules or RULES
        self._last: dict[tuple, datetime] = {}

    def evaluate(self, frame: Frame, dets: list[Detection], mem: Memory) -> list[Alert]:
        alerts: list[Alert] = []
        for r in self.rules:
            for message, rec, entity_id in r.fn(frame, dets, mem):
                key = (r.rule_id, entity_id or frame.telemetry.zone)
                last = self._last.get(key)
                if last is not None and frame.ts - last < COOLDOWN:
                    continue
                self._last[key] = frame.ts
                alerts.append(Alert(r.rule_id, r.severity, frame.ts, frame.telemetry.zone, message, rec,
                                    [frame.frame_id], entity_id))
        return sorted(alerts, key=lambda a: SEVERITY_ORDER[a.severity])
