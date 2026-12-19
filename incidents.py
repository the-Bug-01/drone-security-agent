"""Incident correlation: groups related alerts into incidents with a risk score and a narrative.

A guard does not want ten separate alerts for one break-in. Alerts are linked when they share an
entity, or happen in the same or neighbouring zone within INCIDENT_GAP of each other. Each
incident gets a 0-100 risk score and a short narrative built from the alerts and the frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from models import ZONES, Alert

INCIDENT_GAP = timedelta(minutes=20)
SAFETY_RULES = {"low_battery", "geofence_altitude", "high_wind"}
SEV_POINTS = {"critical": 60, "high": 25, "medium": 10, "low": 5}
SEV_ORDER = ["critical", "high", "medium", "low"]
# Zones an intruder can move between within minutes.
NEIGHBOURS = {
    "north_fence": {"backyard", "garage"}, "backyard": {"north_fence", "loading_bay"},
    "main_gate": {"parking_lot", "office_entrance"}, "parking_lot": {"main_gate", "garage"},
    "garage": {"parking_lot", "north_fence"}, "loading_bay": {"backyard"}, "office_entrance": {"main_gate"},
}


@dataclass
class Incident:
    incident_id: str
    category: str  # security | safety
    alerts: list[Alert] = field(default_factory=list)
    narrative: str = ""

    @property
    def start(self) -> datetime:
        return min(a.ts for a in self.alerts)

    @property
    def end(self) -> datetime:
        return max(a.ts for a in self.alerts)

    @property
    def zones(self) -> list[str]:
        return list(dict.fromkeys(a.zone for a in sorted(self.alerts, key=lambda a: a.ts)))

    @property
    def entities(self) -> list[str]:
        return sorted({a.entity_id for a in self.alerts if a.entity_id})

    @property
    def severity(self) -> str:
        return min((a.severity for a in self.alerts), key=SEV_ORDER.index)

    @property
    def risk(self) -> int:
        score = max(SEV_POINTS[a.severity] for a in self.alerts)
        score += 8 * (len({a.rule_id for a in self.alerts}) - 1)  # several different signals = more certain
        score += 5 * max(0, len(self.entities) - 1)
        if any(a.ts.hour >= 22 or a.ts.hour < 5 for a in self.alerts):
            score += 15
        if len(self.zones) > 1:
            score += 10  # movement across zones
        return min(100, score)

    @property
    def title(self) -> str:
        rules = {a.rule_id for a in self.alerts}
        place = " → ".join(ZONES[z]["label"] for z in self.zones)
        if "perimeter_breach" in rules:
            kind = "Perimeter breach"
        elif "night_vehicle" in rules:
            kind = "Night vehicle intrusion"
        elif "loitering" in rules:
            kind = "Loitering"
        elif "night_restricted_person" in rules:
            kind = "Night trespass"
        elif self.category == "safety":
            kind = "Drone safety"
        elif "repeat_vehicle" in rules:
            kind = "Repeat vehicle"
        else:
            kind = self.alerts[0].rule_id.replace("_", " ").capitalize()
        return f"{kind} · {place}"

    def template_narrative(self, memory=None) -> str:
        span = f"{self.start:%H:%M}" + (f"–{self.end:%H:%M}" if self.end != self.start else "")
        msgs = list(dict.fromkeys(a.message for a in sorted(self.alerts, key=lambda a: a.ts)))
        recs = list(dict.fromkeys(a.recommendation for a in self.alerts))
        trail = ""
        if memory is not None:  # follow the entities through memory, beyond the alert frames
            moves = []
            for eid in self.entities:
                ent = memory.entities.get(eid)
                if not ent:
                    continue
                later = [x for x in ent.sightings if self.end < x.ts <= self.end + INCIDENT_GAP]
                moves += [f"{ent.label} next seen at {ZONES[x.zone]['label']} {x.ts:%H:%M}" + (f" ({x.action})" if x.action else "") for x in later[-1:]]
            if moves:
                trail = ". Memory: " + "; ".join(moves)
        return f"{span}: " + "; ".join(msgs) + trail + ". Recommended: " + recs[0]


def _linked(a: Alert, inc: Incident) -> bool:
    if a.ts - inc.end > INCIDENT_GAP:
        return False
    if a.entity_id and a.entity_id in inc.entities:
        return True
    last_zone = inc.zones[-1]
    return a.zone == last_zone or a.zone in NEIGHBOURS.get(last_zone, set())


def build_incidents(alerts: list[Alert], memory=None) -> list[Incident]:
    incidents: list[Incident] = []
    open_sec: list[Incident] = []
    for a in sorted(alerts, key=lambda a: a.ts):
        if a.rule_id in SAFETY_RULES:
            incidents.append(Incident(f"INC-{len(incidents)+1:02d}", "safety", [a]))
            continue
        target = next((i for i in reversed(open_sec) if _linked(a, i)), None)
        if target is None:
            target = Incident(f"INC-{len(incidents)+1:02d}", "security")
            incidents.append(target)
            open_sec.append(target)
        target.alerts.append(a)
    for inc in incidents:
        inc.narrative = inc.template_narrative(memory)
    return sorted(incidents, key=lambda i: (-i.risk, i.start))


NARRATIVE_PROMPT = """You are a security analyst writing for a property owner. For each incident below, write
2 sentences: what happened (with times, who/what, where it moved) and the single most important action.
Use only the facts given. Return JSON: {{"incidents": [{{"id": "INC-01", "narrative": "..."}}]}}

{items}"""

NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {"incidents": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "narrative": {"type": "string"}},
        "required": ["id", "narrative"], "additionalProperties": False}}},
    "required": ["incidents"], "additionalProperties": False,
}


def llm_narratives(incidents: list[Incident], client, frame_text: dict[int, str]) -> int:
    """Rewrite narratives with the LLM in ONE request. Returns how many were updated (0 on failure)."""
    items = []
    for inc in incidents:
        frames = sorted({fid for a in inc.alerts for fid in a.frame_ids})
        items.append(f"{inc.incident_id} (risk {inc.risk}, {inc.title}):\n"
                     + "\n".join(f"  alert {a.ts:%H:%M} [{a.severity}] {a.message}" for a in inc.alerts)
                     + "\n" + "\n".join(f"  frame: {frame_text.get(f, '')}" for f in frames))
    try:
        data = client.json(NARRATIVE_PROMPT.format(items="\n\n".join(items)), NARRATIVE_SCHEMA)
    except Exception:
        return 0
    by_id = {x.get("id"): x.get("narrative", "") for x in data.get("incidents", [])}
    n = 0
    for inc in incidents:
        if by_id.get(inc.incident_id):
            inc.narrative = by_id[inc.incident_id].strip()
            n += 1
    return n
