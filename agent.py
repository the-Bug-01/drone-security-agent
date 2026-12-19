r"""The Drone Security Analyst Agent: the pipeline that ties every stage together.

    frame + telemetry -> extract objects -> update memory (re-identify) -> rules -> index + logs
                                                                     \-> summary / Q&A over index + memory
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from extractor import LLMExtractor, RuleExtractor
from index import FrameIndex
from llm import LLMClient
from memory import Memory
from models import ZONES, Alert, Detection, Frame, LogEntry
from rules import RuleEngine, SEVERITY_ORDER, is_night, zlabel

ACTION_VERB = {
    "entering": "entering", "exiting": "leaving", "parked": "parked", "lingering": "still", "loitering": "loitering",
    "climbing": "climbing", "running": "running", "walking": "walking", "unloading": "unloading",
    "carrying": "carrying a package", "unattended": "left unattended", "open": "left open", "carried": "being carried",
}


@dataclass
class FrameResult:
    frame: Frame
    detections: list[Detection]
    alerts: list[Alert]
    logs: list[LogEntry]


@dataclass
class Answer:
    text: str
    rows: list[dict] = field(default_factory=list)
    tool: str = ""


class SecurityAgent:
    def __init__(self, llm: LLMClient | None = None, use_llm_extraction: bool = True, db_path: str = ":memory:"):
        self.llm = llm
        self.extractor = LLMExtractor(llm) if (llm and use_llm_extraction) else RuleExtractor()
        self.memory = Memory()
        self.rules = RuleEngine()
        self.index = FrameIndex(db_path)
        self.results: list[FrameResult] = []
        self.alerts: list[Alert] = []
        self.logs: list[LogEntry] = []

    # ------------------------------------------------------------------ pipeline
    def process(self, frame: Frame, dets: list[Detection] | None = None) -> FrameResult:
        if dets is None:
            dets = self.extractor.extract(frame.description)
        self.memory.observe(frame, dets)
        alerts = self.rules.evaluate(frame, dets, self.memory)
        logs = [LogEntry(frame.ts, frame.frame_id, frame.telemetry.zone, self._log_line(frame, d), d.entity_id)
                for d in dets]
        self.index.add_frame(frame, dets, "; ".join(l.text for l in logs))
        self.index.add_alerts(alerts)
        res = FrameResult(frame, dets, alerts, logs)
        self.results.append(res)
        self.alerts += alerts
        self.logs += logs
        return res

    def run(self, frames: list[Frame]) -> list[FrameResult]:
        """Process frames in time order. Extraction is stateless, so with an LLM backend it is
        batched (many frames per request); memory, rules and indexing stay strictly sequential."""
        if isinstance(self.extractor, LLMExtractor) and len(frames) > 1:
            all_dets = self.extractor.extract_many([f.description for f in frames])
            return [self.process(f, d) for f, d in zip(frames, all_dets)]
        return [self.process(f) for f in frames]

    @staticmethod
    def _log_line(frame: Frame, d: Detection) -> str:
        verb = ACTION_VERB.get(d.action or "", "spotted")
        label = d.label[0].upper() + d.label[1:]
        return f"{label} {verb} at {zlabel(frame.telemetry.zone).lower()}, {frame.ts:%H:%M}."

    # ------------------------------------------------------------------ summaries
    def stats(self) -> dict:
        sev = {s: sum(1 for a in self.alerts if a.severity == s) for s in SEVERITY_ORDER}
        return {
            "frames": len(self.results),
            "detections": sum(len(r.detections) for r in self.results),
            "entities": len(self.memory.entities),
            "alerts": len(self.alerts),
            **{f"alerts_{k}": v for k, v in sev.items()},
        }

    def template_summary(self) -> str:
        if not self.results:
            return "No frames processed yet."
        crit = [a for a in self.alerts if a.severity in ("critical", "high")]
        vehicles = sorted(self.memory.by_type("vehicle"), key=lambda e: -len(e.sightings))
        people = self.memory.by_type("person")
        v_part = (f"{vehicles[0].label} was the most frequent vehicle ({len(vehicles[0].sightings)} sightings"
                  + (f", {vehicles[0].entries} gate entr{'y' if vehicles[0].entries == 1 else 'ies'}" if vehicles[0].entries else "") + ")") if vehicles else "no vehicles were seen"
        top = sorted(crit, key=lambda a: (SEVERITY_ORDER[a.severity], a.ts))[:2]
        t_part = "; ".join(a.message if a.ts.strftime("%H:%M") in a.message else f"{a.message} ({a.ts:%H:%M})" for a in top) if top else "no serious incidents"
        span = f"{self.results[0].frame.ts:%H:%M}-{self.results[-1].frame.ts:%H:%M}"
        return (f"Across {len(self.results)} frames ({span}) the drone tracked {len(people)} people and "
                f"{len(vehicles)} vehicles; {v_part}, and {len(crit)} high-priority alerts were raised, "
                f"led by: {t_part}.")

    def summary(self) -> str:
        """One-sentence summary of the whole video (LLM if configured, template otherwise)."""
        if self.llm:
            try:
                ctx = self._context(max_logs=120)
                return self.llm.text(
                    "Write ONE sentence (max 45 words) summarising this drone security video for the property "
                    "owner. Mention the most important incidents with times and any recurring vehicle.\n\n" + ctx)
            except Exception:
                pass
        return self.template_summary()

    def recommendations(self) -> list[str]:
        """Property-level recommendations derived from the day's alert pattern."""
        recs = []
        by_rule: dict[str, list[Alert]] = {}
        for a in self.alerts:
            by_rule.setdefault(a.rule_id, []).append(a)
        zones_at_night = sorted({zlabel(a.zone) for a in by_rule.get("night_restricted_person", [])})
        if "perimeter_breach" in by_rule:
            recs.append("Perimeter breach detected: inspect the north fence for damage and add a sensor/camera there.")
        if zones_at_night:
            recs.append(f"Night activity in {', '.join(zones_at_night)}: add an extra patrol between 22:00 and 03:00.")
        if "loitering" in by_rule:
            recs.append("Loitering at the main gate: review gate footage and consider a two-way speaker at the keypad.")
        if "repeat_vehicle" in by_rule:
            names = sorted({self.memory.entities[a.entity_id].label for a in by_rule["repeat_vehicle"] if a.entity_id})
            recs.append(f"Confirm {', '.join(names)} is on the authorised-vehicle list (multiple entries today).")
        if "low_battery" in by_rule or "high_wind" in by_rule:
            recs.append("Drone safety events occurred: check battery health and the weather-abort thresholds.")
        if "door_open_night" in by_rule or "unattended_package" in by_rule:
            recs.append("Facilities follow-ups: doors left open and unattended packages need a closing checklist.")
        return recs or ["No action needed: routine day."]

    def _context(self, max_logs: int = 80) -> str:
        lines = ["ENTITIES (cross-frame memory):"] + [f"- {e.entity_id} {s}" for e, s in
                                                     ((e, e.summary()) for e in self.memory.entities.values())]
        lines += ["ALERTS:"] + [f"- {a.ts:%H:%M} [{a.severity}] {a.message}" for a in self.alerts]
        lines += ["LOGS:"] + [f"- {l.text}" for l in self.logs[-max_logs:]]
        return "\n".join(lines)

    # ------------------------------------------------------------------ Q&A
    def ask(self, question: str) -> Answer:
        """Answer a follow-up question. Retrieval is deterministic (SQL over the index + memory);
        the LLM, when configured, only phrases the answer from the retrieved facts."""
        base = self._answer_offline(question)
        if self.llm:
            try:
                facts = "\n".join(str({k: r[k] for k in r if k in ("ts", "zone", "label", "action", "message",
                                                                    "description", "entity_id", "severity")})
                                  for r in base.rows[:60])
                text = self.llm.text(
                    f"Question from the property owner: {question}\n\nRetrieved records ({base.tool}):\n{facts}\n\n"
                    f"Draft answer from the rule-based engine: {base.text}\n\nFull context:\n{self._context(60)}",
                    system="You are a drone security analyst. Answer in 1-4 sentences using only the records and "
                           "context given. Cite times (HH:MM). If the data does not contain the answer, say so.")
                return Answer(text, base.rows, base.tool + " + LLM")
            except Exception:
                pass
        return base

    def _answer_offline(self, q: str) -> Answer:
        ql = q.lower()
        start, end = parse_time_window(ql, self._day())
        zone = next((z for z in ZONES if z.replace("_", " ") in ql or ZONES[z]["label"].lower() in ql), None)
        obj = parse_object(ql)
        night_only = "night" in ql and start is None

        def nightf(rows):
            return [r for r in rows if not night_only or is_night(datetime.fromisoformat(r["ts"]))]

        if re.search(r"summar|what happened|overview|recap", ql) and not (obj or zone or start or night_only):
            return Answer(self.template_summary(), [], "summary")
        if re.search(r"incident|most serious|worst|riskiest|highest risk", ql):
            from incidents import build_incidents
            incs = build_incidents(self.alerts, self.memory)
            if not incs:
                return Answer("No incidents today.", [], "incidents")
            top = incs[0]
            rows = [{"id": i.incident_id, "risk": i.risk, "title": i.title, "narrative": i.narrative} for i in incs]
            return Answer(f"Most serious: {top.incident_id} {top.title} (risk {top.risk}). {top.narrative}", rows, "incidents")
        if re.search(r"recommend|what should|advice|action", ql):
            return Answer(" ".join(self.recommendations()), [], "recommendations")
        if "alert" in ql or "suspicious" in ql:
            rows = nightf(self.index.query_alerts(start=start, end=end))
            if zone:
                rows = [r for r in rows if r["zone"] == zone]
            if not rows:
                return Answer("No alerts match that.", [], "alerts")
            txt = f"{len(rows)} alert(s): " + "; ".join(f"{r['ts'][11:16]} [{r['severity']}] {r['message']}" for r in rows[:8])
            return Answer(txt, rows, "alerts")
        if re.search(r"what (objects|things)|which objects|what did .* see|list (all )?objects|what was (in|seen)", ql):
            rows = self.index.object_counts()
            txt = "Objects seen: " + ", ".join(f"{r['label']} ({r['sightings']}x)" for r in rows[:15]) + "."
            return Answer(txt, rows, "object_counts")
        if obj or zone or start or night_only:
            rows = nightf(self.index.query_detections(obj=obj, start=start, end=end, zone=zone))
            if not rows and (zone or start or night_only) and not obj:
                rows = nightf(self.index.query_frames(start=start, end=end, zone=zone))
                if not rows:
                    return Answer("No frames in that window.", [], "frames")
                return Answer(f"{len(rows)} frame(s): " + "; ".join(f"{r['ts'][11:16]} {r['description']}" for r in rows[:8]),
                              rows, "frames")
            if not rows:
                return Answer(f"No {obj or 'matching'} events found" + (" in that window." if start else "."), [], "detections")
            ents = sorted({r["entity_id"] for r in rows if r["entity_id"]})
            if re.search(r"how many|count|times|twice", ql):
                entries = [self.memory.entities[e] for e in ents if self.memory.entities[e].entries]
                extra = (" Gate entries: " + ", ".join(f"{e.label} {e.entries}x" for e in entries) + ".") if entries else ""
                return Answer(f"{len(rows)} sighting(s) of {len(ents)} distinct {obj or 'object'}(s).{extra}", rows, "count")
            if q.lower().startswith("when"):
                txt = ", ".join(sorted({r["ts"][11:16] for r in rows}))
                return Answer(f"{(obj or 'It').capitalize()} seen at: {txt}.", rows, "when")
            txt = f"{len(rows)} event(s): " + "; ".join(
                f"{r['ts'][11:16]} {r['label']} {ACTION_VERB.get(r['action'] or '', 'seen')} at {zlabel(r['zone'])}"
                for r in rows[:10]) + ("..." if len(rows) > 10 else "")
            return Answer(txt, rows, "detections")
        rows = self.index.query_frames(text=q)
        if rows:
            return Answer(f"Full-text search found {len(rows)} frame(s): " +
                          "; ".join(f"{r['ts'][11:16]} {r['description']}" for r in rows[:6]), rows, "full_text")
        return Answer("I could not map that question to the index. Try 'show all truck events', "
                      "'alerts at night', or 'what happened between 22:00 and 23:59'.", [], "none")

    def _day(self) -> datetime:
        d = self.results[0].frame.ts if self.results else datetime.now()
        return d.replace(hour=0, minute=0, second=0, microsecond=0)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self) -> dict:
        """Score detections and alerts against the simulator's ground truth."""
        tp = fp = fn = 0
        a_tp = a_fp = a_fn = 0
        misses, false_alarms = [], []
        for r in self.results:
            truth_types = [t.split(":")[0] for t in r.frame.truth_objects]
            pred_types = [d.obj_type for d in r.detections]
            for t in set(truth_types) | set(pred_types):
                if t in truth_types and t in pred_types:
                    tp += 1
                elif t in pred_types:
                    fp += 1
                else:
                    fn += 1
            truth_a = set(r.frame.truth_alerts)
            pred_a = {a.rule_id for a in r.alerts}
            a_tp += len(truth_a & pred_a)
            for x in pred_a - truth_a:
                a_fp += 1; false_alarms.append(f"{r.frame.ts:%H:%M} {x}")
            for x in truth_a - pred_a:
                a_fn += 1; misses.append(f"{r.frame.ts:%H:%M} {x}")

        def prf(tp_, fp_, fn_):
            p = tp_ / (tp_ + fp_) if tp_ + fp_ else 1.0
            rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 1.0
            return round(p, 3), round(rc, 3)
        dp, dr = prf(tp, fp, fn)
        ap, ar = prf(a_tp, a_fp, a_fn)
        return {"detection_precision": dp, "detection_recall": dr, "alert_precision": ap, "alert_recall": ar,
                "missed_alerts": misses, "extra_alerts": false_alarms}


# ---------------------------------------------------------------------- question parsing helpers
def parse_time_window(q: str, day: datetime) -> tuple[datetime | None, datetime | None]:
    times = re.findall(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", q)
    parsed = []
    for h, m, ap in times:
        if not (m or ap):
            continue
        h = int(h) % 24
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        parsed.append(day + timedelta(hours=h, minutes=int(m or 0)))
    if len(parsed) >= 2:
        return min(parsed[:2]), max(parsed[:2])
    if len(parsed) == 1:
        if "after" in q or "since" in q:
            return parsed[0], day + timedelta(days=1)
        if "before" in q:
            return day, parsed[0]
        return parsed[0] - timedelta(minutes=15), parsed[0] + timedelta(minutes=15)
    if "midnight" in q:
        return day, day + timedelta(hours=1)
    if "morning" in q:
        return day + timedelta(hours=5), day + timedelta(hours=12)
    if "afternoon" in q:
        return day + timedelta(hours=12), day + timedelta(hours=17)
    if "evening" in q:
        return day + timedelta(hours=17), day + timedelta(hours=22)
    return None, None


OBJECT_WORDS = ["hoodie", "backpack", "flashlight", "hi-vis", "uniform", "f150", "f-150", "ford", "truck", "pickup",
                "suv", "sedan", "van", "car", "vehicle", "dog", "cat", "animal", "package", "parcel", "door",
                "people", "person", "intruder", "blue", "red", "black", "white", "silver"]


def parse_object(q: str) -> str | None:
    for w in OBJECT_WORDS:
        if re.search(rf"\b{re.escape(w)}s?\b", q):
            return {"f-150": "f150", "pickup": "truck", "intruder": "person", "parcel": "package",
                    "hoodie": "dark hoodie"}.get(w, w)
    return None
