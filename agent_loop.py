"""Tool-using analyst agent for follow-up questions.

The LLM decides which tool to call next (search the frame index, read an entity's history, list
alerts or incidents...), sees the result, and repeats until it can answer. It is a small ReAct loop
built on the provider-neutral ``client.json`` call, so it works with Gemini, OpenAI or Claude.
Every step is recorded so the dashboard can show the agent's reasoning trail.
If the LLM fails at any point, the caller falls back to the deterministic Q&A router.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from incidents import build_incidents
from models import ZONES
from rules import is_night

MAX_STEPS = 5

TOOLS = {
    "search_detections": "Detections filtered by any of: obj (word such as truck, person, package, blue, F150), "
                         "zone, start/end (HH:MM). Returns time, zone, label, action, entity.",
    "search_frames": "Full-text search over frame descriptions: text, optional zone, start/end (HH:MM).",
    "list_alerts": "Alerts, optionally filtered by severity, zone, night_only ('true').",
    "list_incidents": "Correlated incidents (grouped alerts) with risk score 0-100 and narrative.",
    "entity_history": "Every sighting of one remembered entity: entity (id such as VEH-02, or a label such as F150).",
    "list_entities": "All remembered entities (cross-frame memory), optionally obj_type (person, vehicle, package...).",
    "day_stats": "Counts of frames, detections, entities and alerts, and the time span covered.",
}

STEP_PROMPT = """You are a drone security analyst agent answering a property owner's question about one day of
drone patrol data. You cannot see the data directly: call tools to look things up.

Tools:
{tools}

Zones: {zones}

Question: {question}

Steps so far:
{history}

Decide the next step. Either call ONE tool (action = tool name, fill only the args it needs, others null), or,
when you have enough evidence, set action = "final_answer" and write the answer: 1-4 sentences, cite times
(HH:MM) and entity ids, no speculation beyond the tool results. Use at most {max_steps} tool calls."""

ARG_NAMES = ["obj", "zone", "start", "end", "text", "severity", "entity", "obj_type", "night_only"]
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": list(TOOLS) + ["final_answer"]},
        "args": {"type": "object", "properties": {k: {"type": ["string", "null"]} for k in ARG_NAMES},
                 "required": ARG_NAMES, "additionalProperties": False},
        "answer": {"type": ["string", "null"]},
    },
    "required": ["thought", "action", "args", "answer"],
    "additionalProperties": False,
}


@dataclass
class AgentRun:
    answer: str
    steps: list[dict] = field(default_factory=list)  # {"thought", "action", "args", "result"}
    ok: bool = True


class ToolAgent:
    def __init__(self, agent, client):
        self.agent = agent
        self.client = client

    # ------------------------------------------------------------------ tools
    def _t(self, hm: str | None) -> datetime | None:
        if not hm:
            return None
        try:
            h, m = map(int, hm.strip()[:5].split(":"))
            return self.agent._day() + timedelta(hours=h, minutes=m)
        except Exception:
            return None

    def _zone(self, z: str | None) -> str | None:
        if not z:
            return None
        z = z.lower().strip()
        for k, v in ZONES.items():
            if z in (k, k.replace("_", " "), v["label"].lower()):
                return k
        return next((k for k in ZONES if z.split()[0] in k), None)

    def run_tool(self, name: str, a: dict) -> list | dict:
        ag, idx = self.agent, self.agent.index
        start, end, zone = self._t(a.get("start")), self._t(a.get("end")), self._zone(a.get("zone"))
        if end:
            end += timedelta(seconds=59)  # make "end" inclusive of that minute
        if name == "search_detections":
            rows = idx.query_detections(obj=a.get("obj") or None, start=start, end=end, zone=zone)
            return [{"time": r["ts"][11:16], "zone": r["zone"], "label": r["label"], "action": r["action"],
                     "entity": r["entity_id"]} for r in rows][:40]
        if name == "search_frames":
            rows = idx.query_frames(start=start, end=end, zone=zone, text=a.get("text") or None)
            return [{"time": r["ts"][11:16], "zone": r["zone"], "description": r["description"]} for r in rows][:30]
        if name == "list_alerts":
            rows = idx.query_alerts(severity=a.get("severity") or None, start=start, end=end)
            if zone:
                rows = [r for r in rows if r["zone"] == zone]
            if str(a.get("night_only") or "").lower() == "true":
                rows = [r for r in rows if is_night(datetime.fromisoformat(r["ts"]))]
            return [{"time": r["ts"][11:16], "severity": r["severity"], "rule": r["rule_id"], "zone": r["zone"],
                     "message": r["message"], "entity": r["entity_id"]} for r in rows]
        if name == "list_incidents":
            return [{"id": i.incident_id, "risk": i.risk, "title": i.title, "start": f"{i.start:%H:%M}",
                     "end": f"{i.end:%H:%M}", "narrative": i.narrative}
                    for i in build_incidents(ag.alerts, ag.memory)]
        if name == "entity_history":
            q = (a.get("entity") or "").lower()
            ents = [e for e in ag.memory.entities.values() if q and (q == e.entity_id.lower() or q in e.label.lower())]
            return [{"entity": e.entity_id, "label": e.label, "gate_entries": e.entries, "visits": e.visits(),
                     "sightings": [{"time": f"{x.ts:%H:%M}", "zone": x.zone, "action": x.action} for x in e.sightings]}
                    for e in ents[:5]] or {"error": f"no entity matches '{q}'"}
        if name == "list_entities":
            t = (a.get("obj_type") or "").lower()
            return [{"entity": e.entity_id, "type": e.obj_type, "label": e.label, "sightings": len(e.sightings),
                     "first": f"{e.first_seen:%H:%M}", "last": f"{e.last_seen:%H:%M}", "gate_entries": e.entries}
                    for e in ag.memory.entities.values() if not t or e.obj_type == t]
        if name == "day_stats":
            st = ag.stats()
            if ag.results:
                st["span"] = f"{ag.results[0].frame.ts:%H:%M}-{ag.results[-1].frame.ts:%H:%M}"
            return st
        return {"error": f"unknown tool {name}"}

    # ------------------------------------------------------------------ loop
    def ask(self, question: str) -> AgentRun:
        steps: list[dict] = []
        tools = "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
        zones = ", ".join(ZONES)
        for _ in range(MAX_STEPS + 1):
            history = "\n".join(
                f"{i+1}. thought: {s['thought']}\n   call: {s['action']}({json.dumps(s['args'])})\n"
                f"   result: {json.dumps(s['result'])[:1800]}" for i, s in enumerate(steps)) or "(none yet)"
            prompt = STEP_PROMPT.format(tools=tools, zones=zones, question=question, history=history,
                                        max_steps=MAX_STEPS)
            if len(steps) >= MAX_STEPS:
                prompt += "\nYou have used all tool calls: give the final_answer now."
            try:
                step = self.client.json(prompt, STEP_SCHEMA)
            except Exception as e:
                return AgentRun(f"(agent error: {type(e).__name__})", steps, ok=False)
            action = step.get("action")
            if action == "final_answer" or len(steps) > MAX_STEPS:
                return AgentRun((step.get("answer") or "").strip() or "No answer.", steps, ok=bool(step.get("answer")))
            args = {k: v for k, v in (step.get("args") or {}).items() if v not in (None, "", "null")}
            result = self.run_tool(action, args)
            steps.append({"thought": step.get("thought", ""), "action": action, "args": args, "result": result})
        return AgentRun("No answer within the step limit.", steps, ok=False)
