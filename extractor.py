"""Object and event extraction from frame descriptions.

Two interchangeable backends share one interface, ``extract(text) -> list[Detection]``:

* ``RuleExtractor``: an offline vocabulary/regex parser. Free, deterministic, instant.
* ``LLMExtractor``: asks an LLM for structured JSON. Handles phrasing the
  vocabulary misses; falls back to the rule extractor on any error.
"""
from __future__ import annotations

import json
import re
import time
from typing import Protocol

from models import Detection

COLORS = ["blue", "red", "white", "black", "silver", "grey", "gray", "green", "yellow", "orange", "brown", "dark"]
MAKES = {"ford": "Ford", "toyota": "Toyota", "honda": "Honda", "tesla": "Tesla", "chevrolet": "Chevrolet",
         "chevy": "Chevrolet", "bmw": "BMW", "mahindra": "Mahindra", "tata": "Tata", "hyundai": "Hyundai",
         "maruti": "Maruti", "nissan": "Nissan"}
MODELS = {r"f-?150": ("F150", "Ford", "truck"), r"camry": ("Camry", "Toyota", "sedan"),
          r"model\s?3": ("Model 3", "Tesla", "sedan"), r"civic": ("Civic", "Honda", "sedan"),
          r"scorpio": ("Scorpio", "Mahindra", "suv"), r"nexon": ("Nexon", "Tata", "suv")}
VEHICLE_WORDS = {"pickup truck": "truck", "pickup": "truck", "box truck": "truck", "truck": "truck",
                 "sedan": "sedan", "suv": "suv", "van": "van", "motorcycle": "motorcycle", "motorbike": "motorcycle",
                 "bike": "motorcycle", "car": "car", "cars": "car", "jeep": "suv", "bus": "bus"}
PERSON_WORDS = ["person", "people", "man", "woman", "men", "women", "individual", "figure", "courier",
                "driver", "worker", "workers", "intruder", "guard", "visitor"]
ANIMAL_WORDS = ["dog", "cat", "deer", "fox", "cow", "monkey", "bird"]
PACKAGE_WORDS = ["package", "parcel", "box", "boxes", "bag left", "cardboard"]
PERSON_ATTRS = ["dark hoodie", "hi-vis vest", "hi-vis vests", "uniform", "red jacket", "backpack", "flashlight", "mask"]
ACTIONS = [  # (regex, normalized action) - order matters, first match wins
    (r"climb", "climbing"), (r"loiter|pacing|lingering|hanging around", "loitering"),
    (r"\bstanding\b|waiting|still at|still near|remains|still sitting|looking at", "lingering"),
    (r"enter|arriv|pulling in|coming in", "entering"), (r"exit|leav|depart|walks away|driving off", "exiting"),
    (r"unload", "unloading"), (r"run|sprint", "running"), (r"carry", "carrying"),
    (r"parked|stopped|docked", "parked"), (r"walk|wander|crossing", "walking"),
]
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "several": 3, "a group of": 4}
ROUTINE_NEGATIONS = re.compile(r"\b(no|nobody|empty|clear|nothing)\b")


def _action(text: str) -> str | None:
    for pat, act in ACTIONS:
        if re.search(pat, text):
            return act
    return None


def _count_before(text: str, word: str) -> int:
    m = re.search(r"(\w+(?: of)?)\s+" + re.escape(word), text)
    if m:
        w = m.group(1)
        if w.isdigit():
            return int(w)
        return NUMBER_WORDS.get(w, 1)
    return 1


def _vehicle_action(t: str) -> str | None:
    for pat, act in [(r"enter|arriv|pulling in", "entering"), (r"exit|leav|depart|driving off", "exiting"),
                     (r"parked|stopped|docked|unloading", "parked"), (r"still|remains", "lingering")]:
        if re.search(pat, t):
            return act
    return None


class Extractor(Protocol):
    name: str
    def extract(self, text: str) -> list[Detection]: ...


class RuleExtractor:
    name = "rules (offline)"

    def extract(self, text: str) -> list[Detection]:
        t = text.lower()
        dets: list[Detection] = []
        action = _action(t)

        # Vehicles: explicit model > make > class word
        vehicle: Detection | None = None
        for pat, (model, make, vclass) in MODELS.items():
            if re.search(pat, t):
                vehicle = Detection("vehicle", "", make=make, model=model, vehicle_class=vclass)
                break
        if vehicle is None:
            make = next((MAKES[k] for k in MAKES if re.search(rf"\b{k}\b", t)), None)
            vclass = next((v for k, v in VEHICLE_WORDS.items() if re.search(rf"\b{k}\b", t)), None)
            if make or vclass:
                vehicle = Detection("vehicle", "", make=make, vehicle_class=vclass or "car")
        if vehicle is not None and not re.search(r"\bno (trucks|cars|vehicles)\b", t):
            color = next((c for c in COLORS if c != "dark" and re.search(rf"\b{c}\b", t)), None)
            vehicle.color = "grey" if color == "gray" else color
            vehicle.action = _vehicle_action(t)
            if "headlights off" in t or "lights off" in t:
                vehicle.attributes.append("lights off")
            if re.search(r"\b(three|two|several) parked cars\b|\bparked cars\b", t):
                vehicle.count = _count_before(t, "parked cars")
            vehicle.label = _label(vehicle)
            dets.append(vehicle)

        # People (skip "nobody", "no people")
        pw = next((w for w in PERSON_WORDS if re.search(rf"(?<!\bno )\b{w}\b", t)), None)
        if pw and not re.search(r"\bno (people|person|one)\b|\bnobody\b", t):
            attrs = sorted({a.replace("vests", "vest") for a in PERSON_ATTRS if a in t})
            count = _count_before(t, pw) if pw in {"people", "men", "women", "workers"} else 1
            p_action = action
            if p_action == "parked":
                p_action = "walking" if "walk" in t else None
            label = ("people" if count > 1 else "person") + (f" ({', '.join(attrs)})" if attrs else "")
            dets.append(Detection("person", label, action=p_action, attributes=attrs, count=count))

        aw = next((w for w in ANIMAL_WORDS if re.search(rf"\b{w}\b", t)), None)
        if aw:
            dets.append(Detection("animal", aw, action=action))

        tp = t.replace("box truck", "truck")
        if any(re.search(rf"\b{w}\b", tp) for w in PACKAGE_WORDS):
            state = "unattended" if re.search(r"left|unattended|remains|still sitting|nobody", t) else "carried"
            dets.append(Detection("package", "package", action=state))

        if re.search(r"door (left )?open|shutter(s)? open|gate (left )?open", t):
            where = "garage door" if "garage" in t else ("gate" if "gate" in t else "door")
            dets.append(Detection("door", where, action="open"))
        return dets


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "obj_type": {"type": "string", "enum": ["person", "vehicle", "animal", "package", "door"]},
                    "color": {"type": ["string", "null"]},
                    "make": {"type": ["string", "null"]},
                    "model": {"type": ["string", "null"]},
                    "vehicle_class": {"type": ["string", "null"]},
                    "action": {"type": ["string", "null"], "enum": [
                        "entering", "exiting", "parked", "lingering", "loitering", "climbing", "running",
                        "walking", "unloading", "carrying", "unattended", "open", None]},
                    "attributes": {"type": "array", "items": {"type": "string"}},
                    "count": {"type": "integer"},
                },
                "required": ["obj_type", "color", "make", "model", "vehicle_class", "action", "attributes", "count"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["objects"],
    "additionalProperties": False,
}

EXTRACTION_PROMPT = """You analyse frame descriptions from a security drone patrolling a warehouse campus.
For EACH frame, list every physical object that is actually present (ignore things described as absent,
e.g. "no people", "nobody visible").
Rules:
- obj_type: person, vehicle, animal, package, or door (doors/gates/shutters only when left open or up).
- Vehicles: lowercase basic colour (navy -> blue); make and model in normal capitalisation (Ford F-150 -> make
  "Ford", model "F150"); vehicle_class one of truck, sedan, suv, van, car, motorcycle, bus (pickup -> truck,
  hatchback -> car).
- action, choose one: entering, exiting, parked, lingering, loitering, climbing, running, walking, unloading,
  carrying, unattended, open. Lurking/pacing/hanging around -> loitering. Scaling a wall or fence -> climbing.
  Idling or stopped -> parked. A package left behind -> unattended. Arrives/rolls in -> entering.
- attributes: short visual cues that help re-identify the object later, from this list when they apply:
  "dark hoodie", "backpack", "flashlight", "hi-vis vest", "uniform", "red jacket", "lights off".
  (hooded -> "dark hoodie", torch -> "flashlight", headlights off -> "lights off").
- count: how many of that object (default 1). Use null for unknown fields.
Return one entry per frame with the same frame number.

Frames:
{frames}"""

OBJECT_SCHEMA = EXTRACTION_SCHEMA["properties"]["objects"]["items"]
BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"frame": {"type": "integer"}, "objects": {"type": "array", "items": OBJECT_SCHEMA}},
                "required": ["frame", "objects"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["frames"],
    "additionalProperties": False,
}


_SHARED_CACHE: dict[str, dict[str, list[Detection]]] = {}  # per model label, survives dashboard reruns


class LLMExtractor:
    """LLM-backed extractor.

    * Batches many frames into one request (free-tier rate limits are ~10 requests/minute, and batching
      cuts cost and latency roughly by the batch size).
    * Caches by description, so repeated routine frames and re-runs cost nothing.
    * Falls back to the rule extractor for any frame the LLM fails on, and records that it did.
    """

    BATCH = 60
    RATE_LIMIT_WAITS = (20, 40)  # seconds to wait on HTTP 429 before retrying a batch

    def __init__(self, client):
        self.client = client
        self.name = f"LLM ({client.label})"
        self.fallback = RuleExtractor()
        self.failures = 0
        self.calls = 0
        self.last_error = ""
        self.cache = _SHARED_CACHE.setdefault(client.label, {})

    def extract(self, text: str) -> list[Detection]:
        return self.extract_many([text])[0]

    def extract_many(self, texts: list[str]) -> list[list[Detection]]:
        todo = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for i in range(0, len(todo), self.BATCH):
            chunk = todo[i:i + self.BATCH]
            listing = "\n".join(f"Frame {n}: {t}" for n, t in enumerate(chunk, start=1))
            for attempt in range(len(self.RATE_LIMIT_WAITS) + 1):
                try:
                    self.calls += 1
                    data = self.client.json(EXTRACTION_PROMPT.format(frames=listing), BATCH_SCHEMA)
                    by_no = {int(f.get("frame", 0)): f.get("objects") or [] for f in data.get("frames", [])}
                    for n, t in enumerate(chunk, start=1):
                        if n in by_no:
                            self.cache[t] = [self._to_det(o) for o in by_no[n]]
                    break
                except Exception as e:  # network, quota, malformed JSON: keep the pipeline running
                    self.last_error = f"{type(e).__name__}: {str(e)[:300]}"
                    if getattr(e, "status_code", None) == 429 and attempt < len(self.RATE_LIMIT_WAITS):
                        time.sleep(self.RATE_LIMIT_WAITS[attempt])  # free-tier per-minute quota: wait it out
                        continue
                    self.failures += 1
                    break
        out = []
        for t in texts:
            if t not in self.cache:
                dets = self.fallback.extract(t)
                for d in dets:
                    d.source = "rules-fallback"
                out.append(dets)
            else:
                out.append([_copy(d) for d in self.cache[t]])
        return out

    @staticmethod
    def _to_det(o: dict) -> Detection:
        d = Detection(
            obj_type=o.get("obj_type") or "person", label="", color=(o.get("color") or None),
            make=o.get("make") or None, model=(o.get("model") or None),
            vehicle_class=(o.get("vehicle_class") or "").lower() or None, action=o.get("action") or None,
            attributes=[a.lower() for a in o.get("attributes") or []], count=o.get("count") or 1,
            confidence=0.9, source="llm",
        )
        if d.color:
            d.color = d.color.lower()
        if d.model and re.fullmatch(r"f-?150", d.model, re.I):
            d.model = "F150"
        if d.obj_type == "vehicle" and d.model and not d.vehicle_class:
            d.vehicle_class = "truck" if d.model == "F150" else None
        d.label = _label(d)
        return d


def _copy(d: Detection) -> Detection:
    from dataclasses import replace
    return replace(d, attributes=list(d.attributes), entity_id=None)


def _label(d: Detection) -> str:
    if d.obj_type == "vehicle":
        cls = d.vehicle_class.upper() if (d.vehicle_class or "").lower() == "suv" else d.vehicle_class
        return " ".join(p for p in [d.color, d.make, d.model or cls] if p) or "vehicle"
    if d.obj_type == "person":
        base = "people" if d.count > 1 else "person"
        return base + (f" ({', '.join(d.attributes)})" if d.attributes else "")
    if d.obj_type == "door":
        return "door"
    return d.obj_type
