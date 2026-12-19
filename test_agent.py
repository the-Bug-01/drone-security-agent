from datetime import datetime, timedelta

import pytest

from agent import SecurityAgent, parse_time_window
from extractor import LLMExtractor, RuleExtractor
from index import FrameIndex
from simulator import DAY, SCENARIOS, frame_from_text, generate_frames

STANDARD, QUIET, STRESS = list(SCENARIOS)


def at(hm: str) -> datetime:
    h, m = map(int, hm.split(":"))
    return DAY + timedelta(hours=h, minutes=m)


@pytest.fixture(scope="module")
def day_agent():
    agent = SecurityAgent()
    agent.run(generate_frames(STANDARD))
    return agent


# ------------------------------------------------------------------ simulator
def test_simulator_generates_requested_frames_in_time_order():
    frames = generate_frames(STANDARD, n_frames=80)
    assert len(frames) == 80
    assert all(a.ts <= b.ts for a, b in zip(frames, frames[1:]))
    assert all(0 <= f.telemetry.battery_pct <= 100 for f in frames)


def test_simulator_is_deterministic_for_a_seed():
    a = [f.description for f in generate_frames(STANDARD, seed=3)]
    b = [f.description for f in generate_frames(STANDARD, seed=3)]
    assert a == b


# ------------------------------------------------------------------ extraction
@pytest.mark.parametrize("text,obj_type,label,action", [
    ("Blue Ford F150 pickup truck entering through the main gate.", "vehicle", "blue Ford F150", "entering"),
    ("Blue F-150 truck exiting via main gate.", "vehicle", "blue Ford F150", "exiting"),
    ("Person with backpack climbing over the north fence.", "person", "person (backpack)", "climbing"),
    ("Package remains unattended at the office entrance.", "package", "package", "unattended"),
    ("Garage door left open, interior light on, nobody visible.", "door", "garage door", "open"),
])
def test_rule_extractor(text, obj_type, label, action):
    dets = RuleExtractor().extract(text)
    match = [d for d in dets if d.obj_type == obj_type]
    assert match, dets
    assert match[0].label == label
    assert match[0].action == action


def test_extractor_ignores_negated_objects():
    assert RuleExtractor().extract("Office entrance clear, nobody outside.") == []
    dets = RuleExtractor().extract("Red sedan parked in the fire lane, no driver visible.")
    assert [d.obj_type for d in dets] == ["vehicle"]


def test_llm_extractor_falls_back_to_rules_on_error():
    class Broken:
        label = "broken"
        def json(self, *a, **k):
            raise RuntimeError("quota exceeded")
    ex = LLMExtractor(Broken())
    dets = ex.extract("Blue Ford F150 spotted at garage.")
    assert dets[0].label == "blue Ford F150"
    assert ex.failures == 1


def test_llm_extractor_parses_structured_output():
    class Fake:
        label = "fake"
        calls = 0
        def json(self, prompt, schema):
            Fake.calls += 1
            return {"frames": [{"frame": 1, "objects": [
                {"obj_type": "vehicle", "color": "Blue", "make": "Ford", "model": "F-150", "vehicle_class": "truck",
                 "action": "entering", "attributes": [], "count": 1}]}, {"frame": 2, "objects": []}]}
    ex = LLMExtractor(Fake())
    out = ex.extract_many(["Navy pickup rolls in", "Gate clear", "Navy pickup rolls in"])
    assert out[0][0].label == "blue Ford F150" and out[0][0].action == "entering" and out[0][0].source == "llm"
    assert out[1] == [] and out[2][0].label == "blue Ford F150"
    assert Fake.calls == 1, "three frames, two unique, one batched request"
    ex.extract("Gate clear")
    assert Fake.calls == 1, "cached"


def test_llm_extractor_falls_back_per_frame_when_frame_missing_from_reply():
    class Partial:
        label = "partial"
        def json(self, prompt, schema):
            return {"frames": [{"frame": 1, "objects": []}]}
    out = LLMExtractor(Partial()).extract_many(["Lobby clear", "Blue Ford F150 spotted at garage."])
    assert out[0] == [] and out[1][0].source == "rules-fallback"


# ------------------------------------------------------------------ logging + memory
def test_truck_logged_correctly(day_agent):
    lines = [l.text for l in day_agent.logs]
    assert "Blue Ford F150 spotted at garage, 12:00." in lines
    assert "Blue Ford F150 entering at main gate, 07:32." in lines


def test_memory_reidentifies_f150_across_the_day(day_agent):
    f150 = [e for e in day_agent.memory.by_type("vehicle") if "F150" in e.label]
    assert len(f150) == 1, "all F150 sightings should resolve to one entity"
    assert f150[0].entries == 2
    assert len(f150[0].sightings) == 5


def test_memory_links_van_without_colour_to_white_van(day_agent):
    vans = [e for e in day_agent.memory.by_type("vehicle") if "van" in e.label]
    assert len(vans) == 1 and len(vans[0].sightings) == 2


# ------------------------------------------------------------------ alerts
def alerts_of(agent, rule_id):
    return [a for a in agent.alerts if a.rule_id == rule_id]


def test_alert_raised_at_midnight(day_agent):
    a = alerts_of(day_agent, "night_restricted_person")
    assert any(x.ts == at("00:01") and x.zone == "main_gate" for x in a)


def test_loitering_needs_dwell_time(day_agent):
    loiter = alerts_of(day_agent, "loitering")
    gate = [x for x in loiter if x.zone == "main_gate"]
    assert len(gate) == 1, "one loitering alert, not one per frame (cooldown)"
    assert gate[0].ts == at("00:08")  # 7 minutes after first sighting, not at 00:01


def test_repeat_vehicle_alert_on_second_entry(day_agent):
    a = alerts_of(day_agent, "repeat_vehicle")
    assert len(a) == 1 and a[0].ts == at("17:20") and "2 times" in a[0].message


def test_perimeter_breach_is_critical(day_agent):
    a = alerts_of(day_agent, "perimeter_breach")
    assert a and a[0].severity == "critical"


def test_drone_safety_alerts(day_agent):
    assert alerts_of(day_agent, "low_battery")[0].ts == at("21:48")
    assert alerts_of(day_agent, "geofence_altitude")[0].ts == at("12:40")
    assert alerts_of(day_agent, "high_wind")[0].ts == at("04:30")


def test_daytime_person_in_restricted_zone_is_not_an_alert():
    agent = SecurityAgent()
    agent.process(frame_from_text(1, at("14:00"), "main_gate", "Person in red jacket standing at the main gate."))
    assert agent.alerts == []


def test_emergency_injected_frame_raises_critical_alert():
    agent = SecurityAgent()
    res = agent.process(frame_from_text(1, at("03:10"), "north_fence", "Man climbing the north fence with a crowbar."))
    assert {a.rule_id for a in res.alerts} >= {"perimeter_breach", "night_restricted_person"}


def test_delivery_truck_at_loading_bay_is_not_a_parking_violation():
    agent = SecurityAgent()
    agent.process(frame_from_text(1, at("13:00"), "loading_bay", "White box truck docked at the loading bay, workers unloading."))
    assert agent.alerts == []


def test_quiet_day_raises_no_security_alerts():
    agent = SecurityAgent()
    agent.run(generate_frames(QUIET))
    assert agent.alerts == []


def test_ground_truth_scores_on_standard_day(day_agent):
    ev = day_agent.evaluate()
    assert ev["alert_recall"] == 1.0 and ev["alert_precision"] == 1.0
    assert ev["detection_recall"] >= 0.95


# ------------------------------------------------------------------ index + Q&A
def test_index_query_by_object(day_agent):
    rows = day_agent.index.query_detections(obj="truck")
    assert len(rows) == 5 and all("F150" in r["label"] for r in rows)


def test_index_query_by_time_window(day_agent):
    rows = day_agent.index.query_detections(start=at("22:00"), end=at("23:59"))
    assert rows and all("22:00" <= r["ts"][11:16] <= "23:59" for r in rows)


def test_index_full_text_search(day_agent):
    rows = day_agent.index.query_frames(text="hoodie")
    assert len(rows) == 4


def test_index_sql_is_read_only():
    with pytest.raises(ValueError):
        FrameIndex().sql("DELETE FROM frames")


def test_qa_show_truck_events(day_agent):
    ans = day_agent.ask("Show all truck events")
    assert ans.tool == "detections" and "07:32" in ans.text


def test_qa_how_many_times_f150_entered(day_agent):
    ans = day_agent.ask("How many times did the blue Ford F150 enter today?")
    assert "2x" in ans.text


def test_qa_what_objects(day_agent):
    ans = day_agent.ask("What objects were in the video?")
    assert "blue Ford F150" in ans.text and "dog" in ans.text


def test_qa_night_alerts_exclude_daytime(day_agent):
    ans = day_agent.ask("Show alerts at night")
    assert ans.rows and all(r["ts"][11:13] in {"22", "23", "00", "01", "02", "03", "04"} for r in ans.rows)


def test_time_window_parsing():
    s, e = parse_time_window("between 10pm and 11:30 pm", DAY)
    assert (s.hour, e.hour, e.minute) == (22, 23, 30)


def test_one_sentence_summary(day_agent):
    s = day_agent.summary()
    assert s.count(". ") == 0 and "F150" in s


# ------------------------------------------------------------------ the generalisation gap (documented, not hidden)
def test_rule_extractor_generalisation_gap_is_measured():
    agent = SecurityAgent()
    agent.run(generate_frames(STRESS, n_frames=40))
    ev = agent.evaluate()
    # The offline vocabulary misses most unseen wording; this is why the LLM extractor exists.
    assert ev["alert_recall"] < 0.6


def test_llm_extractor_waits_and_retries_on_rate_limit():
    class RateLimited(Exception):
        status_code = 429

    class Flaky:
        label = "flaky"
        n = 0
        def json(self, prompt, schema):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RateLimited("quota")
            return {"frames": [{"frame": 1, "objects": []}]}
    ex = LLMExtractor(Flaky())
    ex.RATE_LIMIT_WAITS = (0, 0)
    assert ex.extract("Gate quiet at noon") == [] and ex.failures == 0 and Flaky.n == 2


def _o(t, action=None, color=None, make=None, vclass=None, attrs=(), count=1):
    return {"obj_type": t, "color": color, "make": make, "model": None, "vehicle_class": vclass,
            "action": action, "attributes": list(attrs), "count": count}


ORACLE = {  # what a correct LLM returns for the paraphrase scenario
    "A hooded figure lurking by the entrance barrier.": [_o("person", "loitering", attrs=["dark hoodie"])],
    "The hooded figure is still lurking at the entrance barrier.": [_o("person", "loitering", attrs=["dark hoodie"])],
    "Someone scaling the boundary wall on the north side.": [_o("person", "climbing")],
    "Navy pickup, looks like a Ford, rolls in through the gate.": [_o("vehicle", "entering", "blue", "Ford", "truck")],
    "Courier drops a parcel by the front door and drives off.": [_o("person", "exiting", attrs=["uniform"]), _o("package", "unattended")],
    "Hatchback idling in the fire lane with hazard lights on.": [_o("vehicle", "parked", vclass="car")],
    "Navy Ford pickup arrives at the gate once more.": [_o("vehicle", "entering", "blue", "Ford", "truck")],
    "Two guys with torches poking around the shed.": [_o("person", "walking", attrs=["flashlight"], count=2)],
    "Roller shutter of the garage is up, lights still on.": [_o("door", "open")],
}


def test_pipeline_reaches_full_alert_recall_with_a_correct_llm():
    """Checks that memory + rules work on LLM-shaped output, so the stress-test gap is only the extractor."""
    class Oracle:
        label = "oracle"
        def json(self, prompt, schema):
            frames = []
            for line in prompt.split("Frames:\n", 1)[1].splitlines():
                n, text = line.split(": ", 1)
                frames.append({"frame": int(n.split()[1]), "objects": ORACLE.get(text, RuleLike(text))})
            return {"frames": frames}

    def RuleLike(text):  # routine frames: reuse the rule extractor's view
        return [{"obj_type": d.obj_type, "color": d.color, "make": d.make, "model": d.model,
                 "vehicle_class": d.vehicle_class, "action": d.action, "attributes": d.attributes,
                 "count": d.count} for d in RuleExtractor().extract(text)]

    agent = SecurityAgent(llm=Oracle())
    agent.run(generate_frames(STRESS, n_frames=40))
    ev = agent.evaluate()
    assert ev["alert_recall"] == 1.0, ev
    assert ev["alert_precision"] >= 0.8, ev


# ------------------------------------------------------------------ incidents + tool-using agent
from incidents import build_incidents
from agent_loop import ToolAgent


def test_incidents_group_related_alerts_and_rank_breach_first(day_agent):
    incs = build_incidents(day_agent.alerts, day_agent.memory)
    assert incs[0].title.startswith("Perimeter breach") and incs[0].risk >= 80
    bay = [i for i in incs if "Night vehicle" in i.title][0]
    assert len(bay.alerts) >= 3, "SUV, people and loitering alerts at the loading bay form one incident"
    assert "Backyard 02:43" in incs[0].narrative, "memory follows the intruder after the alert"
    assert sum(len(i.alerts) for i in incs) == len(day_agent.alerts)


def test_tool_agent_calls_tools_then_answers(day_agent):
    class Scripted:
        label = "scripted"
        def __init__(self):
            self.prompts = []
        def json(self, prompt, schema):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return {"thought": "look up the truck", "action": "entity_history",
                        "args": {"entity": "F150"}, "answer": None}
            assert "17:20" in prompt, "the tool result is fed back to the model"
            return {"thought": "done", "action": "final_answer", "args": {},
                    "answer": "The blue Ford F150 (VEH-02) entered twice, at 07:32 and 17:20."}
    run = ToolAgent(day_agent, Scripted()).ask("How often did the F150 come in?")
    assert run.ok and "17:20" in run.answer
    assert run.steps[0]["action"] == "entity_history" and run.steps[0]["result"][0]["gate_entries"] == 2


def test_tool_agent_tools_cover_index_and_memory(day_agent):
    ta = ToolAgent(day_agent, None)
    assert ta.run_tool("search_detections", {"obj": "truck"})
    assert all(r["time"] >= "22:00" for r in ta.run_tool("search_detections", {"start": "22:00", "end": "23:59"}))
    assert ta.run_tool("list_alerts", {"night_only": "true", "zone": "Main gate"})
    assert ta.run_tool("list_incidents", {})[0]["risk"] >= 80
    assert ta.run_tool("day_stats", {})["frames"] == 80


def test_tool_agent_reports_failure_so_caller_can_fall_back(day_agent):
    class Down:
        label = "down"
        def json(self, *a):
            raise ConnectionError("offline")
    assert ToolAgent(day_agent, Down()).ask("anything?").ok is False
