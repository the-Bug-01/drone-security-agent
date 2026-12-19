"""Simulated docked-drone day: telemetry plus text descriptions of video frames.

The simulator mixes routine patrol frames with scripted security events and
emits ground truth (objects and expected alerts) for every frame, so the agent
can be scored automatically. Phrasing is deliberately varied so the extractor
cannot rely on one fixed template.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from models import ZONES, Frame, Telemetry

DAY = datetime(2026, 12, 18)

ROUTINE = {
    "main_gate": ["Main gate closed, no activity.", "Gate area clear, barrier down.", "Empty road outside main gate."],
    "garage": ["Garage door closed, nothing moving.", "Garage exterior quiet."],
    "parking_lot": ["Parking lot mostly empty, no movement.", ("Three parked cars in lot, no people visible.", ["vehicle:car"]),
                    "Parking lot quiet, lights on."],
    "loading_bay": ["Loading bay shutters down, area clear.", "No trucks at loading bay."],
    "office_entrance": ["Office entrance clear.", "Lobby doors closed, nobody outside."],
    "north_fence": ["North perimeter fence intact, no movement.", "Fence line clear along north side."],
    "backyard": ["Backyard empty, sprinklers off.", "Backyard clear, grass and shed visible."],
    "dock": ["Drone on dock, charging.", "Pre-flight check at dock."],
}


@dataclass
class Event:
    time: str  # "HH:MM"
    zone: str
    text: str
    objects: list[str] = field(default_factory=list)   # ground-truth object labels
    alerts: list[str] = field(default_factory=list)    # ground-truth rule ids expected on this frame
    altitude: float | None = None
    wind: float | None = None
    battery: float | None = None


def scenario_standard_day() -> list[Event]:
    """A realistic day with the assignment's example cases built in."""
    return [
        # Midnight loiterer at the main gate (assignment example)
        Event("00:01", "main_gate", "Person in dark hoodie standing near the main gate.", ["person"], ["night_restricted_person"]),
        Event("00:04", "main_gate", "Same person in a dark hoodie still at main gate, looking at the keypad.", ["person"]),
        Event("00:08", "main_gate", "Individual wearing dark hoodie pacing at main gate.", ["person"], ["loitering"]),
        Event("00:12", "main_gate", "Person in dark hoodie walks away from the main gate towards the road.", ["person"]),
        # Perimeter breach attempt
        Event("02:41", "north_fence", "Person with backpack climbing over the north fence.", ["person"], ["perimeter_breach", "night_restricted_person"]),
        Event("02:43", "backyard", "Person with backpack running across the backyard.", ["person"]),
        # Drone safety: wind gust
        Event("04:30", "north_fence", "Fence line clear, strong gusts shaking the camera.", [], ["high_wind"], wind=13.5),
        # Morning: blue Ford F150, first entry
        Event("07:32", "main_gate", "Blue Ford F150 pickup truck entering through the main gate.", ["vehicle:blue ford f150"]),
        Event("07:36", "garage", "Blue Ford F150 parked at the garage, driver in hi-vis vest walks inside.", ["vehicle:blue ford f150", "person"]),
        # Delivery and a package left behind
        Event("09:10", "office_entrance", "White delivery van stopped at office entrance; courier in uniform carrying a box.", ["vehicle:white van", "person", "package"]),
        Event("09:14", "office_entrance", "Package left on the steps of the office entrance, van leaving.", ["package", "vehicle:white van"]),
        Event("10:30", "office_entrance", "Cardboard package still sitting at office entrance, nobody around.", ["package"]),
        Event("11:45", "office_entrance", "Package remains unattended at the office entrance.", ["package"], ["unattended_package"]),
        # Noon log line (assignment example)
        Event("12:00", "garage", "Blue Ford F150 spotted at garage.", ["vehicle:blue ford f150"]),
        # Altitude excursion
        Event("12:40", "parking_lot", "Wide shot of the parking lot from high altitude, two cars parked.", ["vehicle:car"], ["geofence_altitude"], altitude=134.0),
        # F150 leaves and comes back: second entry of the day
        Event("13:45", "main_gate", "Blue F-150 truck exiting via main gate.", ["vehicle:blue ford f150"]),
        Event("15:05", "loading_bay", "Red sedan parked in the loading bay fire lane, no driver visible.", ["vehicle:red sedan"], ["no_parking"]),
        Event("15:25", "loading_bay", "Red sedan still parked at loading bay fire lane.", ["vehicle:red sedan"]),
        Event("17:20", "main_gate", "Blue Ford F150 entering the main gate again.", ["vehicle:blue ford f150"], ["repeat_vehicle"]),
        Event("18:35", "backyard", "Dog wandering in the backyard near the shed.", ["animal"]),
        # Low battery leads to return to dock
        Event("21:48", "parking_lot", "Parking lot dark, one car parked under the lamp.", ["vehicle:car"], ["low_battery"], battery=17.0),
        # Night intrusion at the loading bay
        Event("22:31", "loading_bay", "Black SUV with headlights off at the loading bay, two people unloading boxes.", ["vehicle:black suv", "person", "package"], ["night_restricted_person", "night_vehicle", "no_parking"]),
        Event("22:36", "loading_bay", "Two people still near the black SUV at the loading bay.", ["vehicle:black suv", "person"], ["loitering"]),
        Event("22:40", "loading_bay", "Black SUV leaving the loading bay at speed.", ["vehicle:black suv"]),
        Event("23:12", "garage", "Garage door left open, interior light on, nobody visible.", ["door"], ["door_open_night"]),
        Event("23:55", "backyard", "Person with a flashlight walking along the backyard wall.", ["person"], ["night_restricted_person"]),
    ]


def scenario_quiet_day() -> list[Event]:
    """Control scenario: normal business activity, should raise almost nothing."""
    return [
        Event("08:05", "main_gate", "Silver Toyota Camry entering through the main gate.", ["vehicle:silver toyota camry"]),
        Event("08:09", "parking_lot", "Silver Toyota Camry parked in the lot, man in red jacket walks to the office.", ["vehicle:silver toyota camry", "person"]),
        Event("10:15", "office_entrance", "Two people chatting at the office entrance.", ["person"]),
        Event("13:00", "loading_bay", "White box truck docked at the loading bay, workers in hi-vis vests unloading.", ["vehicle:white truck", "person"]),
        Event("13:40", "loading_bay", "White box truck leaving the loading bay.", ["vehicle:white truck"]),
        Event("17:45", "main_gate", "Silver Toyota Camry exiting via main gate.", ["vehicle:silver toyota camry"]),
        Event("19:20", "backyard", "Cat crossing the backyard.", ["animal"]),
    ]


def scenario_paraphrase_stress() -> list[Event]:
    """Same kinds of events in wording the offline vocabulary was NOT written for.
    Used to measure how far the rule extractor generalises and where an LLM helps."""
    return [
        Event("00:20", "main_gate", "A hooded figure lurking by the entrance barrier.", ["person"], ["night_restricted_person"]),
        Event("00:27", "main_gate", "The hooded figure is still lurking at the entrance barrier.", ["person"], ["loitering"]),
        Event("01:50", "north_fence", "Someone scaling the boundary wall on the north side.", ["person"], ["perimeter_breach", "night_restricted_person"]),
        Event("07:45", "main_gate", "Navy pickup, looks like a Ford, rolls in through the gate.", ["vehicle:blue ford truck"]),
        Event("11:10", "office_entrance", "Courier drops a parcel by the front door and drives off.", ["person", "package"]),
        Event("14:05", "loading_bay", "Hatchback idling in the fire lane with hazard lights on.", ["vehicle:car"], ["no_parking"]),
        Event("16:30", "main_gate", "Navy Ford pickup arrives at the gate once more.", ["vehicle:blue ford truck"], ["repeat_vehicle"]),
        Event("22:45", "backyard", "Two guys with torches poking around the shed.", ["person"], ["night_restricted_person"]),
        Event("23:30", "garage", "Roller shutter of the garage is up, lights still on.", ["door"], ["door_open_night"]),
    ]


SCENARIOS = {
    "Standard day (break-in attempt + F150 visits)": scenario_standard_day,
    "Quiet business day (control)": scenario_quiet_day,
    "Paraphrase stress test (unseen wording)": scenario_paraphrase_stress,
}


def _hm(s: str) -> datetime:
    h, m = map(int, s.split(":"))
    return DAY + timedelta(hours=h, minutes=m)


def generate_frames(scenario: str | None = None, n_frames: int = 80, seed: int = 7) -> list[Frame]:
    """Generate a day of frames: scripted events padded with routine patrol frames."""
    rng = random.Random(seed)
    events = SCENARIOS.get(scenario or next(iter(SCENARIOS)), scenario_standard_day)()
    event_times = {_hm(e.time) for e in events}

    # Routine patrol frames spread across the day, avoiding event minutes.
    routine: list[Event] = []
    patrol_zones = [z for z in ZONES if z != "dock"]
    n_routine = max(0, n_frames - len(events))
    for i in range(n_routine):
        minute = int((i + rng.random()) * (24 * 60 - 1) / max(n_routine, 1))
        t = DAY + timedelta(minutes=minute)
        while t in event_times:
            t += timedelta(minutes=1)
        zone = rng.choice(patrol_zones)
        choice = rng.choice(ROUTINE[zone])
        text, objs = choice if isinstance(choice, tuple) else (choice, [])
        routine.append(Event(t.strftime("%H:%M"), zone, text, list(objs)))

    all_events = sorted(events + routine, key=lambda e: _hm(e.time))

    frames: list[Frame] = []
    for idx, ev in enumerate(all_events, start=1):
        t = _hm(ev.time)
        # Battery model: one patrol mission per hour, launched fully charged from the dock,
        # draining ~1.2%/min of flight (so routine flights never drop below ~29%).
        battery = 100.0 - t.minute * 1.2
        if ev.battery is not None:
            battery = ev.battery
        mission_no = t.hour + 1
        z = ZONES[ev.zone]
        tel = Telemetry(
            ts=t,
            zone=ev.zone,
            lat=round(z["lat"] + rng.uniform(-0.00004, 0.00004), 6),
            lon=round(z["lon"] + rng.uniform(-0.00004, 0.00004), 6),
            altitude_m=ev.altitude if ev.altitude is not None else round(rng.uniform(35, 60), 1),
            battery_pct=round(battery, 1),
            heading_deg=round(rng.uniform(0, 359), 0),
            speed_mps=round(rng.uniform(0, 6), 1),
            wind_mps=ev.wind if ev.wind is not None else round(rng.uniform(1, 6), 1),
            mission=f"patrol-{mission_no:02d}",
        )
        frames.append(Frame(idx, t, ev.text, tel, list(ev.objects), list(ev.alerts)))
    return frames


def frame_from_text(frame_id: int, ts: datetime, zone: str, text: str, **tel) -> Frame:
    """Build a single custom frame (used by the dashboard's 'inject a frame' box and tests)."""
    z = ZONES[zone]
    telemetry = Telemetry(
        ts=ts, zone=zone, lat=z["lat"], lon=z["lon"],
        altitude_m=tel.get("altitude_m", 45.0), battery_pct=tel.get("battery_pct", 80.0),
        heading_deg=0, speed_mps=0, wind_mps=tel.get("wind_mps", 3.0), mission=tel.get("mission", "manual"),
    )
    return Frame(frame_id, ts, text, telemetry)
