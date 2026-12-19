"""Streamlit dashboard for the Drone Security Analyst Agent."""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

# Copy Streamlit secrets (if any) into the environment before the LLM layer reads it.
try:
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_MODEL"):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

from agent import SecurityAgent
from llm import get_client
from models import ZONES
from rules import CONFIG, RULES, SEVERITY_ORDER
from simulator import DAY, SCENARIOS, frame_from_text, generate_frames

st.set_page_config(page_title="Drone Security Analyst Agent", page_icon="🛰️", layout="wide")

SEV_COLOR = {"critical": "#dc3c3d", "high": "#f18a59", "medium": "#fbb315", "low": "#9c9c9c"}
SEV_ICON = {"critical": "🛑", "high": "🔶", "medium": "⚠️", "low": "ℹ️"}
TYPE_COLOR = {"person": "#338ced", "vehicle": "#e76624", "package": "#00a888", "animal": "#d28e05", "door": "#e24d8b"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.summary {background: linear-gradient(90deg,#1d2a3a,#1a1f29); border-left: 4px solid #338ced;
          padding: 14px 18px; border-radius: 8px; font-size: 1.05rem; color: #efefef;}
.alert-card {border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; background: #20242c;
             border-left: 5px solid var(--c); color: #efefef;}
.alert-card .meta {color: #9c9c9c; font-size: .85rem;}
.alert-card .rec {color: #c9d1d9; font-size: .9rem; margin-top: 4px;}
.chip {display:inline-block; padding: 2px 10px; margin: 2px 4px 2px 0; border-radius: 12px;
       background:#2a2f38; border: 1px solid var(--c); font-size: .85rem; color:#efefef;}
.frame-box {background:#11151b; border:1px solid #2a2f38; border-radius:8px; padding:14px; font-family: monospace;
            color:#d0d7de;}
.log-line {font-family: monospace; font-size: .9rem; color:#d0d7de; padding: 2px 0;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------- sidebar
llm = get_client()
with st.sidebar:
    st.title("🛰️ Mission control")
    scenario = st.selectbox("Scenario", list(SCENARIOS))
    n_frames = st.slider("Frames in the day", 40, 120, 80, step=10)
    seed = st.number_input("Random seed (routine patrol frames)", 0, 999, 7)
    if llm:
        st.success(f"🤖 LLM connected: {llm.label}")
        use_llm = st.toggle("Use the LLM for object extraction", value=True,
                            help="Off = offline rule extractor. Summary and Q&A still use the LLM.")
    else:
        st.info("Running offline: rule-based extractor and template answers. "
                "Add an ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY secret to switch on the LLM.")
        use_llm = False
    run = st.button("▶ Run patrol", type="primary", width="stretch")
    st.caption("Frames are simulated text descriptions plus telemetry (as the assignment allows). "
               "Every frame carries ground truth so the agent is scored automatically.")

key = (scenario, n_frames, seed, use_llm)
if run or st.session_state.get("key") != key:
    with st.spinner("Processing frames: extract, remember, apply rules, index..."):
        agent = SecurityAgent(llm=llm, use_llm_extraction=use_llm)
        frames = generate_frames(scenario, n_frames=n_frames, seed=int(seed))
        t0 = time.time()
        agent.run(frames)
        st.session_state.update(agent=agent, key=key, elapsed=time.time() - t0, chat=[],
                                summary=agent.summary(), frame_idx=0)
agent: SecurityAgent = st.session_state.agent

with st.sidebar:
    ex = agent.extractor
    if hasattr(ex, "calls"):
        n_llm = sum(1 for r in agent.results for d in r.detections if d.source == "llm")
        n_fb = sum(1 for r in agent.results for d in r.detections if d.source == "rules-fallback")
        st.caption(f"Extractor: **{ex.name}** · {ex.calls} batched LLM request(s) this session · "
                   f"{n_llm} detections from the LLM, {n_fb} from the rules fallback")
        if ex.failures or (n_fb and not n_llm):
            st.error(f"⚠️ LLM extraction is NOT working: {ex.failures} request(s) failed, so frames used the rules "
                     f"fallback. Last error: {ex.last_error or 'n/a'}")
    else:
        st.caption(f"Extractor: **{ex.name}**")


# ---------------------------------------------------------------------------- header
def alert_card(a) -> str:
    return (f"<div class='alert-card' style='--c:{SEV_COLOR[a.severity]}'>"
            f"<b>{SEV_ICON[a.severity]} {a.severity.upper()}</b> · {a.message}"
            f"<div class='meta'>{a.ts:%H:%M} · {ZONES[a.zone]['label']} · rule <code>{a.rule_id}</code>"
            f"{' · entity ' + a.entity_id if a.entity_id else ''}</div>"
            f"<div class='rec'>➜ {a.recommendation}</div></div>")


st.title("Drone Security Analyst Agent")
st.markdown(f"<div class='summary'>📝 <b>Video summary:</b> {st.session_state.summary}</div>", unsafe_allow_html=True)
st.write("")
s = agent.stats()
ev = agent.evaluate()
c = st.columns(6)
c[0].metric("Frames processed", s["frames"], help=f"{st.session_state.elapsed*1000/ max(s['frames'],1):.1f} ms per frame")
c[1].metric("Objects detected", s["detections"])
c[2].metric("Unique entities (memory)", s["entities"])
c[3].metric("Critical / high alerts", f"{s['alerts_critical']} / {s['alerts_high']}")
c[4].metric("Alert recall vs truth", f"{ev['alert_recall']:.0%}")
c[5].metric("Alert precision vs truth", f"{ev['alert_precision']:.0%}")

tabs = st.tabs(["🎥 Live feed", "🚨 Alerts", "📜 Logs", "🗂️ Frame index", "🧠 Memory", "💬 Ask the agent",
                "🗺️ Telemetry", "🧪 Evaluation", "🏗️ How it works"])

# ---------------------------------------------------------------------------- live feed
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        idx = st.slider("Frame", 1, len(agent.results), st.session_state.get("frame_idx", 0) or 1, key="frame_slider")
        res = agent.results[idx - 1]
        f, t = res.frame, res.frame.telemetry
        st.markdown(f"<div class='frame-box'>FRAME {f.frame_id:03d} · {f.ts:%H:%M} · {ZONES[t.zone]['label'].upper()}"
                    f"<br><br>“{f.description}”</div>", unsafe_allow_html=True)
        st.write("")
        chips = "".join(f"<span class='chip' style='--c:{TYPE_COLOR.get(d.obj_type,'#9c9c9c')}'>{d.obj_type}: "
                        f"{d.label}{' · ' + d.action if d.action else ''}{' · ' + d.entity_id if d.entity_id else ''}"
                        f"{' · 🤖' if d.source == 'llm' else ''}</span>"
                        for d in res.detections) or "<span class='chip' style='--c:#444'>no objects</span>"
        st.markdown("**Detections** " + chips, unsafe_allow_html=True)
        tc = st.columns(4)
        tc[0].metric("Altitude", f"{t.altitude_m:.0f} m")
        tc[1].metric("Battery", f"{t.battery_pct:.0f}%")
        tc[2].metric("Wind", f"{t.wind_mps:.1f} m/s")
        tc[3].metric("Speed", f"{t.speed_mps:.1f} m/s")
        st.caption(f"Mission {t.mission} · GPS {t.lat:.5f}, {t.lon:.5f} · heading {t.heading_deg:.0f}°")
        for a in res.alerts:
            st.markdown(alert_card(a), unsafe_allow_html=True)
        if res.logs:
            st.markdown("**Log:** " + " ".join(l.text for l in res.logs))
    with right:
        st.subheader("Replay the day as a live stream")
        speed = st.select_slider("Speed", ["slow", "normal", "fast"], value="fast")
        if st.button("▶ Replay live"):
            box = st.empty()
            lines: list[str] = []
            delay = {"slow": 0.35, "normal": 0.15, "fast": 0.04}[speed]
            for r in agent.results:
                for l in r.logs:
                    lines.append(f"<div class='log-line'>📍 {l.text}</div>")
                for a in r.alerts:
                    lines.append(f"<div class='log-line' style='color:{SEV_COLOR[a.severity]}'>"
                                 f"{SEV_ICON[a.severity]} ALERT {a.ts:%H:%M} {a.message}</div>")
                box.markdown("".join(lines[-18:]), unsafe_allow_html=True)
                time.sleep(delay)
        st.divider()
        st.subheader("Inject a frame (test the agent live)")
        with st.form("inject"):
            txt = st.text_input("Frame description", "Man in dark hoodie climbing over the north fence with a crowbar")
            cc = st.columns(3)
            when = cc[0].time_input("Time", value=datetime(2026, 1, 1, 2, 30).time())
            zone = cc[1].selectbox("Zone", list(ZONES), index=list(ZONES).index("north_fence"))
            batt = cc[2].number_input("Battery %", 0, 100, 80)
            if st.form_submit_button("Process frame"):
                fid = max(r.frame.frame_id for r in agent.results) + 1
                ts = DAY + timedelta(hours=when.hour, minutes=when.minute)
                r = agent.process(frame_from_text(fid, ts, zone, txt, battery_pct=batt))
                st.write("Detected:", [f"{d.label} ({d.action})" for d in r.detections] or "nothing")
                for a in r.alerts:
                    st.markdown(alert_card(a), unsafe_allow_html=True)
                if not r.alerts:
                    st.success("No alert: the rules judged this frame safe.")

# ---------------------------------------------------------------------------- alerts
with tabs[1]:
    a1, a2 = st.columns([3, 2])
    with a1:
        sev = st.multiselect("Severity", list(SEVERITY_ORDER), default=list(SEVERITY_ORDER))
        shown = [a for a in agent.alerts if a.severity in sev]
        st.caption(f"{len(shown)} alerts, newest first. Duplicate alerts for the same ongoing situation are "
                   f"suppressed for 30 minutes.")
        for a in sorted(shown, key=lambda a: a.ts, reverse=True):
            st.markdown(alert_card(a), unsafe_allow_html=True)
    with a2:
        st.subheader("Agent recommendations")
        for r in agent.recommendations():
            st.markdown(f"- {r}")
        if agent.alerts:
            df = pd.DataFrame([{"hour": a.ts.hour, "severity": a.severity} for a in agent.alerts])
            ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("hour:O", title="Hour of day", scale=alt.Scale(domain=list(range(24)))),
                y=alt.Y("count():Q", title="Alerts"),
                color=alt.Color("severity:N", scale=alt.Scale(domain=list(SEV_COLOR), range=list(SEV_COLOR.values())),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["hour", "severity", "count()"]).properties(height=220, title="Alerts by hour")
            st.altair_chart(ch, width="stretch")

# ---------------------------------------------------------------------------- logs
with tabs[2]:
    q = st.text_input("Filter logs", placeholder="e.g. F150, gate, package")
    logs = [l for l in agent.logs if not q or q.lower() in l.text.lower()]
    st.caption(f"{len(logs)} log lines")
    st.markdown("".join(f"<div class='log-line'>{l.text} <span style='color:#666'>[frame {l.frame_id}"
                        f"{', ' + l.entity_id if l.entity_id else ''}]</span></div>" for l in logs), unsafe_allow_html=True)

# ---------------------------------------------------------------------------- frame index
with tabs[3]:
    st.caption("Every frame and every detection is stored in SQLite (with an FTS5 full-text index). "
               "Query by object, zone, time window or free text.")
    qc = st.columns([2, 2, 1, 1, 2])
    obj = qc[0].text_input("Object", placeholder="truck, person, package, blue...")
    zsel = qc[1].selectbox("Zone", ["(any)"] + list(ZONES))
    t_from = qc[2].time_input("From", value=datetime(2026, 1, 1, 0, 0).time())
    t_to = qc[3].time_input("To", value=datetime(2026, 1, 1, 23, 59).time())
    text = qc[4].text_input("Full-text search in descriptions", placeholder="hoodie, lights off...")
    start = DAY + timedelta(hours=t_from.hour, minutes=t_from.minute)
    end = DAY + timedelta(hours=t_to.hour, minutes=t_to.minute, seconds=59)
    zone_f = None if zsel == "(any)" else zsel
    if text:
        rows = agent.index.query_frames(start=start, end=end, zone=zone_f, text=text)
        cols = ["frame_id", "ts", "zone", "description", "altitude_m", "battery_pct"]
    elif obj:
        rows = agent.index.query_detections(obj=obj, start=start, end=end, zone=zone_f)
        cols = ["frame_id", "ts", "zone", "obj_type", "label", "action", "entity_id", "description"]
    else:
        rows = agent.index.query_frames(start=start, end=end, zone=zone_f)
        cols = ["frame_id", "ts", "zone", "description", "summary", "altitude_m", "battery_pct"]
    df = pd.DataFrame(rows)
    st.write(f"**{len(df)} results**")
    if not df.empty:
        df["ts"] = df["ts"].str[11:16]
        st.dataframe(df[[c for c in cols if c in df.columns]], width="stretch", hide_index=True)
    with st.expander("Power user: run read-only SQL against the index"):
        sql = st.text_area("SQL", "SELECT label, COUNT(*) AS sightings, MIN(ts) AS first, MAX(ts) AS last\n"
                                  "FROM detections WHERE obj_type='vehicle' GROUP BY label ORDER BY sightings DESC")
        try:
            st.dataframe(pd.DataFrame(agent.index.sql(sql)), width="stretch", hide_index=True)
        except Exception as e:
            st.error(str(e))

# ---------------------------------------------------------------------------- memory
with tabs[4]:
    st.caption("Cross-frame memory re-identifies objects (by colour/make/model for vehicles, clothing cues for "
               "people, location+time for anonymous objects), so the agent can count visits and measure dwell time.")
    ents = list(agent.memory.entities.values())
    edf = pd.DataFrame([{"entity": e.entity_id, "type": e.obj_type, "label": e.label, "sightings": len(e.sightings),
                         "visits": e.visits(), "gate entries": e.entries, "first seen": f"{e.first_seen:%H:%M}",
                         "last seen": f"{e.last_seen:%H:%M}", "zones": ", ".join(sorted({s.zone for s in e.sightings}))}
                        for e in ents])
    st.dataframe(edf, width="stretch", hide_index=True)
    pts = pd.DataFrame([{"time": s.ts, "entity": f"{e.entity_id} {e.label}", "type": e.obj_type, "zone": s.zone,
                         "action": s.action or "", "frame": s.frame_id} for e in ents for s in e.sightings])
    if not pts.empty:
        ch = alt.Chart(pts).mark_circle(size=110, stroke="#191919", strokeWidth=2).encode(
            x=alt.X("time:T", title="Time of day", axis=alt.Axis(format="%H:%M")),
            y=alt.Y("entity:N", title=None, sort=alt.EncodingSortField("time", op="min"), axis=alt.Axis(labelLimit=260)),
            color=alt.Color("type:N", scale=alt.Scale(domain=list(TYPE_COLOR), range=list(TYPE_COLOR.values())),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), "entity", "zone", "action", "frame"],
        ).properties(height=max(260, 26 * pts["entity"].nunique()), title="Entity timeline (each dot is a sighting)")
        lines = alt.Chart(pts).mark_line(strokeWidth=2, opacity=0.35).encode(
            x="time:T", y=alt.Y("entity:N", sort=alt.EncodingSortField("time", op="min")), detail="entity:N",
            color=alt.Color("type:N", scale=alt.Scale(domain=list(TYPE_COLOR), range=list(TYPE_COLOR.values())), legend=None))
        st.altair_chart(lines + ch, width="stretch")

# ---------------------------------------------------------------------------- Q&A
with tabs[5]:
    st.caption("Questions are mapped to index queries (by object, zone, time window or free text) and to the "
               "memory. With an LLM connected, the model phrases the answer from the retrieved records only.")
    examples = ["What objects were in the video?", "Show all truck events", "How many times did the blue Ford F150 enter?",
                "Show alerts at night", "What happened between 22:00 and 23:59?", "When was the dog seen?",
                "Anything with a hoodie?", "What should I do?"]
    ec = st.columns(4)
    clicked = None
    for i, ex in enumerate(examples):
        if ec[i % 4].button(ex, key=f"ex{i}", width="stretch"):
            clicked = ex
    question = st.chat_input("Ask the agent about the day...") or clicked
    if question:
        ans = agent.ask(question)
        st.session_state.chat.append((question, ans))
    for qn, ans in reversed(st.session_state.chat):
        with st.chat_message("user"):
            st.write(qn)
        with st.chat_message("assistant", avatar="🛰️"):
            st.write(ans.text)
            if ans.rows:
                with st.expander(f"{len(ans.rows)} supporting records · tool: {ans.tool}"):
                    st.dataframe(pd.DataFrame(ans.rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------- telemetry
with tabs[6]:
    tdf = pd.DataFrame([r.frame.telemetry.to_dict() | {"frame": r.frame.frame_id, "alerts": len(r.alerts)}
                        for r in agent.results])
    tdf["ts"] = pd.to_datetime(tdf["ts"])
    m1, m2 = st.columns([3, 2])
    with m1:
        st.subheader("Where the drone saw things")
        mdf = tdf.rename(columns={"lat": "latitude", "lon": "longitude"})
        mdf["color"] = mdf["alerts"].map(lambda n: "#dc3c3d" if n else "#338ced")
        mdf["size"] = mdf["alerts"].map(lambda n: 3 + 3 * n)
        st.map(mdf, latitude="latitude", longitude="longitude", color="color", size="size", zoom=16)
        st.caption("Red dots: frames that raised alerts. Blue: routine frames.")
    with m2:
        for col, title, rule in [("battery_pct", "Battery (%)", CONFIG["low_battery_pct"]),
                                 ("altitude_m", "Altitude (m)", 120), ("wind_mps", "Wind (m/s)", CONFIG["max_wind_mps"])]:
            base = alt.Chart(tdf).mark_line(strokeWidth=2, color="#338ced").encode(
                x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y(f"{col}:Q", title=title),
                tooltip=[alt.Tooltip("ts:T", format="%H:%M"), col, "zone", "mission"])
            limit = alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(color="#dc3c3d", strokeDash=[4, 4]).encode(y="y:Q")
            st.altair_chart((base + limit).properties(height=150), width="stretch")
        st.caption("Dashed red lines are the safety limits used by the drone-safety rules.")

# ---------------------------------------------------------------------------- evaluation
with tabs[7]:
    st.markdown("""
The simulator attaches ground truth (objects and expected alerts) to every frame, so each run is scored.
Three scenarios test different things:
* **Standard day**: the assignment's cases (midnight loiterer, F150 entering twice, perimeter breach, safety events).
* **Quiet day (control)**: normal business activity. A good agent raises *nothing* here.
  This run exposed a real false alarm (a delivery truck at the loading bay flagged as a fire-lane violation), which led to a rule fix.
* **Paraphrase stress test**: the same events in wording the offline vocabulary was never written for.
  It measures how far rules generalise and what the LLM extractor adds.
""")
    if st.button("Run the benchmark on all scenarios"):
        rows = []
        modes = [("rules (offline)", None)] + ([(f"LLM ({llm.label})", llm)] if llm else [])
        prog = st.progress(0.0)
        for i, (sc) in enumerate(SCENARIOS):
            for mname, client in modes:
                a = SecurityAgent(llm=client, use_llm_extraction=client is not None)
                t0 = time.time()
                a.run(generate_frames(sc, n_frames=40 if "stress" in sc.lower() else 80))
                e = a.evaluate()
                nfb = sum(1 for r in a.results for d in r.detections if d.source == "rules-fallback")
                nllm = sum(1 for r in a.results for d in r.detections if d.source == "llm")
                rows.append({"scenario": sc.split(" (")[0], "extractor": mname,
                             "detections by LLM / by fallback": f"{nllm} / {nfb}" if client else "-", "detection recall": e["detection_recall"],
                             "detection precision": e["detection_precision"], "alert recall": e["alert_recall"],
                             "alert precision": e["alert_precision"], "seconds": round(time.time() - t0, 2),
                             "missed alerts": ", ".join(e["missed_alerts"]), "extra alerts": ", ".join(e["extra_alerts"])})
            prog.progress((i + 1) / len(SCENARIOS))
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        bad = [r for r in rows if r["detections by LLM / by fallback"] not in ("-",) and
               r["detections by LLM / by fallback"].startswith("0 /")]
        if bad:
            st.error("The LLM rows fell back to the rules, so they are not real LLM results. Check the error in the sidebar.")
        if not llm:
            st.info("Only the offline extractor ran. Connect an LLM key to compare both on the stress test.")
    st.subheader("Current run")
    st.json(ev)

# ---------------------------------------------------------------------------- architecture
with tabs[8]:
    st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#20242c", color="#338ced", fontcolor="#efefef", fontname="Helvetica"];
  edge [color="#9c9c9c"];
  sim [label="Drone simulator\\n(frames + telemetry\\n+ ground truth)"];
  ext [label="Extractor\\nLLM (structured JSON)\\nor offline rules"];
  mem [label="Cross-frame memory\\nre-identification,\\ndwell, visits"];
  rules [label="Rule engine\\nsecurity + drone safety\\ncooldown dedup"];
  idx [label="SQLite frame index\\n+ FTS5 search"];
  out [label="Alerts, logs,\\nrecommendations"];
  qa [label="Summary + Q&A\\n(retrieve, then LLM phrases)"];
  ui [label="Streamlit dashboard"];
  sim -> ext -> mem -> rules -> out -> ui;
  ext -> idx; mem -> idx; rules -> idx;
  idx -> qa; mem -> qa; qa -> ui;
}""")
    st.subheader("Alert rules")
    st.dataframe(pd.DataFrame([{"rule": r.rule_id, "severity": r.severity, "fires when": r.description} for r in RULES]),
                 width="stretch", hide_index=True)
    st.subheader("Scaling path")
    st.markdown("""
* **Ingest**: one stream per drone dock into a queue (Kafka / Kinesis); stateless extraction workers scale out horizontally.
* **Vision**: replace text descriptions with a detector (YOLO) + tracker (ByteTrack) on keyframes, and a VLM caption only for
  frames that change, to keep LLM cost proportional to activity rather than to video length.
* **Memory**: per-site entity store keyed by track id plus appearance embeddings (CLIP) for re-identification across days.
* **Index**: Postgres/TimescaleDB for time-series telemetry and detections, a vector index (pgvector) for semantic frame search.
* **Alerts**: rules evaluated on the stream with per-entity cooldowns, pushed over webhooks / SMS; an LLM triage layer only for
  ambiguous cases.
""")
