"""Charts for the dashboard. Colors come from a palette checked for color-blind safety."""

from __future__ import annotations

import altair as alt
import pandas as pd

from src.agent import clock
from src.detection import VEHICLE_TYPES
from src.index import FrameIndex
from src.memory import describe
from src.models import ZONES, Telemetry
from src.rules import SEVERITY_ORDER

SEVERITY_COLORS = {"CRITICAL": "#dc3c3d", "HIGH": "#f18a59", "MEDIUM": "#fbb315", "LOW": "#9c9c9c"}
SEVERITY_ICONS = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "⚪"}
KIND_COLORS = {"Person": "#338ced", "Vehicle": "#e76624", "Other": "#00a888"}

LABELS_WIDTH = 100  # same space for labels on every timeline chart, so they line up
INK, MUTED, GRID, AXIS, SURFACE = "#efefef", "#9c9c9c", "#303030", "#474747", "#0b0b0b"
LOW_BATTERY = 20


def kind_of(object_type: str) -> str:
    """Group object types into the three kinds shown on charts."""
    if object_type == "person":
        return "Person"
    return "Vehicle" if object_type in VEHICLE_TYPES else "Other"


def zone_name(zone: str) -> str:
    """Show 'main_gate' as 'Main gate'."""
    return zone.replace("_", " ").capitalize()


def day_charts(index: FrameIndex) -> list[alt.Chart]:
    """Alerts, sightings and battery as separate charts whose time axes line up."""
    frames = index.frames_between()
    span = alt.Scale(domain=[_ms(frames[0].timestamp), _ms(frames[-1].timestamp)], padding=12)
    time_format = "%H:%M:%S" if frames[0].source == "video" else "%H:%M"
    x = alt.X("time:T", scale=span, axis=alt.Axis(format=time_format, title=None, tickCount=12))
    charts = [_sightings(index, x), _battery(index, x)]
    if index.alerts():
        charts.insert(0, _alerts(index, x))
    return [_styled(chart) for chart in charts]


def _alerts(index: FrameIndex, x: alt.X) -> alt.Chart:
    """One diamond per alert, placed by severity."""
    rows = pd.DataFrame([
        {"time": a.timestamp, "severity": a.severity, "alert": a.message, "action": a.recommendation}
        for a in index.alerts()
    ])
    return alt.Chart(rows, title="Alerts by severity").mark_point(
        shape="diamond", size=170, filled=True, opacity=1, stroke=SURFACE, strokeWidth=2
    ).encode(
        x=x,
        y=alt.Y("severity:N", sort=list(SEVERITY_ORDER), title=None,
                axis=alt.Axis(minExtent=LABELS_WIDTH),
                scale=alt.Scale(domain=list(SEVERITY_ORDER))),
        color=alt.Color("severity:N", legend=None, scale=alt.Scale(
            domain=list(SEVERITY_COLORS), range=list(SEVERITY_COLORS.values()))),
        tooltip=[alt.Tooltip("alert:N", title="Alert"), alt.Tooltip("severity:N", title="Severity"),
                 alt.Tooltip("action:N", title="Action")],
    ).properties(width="container", height=170)


def _sightings(index: FrameIndex, x: alt.X) -> alt.Chart:
    """One dot per logged sighting, placed by zone."""
    rows = pd.DataFrame([
        {"time": e.timestamp, "zone": zone_name(e.zone), "kind": kind_of(e.object_type), "log": e.log_line}
        for e in index.events_between()
    ], columns=["time", "zone", "kind", "log"])
    return alt.Chart(rows, title="Sightings by zone").mark_circle(
        size=90, opacity=1, stroke=SURFACE, strokeWidth=1.5
    ).encode(
        x=x,
        y=alt.Y("zone:N", title=None, axis=alt.Axis(minExtent=LABELS_WIDTH), scale=alt.Scale(domain=[zone_name(zone) for zone in ZONES])),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top", symbolOpacity=1),
                        scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values()))),
        tooltip=[alt.Tooltip("log:N", title="Log"), alt.Tooltip("zone:N", title="Zone")],
    ).properties(width="container", height=270)


def _battery(index: FrameIndex, x: alt.X) -> alt.LayerChart:
    """Battery level with the alert limit. A gap of 10 minutes starts a new line."""
    rows, flight, previous = [], 0, None
    for reading in index.telemetry_between():
        if previous and (reading.timestamp - previous).total_seconds() > 600:
            flight += 1
        previous = reading.timestamp
        rows.append({"time": reading.timestamp, "battery": reading.battery_pct, "flight": flight,
                     "clock": clock(reading.timestamp)})
    data = pd.DataFrame(rows, columns=["time", "battery", "flight", "clock"])
    y = alt.Y("battery:Q", title=None, scale=alt.Scale(domain=[0, 100]),
              axis=alt.Axis(values=[0, 50, 100], minExtent=LABELS_WIDTH, labelExpr="datum.value + '%'"))
    tooltip = [alt.Tooltip("clock:N", title="Time"), alt.Tooltip("battery:Q", title="Battery %")]
    base = alt.Chart(data, title="Drone battery (dashed line: 20% alert limit)")
    line = base.mark_line(color=KIND_COLORS["Person"], strokeWidth=2).encode(
        x=x, y=y, detail="flight:N", tooltip=tooltip)
    hover = base.mark_circle(size=120, opacity=0).encode(x=x, y=y, tooltip=tooltip)
    limit = alt.Chart(pd.DataFrame({"limit": [LOW_BATTERY]})).mark_rule(
        color=SEVERITY_COLORS["HIGH"], strokeDash=[5, 4]).encode(y="limit:Q")
    return alt.layer(line, hover, limit).properties(width="container", height=170)


def property_map(index: FrameIndex, readings: list[Telemetry]) -> alt.LayerChart:
    """Where the drone flew, how often it viewed each zone, and where alerts happened."""
    frames = {f.frame_id: f for f in index.frames_between()}
    path = pd.DataFrame([
        {"order": n, "lat": r.lat, "lon": r.lon} for n, r in enumerate(readings)
    ], columns=["order", "lat", "lon"])
    centres = pd.DataFrame(
        [{"zone": r.zone, "lat": r.lat, "lon": r.lon} for r in index.telemetry_between()]
    ).groupby("zone").mean().reset_index()
    first, last = (readings[0].timestamp, readings[-1].timestamp) if readings else (None, None)
    shown = [f for f in frames.values() if first and f.timestamp <= last and f.timestamp >= first.replace(second=0)]
    alert_zones = [frames[a.frame_ids[-1]].zone for a in index.alerts()
                   if first and first.replace(second=0) <= a.timestamp <= last]
    centres["name"] = centres["zone"].map(zone_name)
    centres["frames"] = centres["zone"].map(lambda z: sum(f.zone == z for f in shown))
    centres["alerts"] = centres["zone"].map(alert_zones.count)
    centres["label"] = centres.apply(
        lambda row: f"◆ {row.alerts} alert{'s' if row.alerts > 1 else ''}" if row.alerts else "", axis=1)

    x = alt.X("lon:Q", axis=None, scale=alt.Scale(zero=False, padding=110))
    y = alt.Y("lat:Q", axis=None, scale=alt.Scale(zero=False, padding=45))
    tooltip = [alt.Tooltip("name:N", title="Zone"), alt.Tooltip("frames:Q", title="Frames"),
               alt.Tooltip("alerts:Q", title="Alerts")]
    line = alt.Chart(path).mark_line(color=KIND_COLORS["Person"], strokeWidth=1, opacity=0.15).encode(
        x=x, y=y, order="order:Q")
    zones = alt.Chart(centres).mark_circle(
        color=KIND_COLORS["Person"], opacity=0.9, stroke=SURFACE, strokeWidth=2
    ).encode(x=x, y=y, tooltip=tooltip,
             size=alt.Size("frames:Q", legend=None, scale=alt.Scale(domainMin=0, range=[80, 1100])))
    names = alt.Chart(centres).mark_text(
        align="left", dx=24, dy=-7, color=INK, fontSize=13, fontWeight="bold").encode(
        x=x, y=y, text="name:N")
    alerts = alt.Chart(centres).mark_text(
        align="left", dx=24, dy=10, color=SEVERITY_COLORS["HIGH"], fontSize=12).encode(
        x=x, y=y, text="label:N")
    return _styled(alt.layer(line, zones, names, alerts).properties(width="container", height=420))


def visit_chart(index: FrameIndex, kinds: list[str]) -> alt.Chart | None:
    """A bar for each visit of each tracked object."""
    visits: dict[tuple[str, int], dict] = {}
    entities = {entity.entity_id: entity for entity in index.entities()}
    for event in index.events_between():
        entity = entities[event.entity_id]
        if kind_of(entity.object_type) not in kinds:
            continue
        name = f"{describe(entity.object_type, entity.attributes)} ({entity.entity_id})"
        row = visits.setdefault((event.entity_id, event.visit_number), {
            "name": name, "kind": kind_of(entity.object_type), "start": event.timestamp,
            "visit": event.visit_number})
        row["end"] = event.timestamp
    if not visits:
        return None
    rows = pd.DataFrame(visits.values())
    rows["from"], rows["to"] = rows["start"].map(clock), rows["end"].map(clock)
    frames = index.frames_between()
    # A visit seen in a single frame would be invisible, so every bar gets a minimum width.
    minimum = (frames[-1].timestamp - frames[0].timestamp) / 150
    rows["shown_end"] = [max(end, start + minimum) for start, end in zip(rows["start"], rows["end"])]
    return _styled(alt.Chart(rows).mark_bar(height=12, cornerRadius=4).encode(
        x=alt.X("start:T", title=None, axis=alt.Axis(
            format="%H:%M:%S" if frames[0].source == "video" else "%H:%M")),
        x2="shown_end:T",
        y=alt.Y("name:N", sort=alt.EncodingSortField("start", op="min"), title=None,
                axis=alt.Axis(labelLimit=260)),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=kinds, range=[KIND_COLORS[kind] for kind in kinds])),
        tooltip=[alt.Tooltip("name:N", title="Object"), alt.Tooltip("visit:Q", title="Visit"),
                 alt.Tooltip("from:N", title="First seen"), alt.Tooltip("to:N", title="Last seen")],
    ).properties(width="container", height=alt.Step(26)))


def _ms(moment) -> alt.DateTime:
    """Convert a datetime for use in a chart scale."""
    return alt.DateTime(year=moment.year, month=moment.month, date=moment.day, hours=moment.hour,
                        minutes=moment.minute, seconds=moment.second)


def _styled(chart):
    """Apply the shared dark styling."""
    return chart.configure(background="transparent").configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
        labelFontSize=12,
    ).configure_title(color=INK, anchor="start", fontSize=13).configure_legend(
        labelColor=INK, labelFontSize=12)
