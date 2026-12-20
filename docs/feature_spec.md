# Feature Specification: Drone Security Analyst Agent

## Value to the property owner

A docked drone records far more footage than anyone has time to watch. This agent watches it
instead. It logs who and what appears on the property, remembers earlier sightings so it can
tell a first visit from a repeat one, and raises an alert with a recommended action when
something breaks a security or safety rule. The owner can then ask "what happened after
midnight?" and get an answer that points to the exact frames.

## Key requirements

### 1. Detect and log activity with context
The agent turns telemetry and video frames into a readable log, and recognises an object it
has already seen that day.

Acceptance criteria:
- Each frame is matched to the telemetry reading closest to it in time.
- Each detected object gives a log line in this format:
  `Blue Ford F150 spotted at garage, 12:00.`
- The blue Ford F150 that arrives at 08:15 and 17:40 is tracked as one vehicle with two visits.

### 2. Raise clear alerts without flooding the owner
Defined rules decide when to alert. Each alert has a severity and a recommended action.

Acceptance criteria:
- A person at the main gate from 00:01 to 00:04 raises one HIGH alert, not one per frame:
  `Person loitering at main gate, 00:01.`
- A person at the perimeter fence at 02:30 raises a CRITICAL alert.
- A drone battery below 20% raises a HIGH safety alert that recommends returning to dock.
- A daytime delivery van is logged but raises no alert.
- Every alert names the frames that triggered it.

### 3. Make the whole day searchable
Every frame is indexed, so the owner can look back without watching footage.

Acceptance criteria:
- Frames can be found by time range, by object and by free text.
- "Show all truck events" returns the F150 sightings, even though the frames never say "truck".
- The agent's answers cite frame IDs and times.
- All of this works without an API key, using mock mode.
