# Report material

Raw material for the report. Rewrite it in your own words.

## 1. Design decisions

| Choice | Alternatives | Why |
|---|---|---|
| Rules decide alerts, the LLM explains them | Let the LLM decide | The same footage always gives the same alerts. Each rule can be tested, and alerts still fire when Gemini is down |
| Word parser first, LLM only when unsure | Send every frame to the LLM | In the simulated day only 1 of 246 frames needs the LLM, so it is faster and cheaper |
| Rules in a YAML file | Rules written in code | The owner can change a limit without programming, and a misspelled field gives an error |
| Match objects by description | Image embeddings, license plates | Simple, explainable and works on text. Its weakness is look-alikes |
| SQLite | PostgreSQL | No server to run, and enough for one property. PostgreSQL is the plan for many |
| Gemini embeddings with our own TF-IDF as backup | scikit-learn, vector database | Search still works without a key. The day has 246 short texts, so a large library is not needed |
| Our own tool loop for the agent | LangChain | The loop is short and easy to explain, and it checks the frame IDs the LLM cites |
| Two light Gemini models, one as backup | One larger model | The larger models timed out during testing, while the light ones answered in seconds |
| Video captioned in advance | Caption while the app runs | The demo does not depend on live calls, and captions are the same for every visitor |
| Mock mode | Require an API key | Tests and the demo always work |

## 2. Assumptions

**Scenario**
- The property, coordinates and date (14 December 2026) are fictional.
- The drone flies about one patrol an hour and is fully charged at the start of each.
- Telemetry is recorded only in flight. Wind speed was added because one rule needs it.
- The blue Ford F150 is not on the known-vehicle list. The resident's silver Toyota Camry is.
- Two things were added to the planned scenario: the Camry, and a person in an orange vest at the
  fence at 11:20.

**Memory**
- A vehicle unseen for over 60 minutes starts a new visit, unless it was parked and its zone has not
  been seen empty.
- A person unseen for over 10 minutes is treated as a new person.

**Rules**
- Night is 22:00 to 05:00. The restricted zones are the perimeter fence and the backyard.
- The same rule cannot alert about the same object again for 30 minutes. A returning vehicle alerts
  once per visit.
- Loitering needs three frames in a row, so it fires at 00:03. The message shows when it began, 00:01.
- If a person triggers both loitering and intrusion, only the more serious alert is raised.
- Wind above 12 m/s or altitude above 40 m is unsafe.

**Real video**
- The zone is set to parking, the start time to 14:00, and the telemetry is made up.

## 3. Example outputs from a real run

### Frame descriptions

| Frame | Time | Source | Description |
|---|---|---|---|
| F0002 | 00:01 | Simulated | Person in dark hoodie standing at main gate, looking around. |
| F0033 | 02:30 | Simulated | Unknown person with backpack climbing perimeter fence. |
| F0084 | 08:15 | Simulated | Blue Ford F150 entering driveway. |
| F0010 | 14:00:18 | Real video, captioned by Gemini | A white SUV is driving across the parking lot. |
| F0024 | 14:00:46 | Real video, captioned by Gemini | A light blue car drives through a parking lot while a person rides a bicycle in the background. |

### Alerts

| Severity | Message | Recommendation | Explanation |
|---|---|---|---|
| HIGH | Person loitering at main gate, 00:01. | Dispatch guard to main gate and keep the drone on this person. | A person in a dark hoodie has been lingering at the main gate since 00:01 and remains there in the latest frame. Because they have occupied this location for 2 minutes across 3 frames, this activity warrants attention. (gemini) |
| CRITICAL | Person intruding at perimeter fence, 02:30. | Dispatch guard to perimeter fence now, call the owner and prepare to call the police. | A person carrying a backpack was first seen at 02:30 appearing in a single frame. The latest frame shows this individual climbing at the perimeter fence with no earlier sightings today. (gemini) |
| LOW | Person in restricted zone at perimeter fence, 11:20. | Check whether this person is authorized to be at perimeter fence. | Not used at this severity |
| MEDIUM | White sedan parked at garage for 33 minutes, 13:33. | Send guard to garage to check the vehicle and note its license plate. | Not used at this severity |
| MEDIUM | Unsafe flying conditions at backyard (wind 16.5 m/s, altitude 47 m), 15:20. | Lower the drone to its normal altitude and pause the patrol until the wind drops. | Not used at this severity |
| MEDIUM | Blue Ford F150 returned to driveway for its 2nd visit today, 17:40. | Ask the owner whether Blue Ford F150 is expected. If so, add it to the known list. | Not used at this severity |
| HIGH | Drone battery low at 19.5%, 21:00. | Return drone to dock now and recharge before the next patrol. | At 21:00, DRONE-01 was over the driveway with a low battery of 19.5%. This situation deserves attention because the drone was operating at an altitude of 29 meters while facing a wind speed of 5.3 m/s. (gemini) |

### Questions and answers

**How many times did the blue truck come?** (simulated day, answered by gemini in 1.4 s)

The blue truck came 2 times today.

- First visit arrived at the driveway at 08:15 (F0084, 08:15), stopped at the garage at 08:18 (F0085, 08:18), and left via the driveway at 08:24 (F0087, 08:24).
- Second visit arrived at the driveway at 17:40 (F0185, 17:40), stopped at the garage at 17:43 (F0186, 17:43), and departed through the driveway at 17:48 (F0188, 17:48).

**Was it there in the morning?** (simulated day, answered by gemini in 3.0 s)

Yes, the blue truck was there in the morning.

- It arrived at the driveway at 08:15 (F0084, 08:15).
- It stopped at the garage at 08:18 (F0085, 08:18).
- It departed via the driveway at 08:24 (F0087, 08:24).

**What happened after midnight?** (simulated day, answered by gemini in 1.6 s)

Two security alerts were raised after midnight:
- HIGH severity: Person loitering at the main gate at 00:03 (F0002, 00:01). Recommendation: Dispatch guard to main gate and keep the drone on this person.
- CRITICAL severity: Person intruding at the perimeter fence at 02:30 (F0033, 02:30). Recommendation: Dispatch guard to perimeter fence now, call the owner and prepare to call the police.

Other activity after midnight included:
- A silver Toyota Camry parked in the parking area (F0001, 00:00).
- Cats spotted walking around the garage and backyard (F0022, 01:30; F0047, 04:12; F0052, 04:31).

**What objects were in the video?** (real video, answered by gemini in 2.5 s)

The video recorded multiple people and vehicles in the parking zone:

* A person in a dark top (P001) was spotted walking, standing, and cycling (F0002, 14:00:02 to unverified frame, 14:00:48).
* A white SUV (V002) was spotted driving (F0009, 14:00:16 to F0010, 14:00:18).
* A white bicycle (V003) was spotted stopped and being ridden (F0014, 14:00:26 to F0025, 14:00:48).
* A person in a light gray top (P004) was spotted walking (F0022, 14:00:42 to F0023, 14:00:44).
* A blue car (V005) was spotted stopped and driving (F0023, 14:00:44 to F0025, 14:00:48).

**What happened after midnight?** (simulated day, mock mode without Gemini)

52 frames from 00:00 to 04:31, with 2 alerts.
- **HIGH alert**: Person loitering at main gate, 00:01. (F0002, F0003, F0004)
- **CRITICAL alert**: Person intruding at perimeter fence, 02:30. (F0033)
- Silver Toyota Camry (known vehicle): 1 visit (F0001, 00:00)
- Person in dark hoodie: 1 visit (F0002, 00:01)
- Person with backpack: 1 visit (F0033, 02:30)

**One-sentence summary, simulated day** (gemini): This drone footage shows a critical perimeter fence intrusion, a person loitering at the main gate, and a white sedan parked at the garage, alongside other detections.

**One-sentence summary, real video** (gemini): This drone footage shows a person in a dark top, a white SUV, and a white bicycle on your property without any safety violations.

In the video answer, "unverified frame" is the agent's check at work. Gemini cited a frame ID that no
tool had returned, so the agent removed it.

## 4. Test results

All 207 tests pass, without an API key.

| Test file | Tests | What it checks |
|---|---|---|
| test_simulator | 41 | The day is repeatable and every planted incident is at the right time |
| test_ingest | 4 | Frames get the closest telemetry and arrive in order |
| test_detection | 26 | Objects are read correctly, and LLM failures are handled |
| test_memory | 29 | Repeat visits, parking time and look-alikes |
| test_rules | 23 | Every rule, repeat suppression and explanations |
| test_index | 34 | Queries by time, object and free text |
| test_agent | 23 | Answers, citations, tool errors and the real video |
| test_scenarios | 22 | The assignment's scenarios, random input and emergencies |
| test_app | 5 | The dashboard opens and its main controls work |

Key scenarios:

| Scenario | Expected | Result |
|---|---|---|
| Blue F150 at 08:15 and 17:40 | Logged both times, one vehicle with two visits | Pass |
| Repeat vehicle | Alert on the second visit only | Pass |
| Person at the gate at 00:01 | One HIGH alert | Pass |
| Person at the fence at 02:30 | CRITICAL alert | Pass |
| Daytime delivery | Logged, no alert | Pass |
| Battery below 20% | HIGH safety alert | Pass |
| Loitering over six frames | One alert, not six | Pass |
| Two intruders at once | Two CRITICAL alerts | Pass |
| Ten random days with odd input | No crash, and every alert cites real frames | Pass |

## 5. Limitations
- The simulated day uses text in place of images. Only the 53-second video uses real ones.
- The rules were tested on a scenario written for this project, so there is no accuracy figure for
  real-world footage.
- Objects are matched by description. In the real video, the person walking and the person with the
  bicycle both wear dark tops and are counted as one, which may be wrong.
- A vehicle that leaves and returns within 60 minutes counts as the same visit.
- Without Gemini, unusual wording can be missed and free-text search only matches words.
- The agent checks that cited frames exist in the tool results, not that every sentence is correct.
- Memory covers one day and one drone.

## 6. Next steps
1. Test on labeled real footage, and measure missed and false alerts.
2. Add a small object detector to skip empty frames and follow objects between frames.
3. Match objects with image embeddings and license plates.
4. Send alerts to a phone, and let the owner mark them as correct or false.
5. Keep memory across days, to learn which visitors are normal.

## 7. Cost and speed

Measured on this project's video frames: one caption uses about 1,430 input and 244 output tokens, and
took 0.7 to 2.2 seconds over seven calls. Gemini 3.5 Flash-Lite costs $0.30 per million input tokens and
$2.50 per million output tokens ([pricing](https://aistudio.google.com/docs/pricing), checked
19 December 2026), so one frame costs about $0.001.

In the simulated day the drone flies for 666 minutes, and 63 of 246 frames (26%) contain something. The
last column assumes a detector that passes on only that share.

| One frame every | Calls per drone per day | Cost per day | Calls with gating | Cost with gating |
|---|---|---|---|---|
| 2 seconds | 19,980 | $20.76 | 5,117 | $5.32 |
| 10 seconds | 3,996 | $4.15 | 1,023 | $1.06 |
| 60 seconds | 666 | $0.69 | 171 | $0.18 |

Gating cuts the cost by about 74% here. These are estimates: a real property may be busier or quieter,
and a detector will make mistakes.
