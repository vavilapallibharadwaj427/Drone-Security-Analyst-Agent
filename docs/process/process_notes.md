# Process notes

How this project was built with Claude Code. Useful for the process part of the video.

## Method
1. `CLAUDE.md` set the goal, stack, folder layout, output formats and working rules.
2. The work was split into nine phases, each with its own prompt.
3. Phases 1 to 4 started with a plan that was approved before coding. From the end of Phase 4, Claude
   was told to finish the rest without stopping for approval.
4. Tests ran after every phase.

## Problems found along the way

| Problem | How it was found | Fix |
|---|---|---|
| Gemini logged scenery: "Tree spotted at backyard" | Running the pipeline live | Accept only a fixed list of object types |
| A Gemini call could hang for minutes, ignoring its own timeout | Timing live calls | A hard 15-second limit, and a pause after repeated failures |
| The larger Gemini models kept timing out | Timing several models | Use two lighter models, one as backup |
| A car that passed twice could look parked | Reviewing the rules | Restart the parking time if the zone was seen empty |
| Windows Smart App Control blocked scikit-learn | Running the tests | Replace it with a small TF-IDF written in numpy |
| A white car and a blue car were merged in the real video | Processing real captions | Understand attributes sent as plain text |
| "Dark top" and "dark jacket" counted as two people | Processing real captions | Treat different wording of the same thing as compatible |
| Charts ran off the page | Looking at screenshots | Separate charts with aligned time axes |

## Screenshots to take
- The first prompt and `CLAUDE.md`
- A test run in the terminal
- `src/rules.yaml` and `src/prompts.py`
- The dashboard in both modes

Check every screenshot for API keys before using it.
