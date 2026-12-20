# Drone Security Analyst Agent

A prototype agent that watches a property through a docked drone. It logs activity, remembers what
it has seen, raises alerts from clear rules, and answers questions about the day.

- [Feature specification](docs/feature_spec.md)
- [Architecture](docs/architecture.md)
- [Deployment steps](docs/deployment.md)

## Run the dashboard

Requires Python 3.12. In Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements-dev.txt
streamlit run app.py
```

It works without an API key, in mock mode. To use Gemini, copy `.env.example` to `.env` and add your
key there. Run `python -m src.llm` to check that Gemini responds.

## Use the command line

```bat
python -m src.pipeline --mock
python -m src.pipeline --mock --query "show all truck events"
python -m src.pipeline --mock --query "what happened between 02:00 and 03:00?"
```

`--mock` runs without Gemini. Results are saved to a SQLite database, `data/security.db`.

## Change the alert rules

Edit [src/rules.yaml](src/rules.yaml). No code changes are needed.

## Create the data again

```bat
python -m src.simulator --seed 42
python -m scripts.caption_video path\to\video.mp4 --every 2 --zone parking
```

The first command writes the simulated day. The same seed always gives an identical file. The second
captions a real video and needs a Gemini key.

## Run the tests

```bat
python -m pytest
```

## Credits

The sample video is `person-bicycle-car-detection.mp4` from
[Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Frames were sampled and resized.
