"""Opens the dashboard without a browser and uses its main controls in mock mode."""

import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    page = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not page.exception
    return page


def metrics(page):
    return {metric.label: metric.value for metric in page.metric}


def test_simulated_day_opens_in_mock_mode(app):
    numbers = metrics(app)
    assert (numbers["Frames processed"], numbers["Alerts"]) == ("246", "7")
    assert any("Mock mode" in box.value for box in app.info)


def test_real_video_opens(app):
    app.radio(key="source").set_value("Real video").run()
    assert not app.exception
    assert metrics(app)["Frames processed"] == "27"
    assert metrics(app)["Alerts"] == "0"


def test_example_question_gets_an_answer(app):
    button = next(b for b in app.button if b.label == "How many times did the blue truck come?")
    button.click().run()
    assert not app.exception
    assert any("2 visits" in text.value for text in app.markdown)


def test_moving_the_slider_shows_alerts(app):
    slider = app.slider(key="position")
    slider.set_value(slider.max).run()
    assert not app.exception
    assert any("Alerts so far: 7" in text.value for text in app.markdown)


def test_run_agent_starts_the_replay(app):
    next(b for b in app.button if "Run agent" in b.label).click().run()
    assert not app.exception
    assert app.session_state["playing"] is True
