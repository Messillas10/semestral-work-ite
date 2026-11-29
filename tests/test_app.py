"""Tests for app.py: run the Streamlit app without a browser (AppTest).

The app uses the real dataset, so these tests take a few seconds.
"""

import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def test_app_runs():
    """The app starts without errors and shows 2016 by default (Curry, correct)."""

    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception  # NO ERROR WHILE RUNNING

    assert app.metric[0].value == "Stephen Curry"  # PREDICTED MVP OF 2016

    assert len(app.success) == 1  # GREEN "CORRECT" MESSAGE


def test_app_wrong_season():
    """Choosing 2005 shows the miss: the real MVP was Steve Nash."""

    app = AppTest.from_file(APP, default_timeout=60).run()

    app.selectbox[0].select(2005).run()  # CHANGE THE SEASON LIKE A USER

    assert "Steve Nash" in app.error[0].value  # RED "WRONG" MESSAGE
