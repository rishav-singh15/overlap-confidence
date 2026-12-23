"""The app opens without errors, and still does after its controls are used."""

import pytest

from src import config as c

pytestmark = pytest.mark.skipif(
    not (c.SUMMARY / "examples.csv").exists(), reason="the experiment has not been run yet"
)


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(c.ROOT / "app" / "app.py"), default_timeout=60).run()


def test_opens_with_five_tabs(app):
    assert not app.exception
    assert len(app.tabs) == 5


def test_every_overlap_and_model_can_be_chosen(app):
    for overlap in c.OVERLAPS:
        app.select_slider[0].set_value(overlap).run()
        assert not app.exception
    for model in c.MODELS:
        app.radio(key="trade-model").set_value(model).run()
        assert not app.exception
    for model in (c.REGRESSION, c.BAYES):
        app.radio(key="stress-model").set_value(model).run()
        app.radio(key="stress-overlap").set_value(0.8).run()
        app.radio(key="company-model").set_value(model).run()
        assert not app.exception


def test_every_example_company_opens_and_reveals_its_truth(app):
    for position in range(len(app.selectbox[0].options)):
        app.selectbox[0].select_index(position).run()
        app.toggle[0].set_value(True).run()
        assert not app.exception
