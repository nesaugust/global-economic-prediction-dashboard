from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pipeline.clean import build_panel, validate
from pipeline.run import FEATURES, add_targets
from pipeline.scores import add_risk_scores

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def panel():
    return build_panel()


def test_panel_passes_every_check(panel):
    failed = [name for name, ok in validate(panel).items() if not ok]
    assert failed == []


def test_validation_catches_constant_filling(panel):
    """Guards against the median-fill mistake in the first version."""
    filled = panel.assign(Inflation=panel["Inflation"].fillna(panel["Inflation"].median()))
    assert not validate(filled)["inflation is not dominated by one filled value"]


def test_targets_come_from_the_following_year(panel):
    data = add_targets(panel).set_index(["Country", "Year"])
    assert data.loc[("Australia", 2018), "Next_GDP_Growth"] == data.loc[("Australia", 2019), "GDP_Growth"]
    assert not [f for f in FEATURES if f.startswith("Next_")]


def test_risk_score_is_bounded_and_covers_each_year_once(panel):
    scores = add_risk_scores(panel)
    assert scores["Global_Risk_Score"].between(0, 100).all()
    assert not scores.duplicated(["Country", "Year"]).any()


@pytest.mark.parametrize("page", range(8))
def test_every_dashboard_page_renders(page):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[page]).run()
    assert not app.exception


def test_dashboard_data_is_up_to_date(panel):
    saved = pd.read_csv(APP.parent / "processed_global_economy_data.csv")
    assert len(saved) == len(panel)
