from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_PATH = PROJECT_ROOT / "src" / "trace_to_eval" / "dashboard.py"

EXPECTED_TABS = {
    "Overview",
    "Evaluation runs",
    "Test cases",
    "Regression analysis",
    "Failures",
    "LLM judge",
}


def run_dashboard() -> AppTest:
    return AppTest.from_file(str(DASHBOARD_PATH)).run(timeout=30)


def get_data_source_selector(app: AppTest):
    selectors = [
        selector
        for selector in app.sidebar.selectbox
        if selector.label == "Data source"
    ]

    assert len(selectors) == 1
    return selectors[0]


def test_dashboard_renders_without_exceptions():
    app = run_dashboard()

    assert not app.exception


def test_dashboard_has_main_and_notebook_data_sources():
    app = run_dashboard()

    assert not app.exception

    data_source = get_data_source_selector(app)

    assert "Main" in data_source.options
    assert "Notebook" in data_source.options
    assert data_source.value == "Main"


def test_dashboard_switches_to_notebook_data_source():
    app = run_dashboard()

    get_data_source_selector(app).select("Notebook")
    app.run(timeout=30)

    assert not app.exception
    assert get_data_source_selector(app).value == "Notebook"


def test_dashboard_renders_all_six_tabs():
    app = run_dashboard()

    actual_tabs = {tab.label for tab in app.tabs}

    assert actual_tabs == EXPECTED_TABS


def test_dashboard_tabs_render_without_exceptions():
    app = run_dashboard()

    assert len(app.tabs) == 6

    for tab in app.tabs:
        assert not tab.exception, (
            f"Tab '{tab.label}' raised an exception: {tab.exception}"
        )
