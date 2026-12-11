from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_streamlit_app_loads_without_errors():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    assert not app.exception

