import sys
from pathlib import Path


def test_dashboard_files_do_not_shadow_standard_library():
    """dashboard/ is on sys.path under Streamlit, so a file such as profile.py would replace Python's own."""
    names = {p.stem for p in (Path(__file__).resolve().parents[1] / "dashboard").glob("*.py")}
    assert not names & (set(sys.stdlib_module_names) - {"__init__"})
