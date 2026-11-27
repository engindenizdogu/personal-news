import plistlib
import shlex
from pathlib import Path

import pytest

from pnews.schedule import LABEL, _hours, build_plist


def test_build_plist_runs_collect_from_repo_on_calendar_hours(tmp_path):
    repo = tmp_path / "repo with space"
    log = repo / "logs" / "collect.log"
    p = build_plist(repo, "/opt/uv/bin/uv", (0, 12), "2026", log)

    assert p["Label"] == LABEL
    assert p["WorkingDirectory"] == str(repo)
    # Calendar intervals (not StartInterval): launchd runs a missed slot on wake.
    assert p["StartCalendarInterval"] == [{"Hour": 0, "Minute": 0}, {"Hour": 12, "Minute": 0}]
    assert "StartInterval" not in p
    assert p["StandardOutPath"] == p["StandardErrorPath"] == str(log)
    assert p["EnvironmentVariables"]["PATH"].startswith("/opt/uv/bin:")

    shell, flag, script = p["ProgramArguments"]
    assert (shell, flag) == ("/bin/sh", "-c")
    command = script.split("exec ", 1)[1]
    assert shlex.split(command) == [
        "/opt/uv/bin/uv", "run", "--project", str(repo), "python", "-m", "pnews.collect", "--since", "2026",
    ]
    plistlib.dumps(p)  # serializable as a plist


def test_hours_parsing():
    assert _hours("18,0,6,6") == (0, 6, 18)
    with pytest.raises(Exception):
        _hours("24")
