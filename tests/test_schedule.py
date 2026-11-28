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


def test_install_waits_for_bootout_and_reports_load_failure(tmp_path, monkeypatch, capsys):
    import subprocess

    from pnews import schedule

    calls = []
    state = {"loaded_checks": 2}  # launchd still lists the old agent for two checks after bootout

    def fake_launchctl(*args, check=True):
        calls.append(args[0])
        if args[0] == "print":
            state["loaded_checks"] -= 1
            return subprocess.CompletedProcess(args, 0 if state["loaded_checks"] >= 0 else 113, "", "")
        if args[0] == "bootstrap":
            return subprocess.CompletedProcess(args, 5, "", "Bootstrap failed: 5: Input/output error")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(schedule, "_launchctl", fake_launchctl)
    monkeypatch.setattr(schedule, "AGENT_PATH", tmp_path / "agent.plist")
    monkeypatch.setattr(schedule, "LOG_PATH", tmp_path / "logs" / "collect.log")
    monkeypatch.setattr(schedule.time, "sleep", lambda s: None)
    monkeypatch.setattr(schedule.shutil, "which", lambda name: "/opt/uv/bin/uv")
    assert schedule.install((0,), "2026", run_now=True) == 1  # clear failure, no traceback
    assert calls.index("bootout") < calls.index("bootstrap")
    assert calls.count("print") == 3 and calls.count("bootstrap") == 3  # waited, then retried loading
    assert "kickstart" not in calls and "could not load" in capsys.readouterr().err
