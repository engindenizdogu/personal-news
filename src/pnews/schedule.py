"""Schedule `pnews.collect` with macOS launchd so feeds are fetched while the project runs.

Several feeds keep only a few days of items (BBC, Nature, HackerNoon), so without a
regular fetch their items are lost. launchd (not cron) because a run missed while the
laptop sleeps is started on wake.

    uv run python -m pnews.schedule install     # write the agent, load it, run once now
    uv run python -m pnews.schedule status      # loaded? last exit code; tail of the log
    uv run python -m pnews.schedule uninstall   # unload and delete the agent

The agent runs `uv run python -m pnews.collect --since 2026` from the repo root and
appends its output, with a timestamp per run, to `logs/collect.log` (git-ignored).
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

LABEL = "com.pnews.collect"
DEFAULT_HOURS = (0, 6, 12, 18)
REPO = Path(__file__).resolve().parents[2]
AGENT_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG_PATH = REPO / "logs" / "collect.log"


def build_plist(repo: Path, uv: str, hours: tuple[int, ...], since: str, log_path: Path) -> dict:
    """The launchd job definition. A shell wrapper stamps each run in the log."""
    collect = [uv, "run", "--project", str(repo), "python", "-m", "pnews.collect", "--since", since]
    script = 'echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ)"; exec ' + shlex.join(collect)
    return {
        "Label": LABEL,
        "ProgramArguments": ["/bin/sh", "-c", script],
        "WorkingDirectory": str(repo),
        "StartCalendarInterval": [{"Hour": h, "Minute": 0} for h in hours],
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
        "EnvironmentVariables": {"PATH": f"{Path(uv).parent}:/usr/bin:/bin"},
        "RunAtLoad": False,
    }


def _launchctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _unload(timeout_s: float = 10.0) -> None:
    """bootout the agent and wait until launchd has really removed it (bootout returns early)."""
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=False)
    deadline = time.monotonic() + timeout_s
    while _launchctl("print", f"{_domain()}/{LABEL}", check=False).returncode == 0 and time.monotonic() < deadline:
        time.sleep(0.25)


def _load(retries: int = 3) -> subprocess.CompletedProcess:
    """bootstrap the agent; retried because launchd can still be busy with the previous bootout."""
    for attempt in range(retries):
        res = _launchctl("bootstrap", _domain(), str(AGENT_PATH), check=False)
        if res.returncode == 0:
            break
        time.sleep(1.0 * (attempt + 1))
    return res


def install(hours: tuple[int, ...], since: str, run_now: bool) -> int:
    uv = shutil.which("uv")
    if not uv:
        print("uv not found on PATH", file=sys.stderr)
        return 1
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plist = build_plist(REPO, uv, hours, since, LOG_PATH)
    # Reinstall cleanly if an older version is loaded.
    _unload()
    with AGENT_PATH.open("wb") as f:
        plistlib.dump(plist, f)
    res = _load()
    if res.returncode != 0:
        print(f"wrote {AGENT_PATH} but launchctl could not load it: {res.stderr.strip() or res.returncode}",
              file=sys.stderr)
        print("try again: uv run python -m pnews.schedule install", file=sys.stderr)
        return 1
    print(f"installed {AGENT_PATH}")
    print(f"runs daily at {', '.join(f'{h:02d}:00' for h in hours)} (local time); log: {LOG_PATH}")
    if run_now:
        _launchctl("kickstart", f"{_domain()}/{LABEL}")
        print("started one run now; check it with: uv run python -m pnews.schedule status")
    return 0


def uninstall() -> int:
    _unload()
    if AGENT_PATH.exists():
        AGENT_PATH.unlink()
        print(f"removed {AGENT_PATH}")
    else:
        print("not installed")
    return 0


def status(lines: int) -> int:
    res = _launchctl("print", f"{_domain()}/{LABEL}", check=False)
    if res.returncode != 0:
        print("not loaded")
    else:
        keep = ("state =", "last exit code", "runs =")
        for line in res.stdout.splitlines():
            if line.strip().startswith(keep):
                print(line.strip())
    if LOG_PATH.exists():
        print(f"--- last {lines} lines of {LOG_PATH}")
        print("\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-lines:]))
    return 0


def _hours(text: str) -> tuple[int, ...]:
    hours = tuple(sorted({int(h) for h in text.split(",")}))
    if not hours or any(not 0 <= h <= 23 for h in hours):
        raise argparse.ArgumentTypeError("hours must be 0-23, comma-separated")
    return hours


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_in = sub.add_parser("install", help="write and load the launchd agent")
    p_in.add_argument("--hours", type=_hours, default=DEFAULT_HOURS, help="local hours to run, e.g. 0,6,12,18")
    p_in.add_argument("--since", default="2026", help="passed to pnews.collect --since")
    p_in.add_argument("--no-run-now", action="store_true", help="don't start a run right after installing")
    sub.add_parser("uninstall", help="unload and delete the agent")
    p_st = sub.add_parser("status", help="show whether the agent is loaded and the end of the log")
    p_st.add_argument("--lines", type=int, default=20)
    args = ap.parse_args(argv)

    if sys.platform != "darwin":
        print("launchd is macOS only; use cron or a systemd timer elsewhere", file=sys.stderr)
        return 1
    if args.cmd == "install":
        return install(args.hours, args.since, not args.no_run_now)
    if args.cmd == "uninstall":
        return uninstall()
    return status(args.lines)


if __name__ == "__main__":
    sys.exit(main())
