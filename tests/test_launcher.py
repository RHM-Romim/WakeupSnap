"""Tests for WindowsAppLauncher resolution, focusing, and launching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from wakeupsnap.core.models import AppTarget
from wakeupsnap.launcher.startup import get_startup_command
from wakeupsnap.launcher.windows_launcher import WindowsAppLauncher, resolve_executable


def test_startup_command_points_to_wakeupsnap() -> None:
    cmd = get_startup_command()
    assert "wakeupsnap" in cmd.lower()


def test_launcher_reports_missing_or_empty_target() -> None:
    launcher = WindowsAppLauncher()
    res_empty = launcher.launch(AppTarget(name="Empty", executable="", focus_existing=False))
    assert res_empty.success is False
    assert res_empty.action == "error"

    res_missing = launcher.launch(
        AppTarget(name="Missing", executable=r"Z:\does\not\exist\fake_app.exe", focus_existing=False)
    )
    assert res_missing.success is False
    assert "not found" in res_missing.message.lower()


def test_launcher_focuses_existing_window_before_spawning(tmp_path: Path) -> None:
    fake_exe = tmp_path / "Antigravity.exe"
    fake_exe.write_bytes(b"")

    launcher = WindowsAppLauncher()
    target = AppTarget(
        name="Antigravity",
        executable=str(fake_exe),
        focus_existing=True,
        window_title_hint="Antigravity",
    )

    with (
        patch("wakeupsnap.launcher.windows_launcher._try_focus_window_windows", return_value=True) as mock_focus,
        patch("wakeupsnap.launcher.windows_launcher.subprocess.Popen") as mock_popen,
    ):
        res = launcher.launch(target)
        assert res.success is True
        assert res.action == "focused"
        mock_focus.assert_called_once()
        mock_popen.assert_not_called()


def test_launcher_spawns_process_when_not_already_running(tmp_path: Path) -> None:
    fake_exe = tmp_path / "Antigravity.exe"
    fake_exe.write_bytes(b"")
    assert resolve_executable(str(fake_exe)) == str(fake_exe)

    launcher = WindowsAppLauncher()
    target = AppTarget(
        name="Antigravity",
        executable=str(fake_exe),
        arguments="--reuse-window",
        focus_existing=True,
        window_title_hint="Antigravity",
    )

    with (
        patch("wakeupsnap.launcher.windows_launcher._try_focus_window_windows", return_value=False),
        patch("wakeupsnap.launcher.windows_launcher.subprocess.Popen") as mock_popen,
    ):
        res = launcher.launch(target)
        assert res.success is True
        assert res.action == "launched"
        mock_popen.assert_called_once()
        called_cmd = mock_popen.call_args.args[0]
        assert called_cmd == [str(fake_exe), "--reuse-window"]
