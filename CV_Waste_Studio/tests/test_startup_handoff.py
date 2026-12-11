"""Startup from Conda base: open the managed environment directly when cached (one window)."""
from pathlib import Path
import sys
from unittest.mock import patch

import greenplast_launcher as launcher


def test_cached_environment_starts_managed_python_without_a_window(tmp_path):
    env = tmp_path / "env"
    with patch.object(launcher, "cached_environment", return_value=("conda", env, {"ok": True})), \
         patch.object(launcher, "env_python", return_value=tmp_path / "env" / "python"), \
         patch.object(launcher, "process_environment", return_value={}), \
         patch.object(launcher.subprocess, "Popen") as popen, \
         patch.object(launcher, "another_instance_running", return_value=False), \
         patch.object(launcher, "Studio") as studio:
        launcher.main([])
    args = popen.call_args.args[0]
    assert args[0] == str(tmp_path / "env" / "python")
    assert args[-4:] == ["--env-prefix", str(env), "--conda-exe", "conda"]
    studio.assert_not_called()


def test_new_instance_flag_is_passed_on(tmp_path):
    with patch.object(launcher, "cached_environment", return_value=("conda", tmp_path, {"ok": True})), \
         patch.object(launcher, "env_python", return_value=tmp_path / "python"), \
         patch.object(launcher, "process_environment", return_value={}), \
         patch.object(launcher.subprocess, "Popen") as popen:
        assert launcher.handoff_to_cached_environment(allow_multiple=True)
    assert popen.call_args.args[0][-1] == "--new-instance"


def test_no_cache_keeps_the_setup_window():
    with patch.object(launcher, "cached_environment", return_value=None), \
         patch.object(launcher.subprocess, "Popen") as popen:
        assert launcher.handoff_to_cached_environment() is False
    popen.assert_not_called()


def test_already_in_managed_python_does_not_relaunch(tmp_path):
    with patch.object(launcher, "cached_environment", return_value=("conda", tmp_path, {"ok": True})), \
         patch.object(launcher, "env_python", return_value=Path(sys.executable)), \
         patch.object(launcher.subprocess, "Popen") as popen:
        assert launcher.handoff_to_cached_environment() is False
    popen.assert_not_called()


def test_start_failure_falls_back_to_setup_window(tmp_path):
    with patch.object(launcher, "cached_environment", return_value=("conda", tmp_path, {"ok": True})), \
         patch.object(launcher, "env_python", return_value=tmp_path / "python"), \
         patch.object(launcher, "process_environment", return_value={}), \
         patch.object(launcher.subprocess, "Popen", side_effect=OSError("missing")):
        assert launcher.handoff_to_cached_environment() is False
