"""Startup update check: version compare, zip update and git update."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
from unittest.mock import patch

import pytest

import studio_updater as updater


def test_version_compare():
    assert updater.is_newer("19.6.1", "19.6.0")
    assert updater.is_newer("20", "19.9.9")
    assert updater.is_newer("19.10.0", "19.9.0")
    assert not updater.is_newer("19.6", "19.6.0")
    assert not updater.is_newer("19.5.9", "19.6.0")
    assert updater.is_newer("19.6.0", "")


def _zip(files, top="owner-CV-Waste-Tools-abc123"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(top + "/", "")
        for name, data in files.items():
            archive.writestr(f"{top}/{name}", data)
    return buffer.getvalue()


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(updater, "STATE_FILE", tmp_path / "config" / "update_state.json")
    monkeypatch.setattr(updater, "BACKUP_DIR", tmp_path / "config" / "update_backups")
    return tmp_path / "config"


def test_zip_update_replaces_backs_up_and_keeps_local_files(tmp_path, config_dir):
    app = tmp_path / "app"
    (app / "logs").mkdir(parents=True)
    (app / "studio.py").write_text("old")
    (app / "same.py").write_text("same")
    (app / "mine.txt").write_text("my notes")
    (app / "logs" / "run.log").write_text("local log")
    data = _zip({
        "CV_Waste_Studio/version.json": '{"version": "19.7.0"}',
        "CV_Waste_Studio/studio.py": "new",
        "CV_Waste_Studio/same.py": "same",
        "CV_Waste_Studio/START.sh": "#!/bin/bash\r\necho hi\r\n",
        "CV_Waste_Studio/logs/run.log": "remote log",
        "CV_Waste_Studio/sub/new_module.py": "x = 1",
        "README.md": "outside the subdir",
    })
    count = updater.apply_zip(data, "CV_Waste_Studio", app, log=lambda m: None)
    assert count == 4  # version.json, studio.py, START.sh, sub/new_module.py
    assert (app / "studio.py").read_text() == "new"
    assert (app / "mine.txt").read_text() == "my notes"
    assert (app / "logs" / "run.log").read_text() == "local log"
    assert (app / "sub" / "new_module.py").exists()
    assert not (app / "README.md").exists()
    backups = list((config_dir / "update_backups").iterdir())
    assert (backups[0] / "studio.py").read_text() == "old"
    assert not (backups[0] / "same.py").exists()
    if os.name != "nt":
        assert (app / "START.sh").read_bytes() == b"#!/bin/bash\necho hi\n"
        assert os.access(app / "START.sh", os.X_OK)


def test_zip_without_version_file_changes_nothing(tmp_path, config_dir):
    app = tmp_path / "app"
    app.mkdir()
    (app / "studio.py").write_text("old")
    with pytest.raises(updater.UpdateError):
        updater.apply_zip(_zip({"Other/studio.py": "new"}), "CV_Waste_Studio", app)
    assert (app / "studio.py").read_text() == "old"


def test_zip_mode_check_uses_update_source(tmp_path, config_dir):
    app = tmp_path / "app"
    app.mkdir()
    (app / "version.json").write_text('{"version": "19.6.0"}')
    (app / "update_source.json").write_text(json.dumps(
        {"owner": "someone", "repo": "CV-Waste-Tools", "branch": "main",
         "subdir": "CV_Waste_Studio"}))
    with patch.object(updater, "git_checkout", return_value=None), \
         patch.object(updater, "_token", return_value=""), \
         patch.object(updater, "_request",
                      return_value=b'{"version": "19.7.0", "notes": "n"}') as request:
        info = updater.check_for_update(app)
    assert request.call_args.args[0] == ("https://raw.githubusercontent.com/someone/CV-Waste-Tools"
                                         "/main/CV_Waste_Studio/version.json")
    with patch.object(updater, "git_checkout", return_value=None), \
         patch.object(updater, "_token", return_value="secret"), \
         patch.object(updater, "_request", return_value=b'{"version": "19.7.0"}') as request:
        updater.check_for_update(app, respect_skip=False)
    assert request.call_args.args[0] == ("https://api.github.com/repos/someone/CV-Waste-Tools"
                                         "/contents/CV_Waste_Studio/version.json?ref=main")
    assert info["remote"] == "19.7.0" and info["method"] == "zip"
    updater.skip_version("19.7.0")
    with patch.object(updater, "git_checkout", return_value=None), \
         patch.object(updater, "_request", return_value=b'{"version": "19.7.0"}'):
        assert updater.check_for_update(app) is None
        assert updater.check_for_update(app, respect_skip=False) is not None


def test_missing_owner_is_reported(tmp_path, config_dir):
    app = tmp_path / "app"
    app.mkdir()
    (app / "version.json").write_text('{"version": "19.6.0"}')
    with patch.object(updater, "git_checkout", return_value=None), \
         pytest.raises(updater.UpdateError, match="owner"):
        updater.check_for_update(app)


def _run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True,
                   env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                            GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t"))


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_checkout_check_and_pull(tmp_path, config_dir):
    origin = tmp_path / "origin.git"
    _run("git", "init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    work = tmp_path / "work"
    _run("git", "clone", str(origin), str(work), cwd=tmp_path)
    studio = work / "CV_Waste_Studio"
    studio.mkdir()
    (studio / "version.json").write_text('{"version": "19.6.0"}')
    (studio / "studio.py").write_text("old")
    _run("git", "add", ".", cwd=work)
    _run("git", "commit", "-m", "v1", cwd=work)
    _run("git", "push", "-u", "origin", "main", cwd=work)

    local = tmp_path / "local"  # the user's copy
    _run("git", "clone", str(origin), str(local), cwd=tmp_path)
    app = local / "CV_Waste_Studio"
    assert updater.check_for_update(app) is None

    (studio / "version.json").write_text('{"version": "19.7.0", "notes": "new"}')
    (studio / "studio.py").write_text("new")
    _run("git", "commit", "-am", "v2", cwd=work)
    _run("git", "push", cwd=work)

    info = updater.check_for_update(app)
    assert info["method"] == "git" and info["remote"] == "19.7.0" and info["local"] == "19.6.0"
    updater.apply_update(app, log=lambda m: None)
    assert (app / "studio.py").read_text() == "new"
    assert updater.check_for_update(app) is None


def test_restart_uses_same_arguments(monkeypatch):
    released = []
    monkeypatch.setattr(updater.sys, "argv", ["greenplast_launcher.py", "--env-prefix", "e",
                                              "--conda-exe", "c"])
    with patch.object(updater.subprocess, "Popen") as popen:
        updater.restart_studio(lambda: released.append(True))
    args = popen.call_args.args[0]
    assert args[2].endswith("greenplast_launcher.py")
    assert args[3:] == ["--env-prefix", "e", "--conda-exe", "c"]
    assert released == [True]


def test_disabled_by_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CVWS_NO_UPDATE_CHECK", "1")
    assert updater.check_enabled(tmp_path) is False


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_version_file_not_pushed_yet_is_reported_clearly(tmp_path, config_dir):
    origin = tmp_path / "origin.git"
    _run("git", "init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    work = tmp_path / "work"
    _run("git", "clone", str(origin), str(work), cwd=tmp_path)
    app = work / "CV_Waste_Studio"
    app.mkdir()
    (app / "studio.py").write_text("x")
    _run("git", "add", ".", cwd=work)
    _run("git", "commit", "-m", "v1", cwd=work)
    _run("git", "push", "-u", "origin", "main", cwd=work)
    (app / "version.json").write_text('{"version": "19.6.3"}')  # only local
    with pytest.raises(updater.NotPublished, match="Push the CV_Waste_Studio folder"):
        updater.check_for_update(app)


def test_raw_404_is_not_published(tmp_path, config_dir):
    app = tmp_path / "app"
    app.mkdir()
    (app / "update_source.json").write_text('{"owner": "o", "repo": "r"}')
    with patch.object(updater, "git_checkout", return_value=None), \
         patch.object(updater, "_request", side_effect=updater.UpdateError("GitHub answered 404: x")), \
         pytest.raises(updater.NotPublished):
        updater.check_for_update(app)
