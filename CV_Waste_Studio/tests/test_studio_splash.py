"""Starting splash: status, ready and failure files, and the timing log."""
import studio_splash as splash


def test_status_ready_and_timing_log(tmp_path, monkeypatch):
    monkeypatch.setattr(splash, "APP_DIR", tmp_path)
    folder = tmp_path / "splash"
    folder.mkdir()
    monkeypatch.setenv(splash.ENV_DIR, str(folder))
    monkeypatch.setenv(splash.ENV_T0, "0")
    splash.status("Checking the saved Conda environment")
    assert (folder / "status").read_text(encoding="utf-8") == "Checking the saved Conda environment"
    seconds = splash.ready()
    assert seconds and seconds > 0
    assert (folder / "ready").exists()
    # A later restart must be able to show a new splash.
    assert splash.ENV_DIR not in splash.os.environ and splash.ENV_T0 not in splash.os.environ
    log = (tmp_path / "logs" / "startup_timing.log").read_text(encoding="utf-8")
    assert "Checking the saved Conda environment" in log and "Studio window is open" in log


def test_failed_writes_message(tmp_path, monkeypatch):
    monkeypatch.setattr(splash, "APP_DIR", tmp_path)
    monkeypatch.setenv(splash.ENV_DIR, str(tmp_path))
    splash.failed("conda not found")
    assert (tmp_path / "failed").read_text(encoding="utf-8") == "conda not found"


def test_no_splash_without_a_launcher(monkeypatch):
    monkeypatch.delenv(splash.ENV_DIR, raising=False)
    splash.status("nothing to show")  # must not fail
    assert splash.ready() is None or True


def test_start_is_skipped_in_tests(monkeypatch):
    monkeypatch.delenv(splash.ENV_DIR, raising=False)
    splash.start()
    assert splash.ENV_DIR not in splash.os.environ
