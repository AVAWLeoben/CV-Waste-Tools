"""Environment check: reuse the last env, never reinstall on a timeout, repair only what is missing."""
from pathlib import Path
from unittest.mock import patch

import pytest

import greenplast_environment as ge

PLAN = {'wheel': 'cu128', 'torch': None, 'torchvision': None, 'legacy': False}
PASCAL = {'wheel': 'cu121', 'torch': '2.5.1', 'torchvision': '0.20.1', 'legacy': True}


class Recorder(ge.EnvironmentManager):
    def __init__(self):
        super().__init__(lambda kind, value: self.lines.append((kind, str(value))))
        self.lines = []
        self.commands = []

    def run_checked(self, command, title, env=None):
        self.commands.append([str(c) for c in command])


def _setup(manager, envs, probes, last=None, plan=PLAN):
    calls = []

    def probe(conda, prefix, needs_cuda, timeout=360, report=None):
        calls.append((Path(prefix).name, timeout))
        result = probes[Path(prefix).name]
        return result.pop(0) if isinstance(result, list) else result

    with patch.object(ge, "cached_environment", return_value=None), \
         patch.object(ge, "find_conda", return_value="conda"), \
         patch.object(ge, "detect_nvidia", return_value=("RTX", (12, 8), (8, 6))), \
         patch.object(ge, "torch_install_plan", return_value=plan), \
         patch.object(ge, "list_envs", return_value=envs), \
         patch.object(ge, "last_used_prefix", return_value=last), \
         patch.object(ge, "probe_env", side_effect=probe), \
         patch.object(ge, "save_cached_environment"):
        return manager.setup(), calls


def test_last_used_environment_is_tried_first(tmp_path):
    envs = [tmp_path / "aaa", tmp_path / "cv-waste-tools", tmp_path / "yolo"]
    m = Recorder()
    (_, prefix, _), calls = _setup(m, envs, {"yolo": {"ok": True, "cuda": True}},
                                   last=tmp_path / "yolo")
    assert prefix.name == "yolo" and calls == [("yolo", 600)]
    assert m.commands == []


def test_timeout_never_installs(tmp_path):
    envs = [tmp_path / "cv-waste-tools", tmp_path / "yolo"]
    probes = {"cv-waste-tools": {"ok": False, "missing": ["torch"], "error": "Missing dependencies: torch"},
              "yolo": {"ok": False, "timeout": True, "error": "Environment check exceeded 300s"}}
    m = Recorder()
    with pytest.raises(RuntimeError, match="Nothing was installed"):
        _setup(m, envs, probes)
    assert m.commands == []


def test_new_environment_uses_conda_forge_only(tmp_path):
    m = Recorder()
    created = tmp_path / "cv-waste-tools"
    with patch.object(ge, "list_envs", side_effect=[[], [created]]):
        with patch.object(ge, "cached_environment", return_value=None), \
             patch.object(ge, "find_conda", return_value="conda"), \
             patch.object(ge, "detect_nvidia", return_value=None), \
             patch.object(ge, "last_used_prefix", return_value=None), \
             patch.object(ge, "probe_env", return_value={"ok": True, "torch": "2.9"}), \
             patch.object(ge, "save_cached_environment"):
            m.setup()
    create = m.commands[0]
    assert create[1:3] == ["create", "-y"]
    assert "--override-channels" in create and "conda-forge" in create
    assert any("torch" in c for c in m.commands[1])  # first install: PyTorch is needed


def test_repair_keeps_working_pytorch(tmp_path):
    managed = tmp_path / "cv-waste-tools"
    probes = {"cv-waste-tools": [
        {"ok": False, "missing": ["ultralytics"], "error": "Missing dependencies: ultralytics"},
        {"ok": True, "cuda": True, "torch": "2.9.0+cu128"},   # test after requirements
        {"ok": True, "cuda": True, "torch": "2.9.0+cu128"}]}  # final validation
    m = Recorder()
    _setup(m, [managed], probes)
    assert len(m.commands) == 1 and m.commands[0][-2:] == ["-r", str(ge.APP_DIR / "requirements.txt")]
    assert ("log", "PyTorch already works in this environment: not downloaded again.") in m.lines


def test_repair_replaces_only_cpu_pytorch(tmp_path):
    managed = tmp_path / "cv-waste-tools"
    probes = {"cv-waste-tools": [{"ok": False, "cuda": False, "torch": "2.9.0+cpu",
                                  "error": "PyTorch cannot access the NVIDIA GPU"},
                                 {"ok": True, "cuda": True, "torch": "2.9.0+cu128"}]}
    m = Recorder()
    _setup(m, [managed], probes)
    first = m.commands[0]
    assert "--force-reinstall" in first and "--no-deps" in first
    assert "--upgrade" not in " ".join(" ".join(c) for c in m.commands)


def test_pascal_repair_does_not_force_a_correct_build(tmp_path):
    managed = tmp_path / "cv-waste-tools"
    probes = {"cv-waste-tools": [{"ok": False, "missing": ["cv2"], "error": "Missing dependencies: cv2"},
                                 {"ok": True, "cuda": True, "torch": "2.5.1+cu121"},
                                 {"ok": True, "cuda": True, "torch": "2.5.1+cu121"}]}
    m = Recorder()
    _setup(m, [managed], probes, plan=PASCAL)
    assert not any("--force-reinstall" in c for c in m.commands)


def test_tos_prompt_gives_clear_message(tmp_path):
    m = ge.EnvironmentManager(lambda *a: None)
    script = tmp_path / "fake_conda.py"
    script.write_text("import sys\nprint('CondaToSNonInteractiveError: Terms of Service have not "
                      "been accepted')\nsys.exit(1)\n")
    import sys
    with pytest.raises(RuntimeError, match="conda tos accept"):
        m.run_checked([sys.executable, str(script)], "Creating")


def test_child_processes_never_wait_for_input():
    env = ge.noninteractive_environment({})
    assert env["CONDA_ALWAYS_YES"] == "true" and env["PIP_NO_INPUT"] == "1"


def test_older_ultralytics_and_python_314_are_accepted():
    assert "ultralytics.data.split" not in ge.PROBE
    assert ge.MIN_PYTHON <= (3, 14) < ge.MAX_PYTHON
