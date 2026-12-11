"""Default start folder for every Studio file and folder picker: the Desktop.

Windows: the real Desktop known folder (follows OneDrive redirection and
localised names). Linux: XDG_DESKTOP_DIR via xdg-user-dir, then ~/Desktop.
macOS and others: ~/Desktop. Falls back to the home folder if none exists.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
import subprocess
import sys

_DIALOGS = ("askopenfilename", "askopenfilenames", "asksaveasfilename",
            "askdirectory", "askopenfile", "askopenfiles", "asksaveasfile")


def _windows_desktop():
    try:
        import ctypes
        from ctypes import wintypes
        import uuid
        guid = uuid.UUID("{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}")  # FOLDERID_Desktop

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                        ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

        raw = guid.bytes_le
        folder_id = GUID.from_buffer_copy(raw)
        path_ptr = ctypes.c_wchar_p()
        shell32 = ctypes.windll.shell32
        if shell32.SHGetKnownFolderPath(ctypes.byref(folder_id), 0, None,
                                        ctypes.byref(path_ptr)) != 0:
            return None
        try:
            return Path(path_ptr.value)
        finally:
            ctypes.windll.ole32.CoTaskMemFree(path_ptr)
    except (OSError, AttributeError, ValueError):
        return None


def _linux_desktop():
    try:
        result = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True,
                                text=True, timeout=2, check=False)
        value = result.stdout.strip()
        # xdg-user-dir prints $HOME when no Desktop is configured.
        if result.returncode == 0 and value and Path(value) != Path.home():
            return Path(value)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


@functools.lru_cache(maxsize=1)
def desktop_dir() -> str:
    """Return the user's Desktop folder, or the home folder if it is missing."""
    candidates = []
    if sys.platform == "win32":
        candidates.append(_windows_desktop())
        profile = os.environ.get("USERPROFILE")
        if profile:
            candidates += [Path(profile) / "OneDrive" / "Desktop", Path(profile) / "Desktop"]
    elif sys.platform.startswith("linux"):
        candidates.append(_linux_desktop())
    candidates.append(Path.home() / "Desktop")
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            return str(candidate)
    return str(Path.home())


def start_dir(preferred=None) -> str:
    """Use preferred (or its parent) when it is an existing folder, else the Desktop."""
    if preferred:
        path = Path(str(preferred).strip().strip('"')).expanduser()
        for option in (path, path.parent):
            if str(option) not in ("", ".") and option.is_dir():
                return str(option)
    return desktop_dir()


def _with_desktop_default(function):
    if getattr(function, "_studio_desktop_default", False):
        return function

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        initial = kwargs.get("initialdir")
        if not initial or not Path(str(initial)).expanduser().is_dir():
            kwargs["initialdir"] = desktop_dir()
        return function(*args, **kwargs)

    wrapper._studio_desktop_default = True
    return wrapper


def install_dialog_defaults():
    """Make every tkinter file/folder dialog open at the Desktop by default.

    A picker that is given an existing folder (usually the folder of the
    path already in its field) still opens there. Safe to call repeatedly.
    """
    from tkinter import filedialog
    for name in _DIALOGS:
        function = getattr(filedialog, name, None)
        if function is not None:
            setattr(filedialog, name, _with_desktop_default(function))
