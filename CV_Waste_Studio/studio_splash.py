# -*- coding: utf-8 -*-
"""Small "Starting CV Waste Studio ..." window for the time before Studio opens.

The first launcher stage calls ``start()``. That starts this file as its own
process, so the window shows at once, also while the launcher checks the
Conda environment or hands off to the managed Python. The launcher stages
write their current step with ``status()``. Studio calls ``ready()`` when its
window is visible, and the splash closes.

Everything here is best effort: if tkinter is missing or anything fails,
Studio starts as before, only without the splash.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

APP_DIR = Path(__file__).resolve().parent
ENV_DIR = "CVWS_SPLASH_DIR"      # folder with the 'status' and 'ready' files
ENV_T0 = "CVWS_LAUNCH_T0"        # launch time, for the startup duration log line
MAX_SECONDS = 600                # the splash never stays longer than this


def start() -> None:
    """Show the splash in its own process (first launcher stage only)."""
    if (os.environ.get(ENV_DIR) or os.environ.get("CVWS_NO_SPLASH") == "1"
            or "PYTEST_CURRENT_TEST" in os.environ):
        return
    os.environ.setdefault(ENV_T0, repr(time.time()))
    try:
        folder = tempfile.mkdtemp(prefix="cvws_splash_")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        python = _python_with_tkinter()
        if not python:
            return
        if os.name == "nt":  # pythonw has no console window
            candidate = Path(python).with_name("pythonw.exe")
            python = str(candidate) if candidate.is_file() else python
        subprocess.Popen([python, str(Path(__file__).resolve()), folder],
                         cwd=str(APP_DIR), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags)
    except Exception:
        return
    os.environ[ENV_DIR] = folder  # inherited by the next launcher stages


def _python_with_tkinter() -> str | None:
    """This Python if it has tkinter, else the saved Studio environment's Python."""
    import importlib.util
    if importlib.util.find_spec("tkinter") is not None:
        return sys.executable
    try:  # Linux Conda base often has no tkinter; the managed environment has it
        import json
        from greenplast_environment import CONFIG_FILE, env_python
        saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("environment", {})
        python = env_python(Path(saved["prefix"]))
        return str(python) if python.is_file() else None
    except Exception:
        return None


def elapsed() -> float | None:
    try:
        return time.time() - float(os.environ[ENV_T0])
    except (KeyError, ValueError):
        return None


def log(text: str) -> None:
    """Add a timed line to logs/startup_timing.log, to find slow start steps."""
    seconds = elapsed()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp}  +{seconds:6.2f} s  {text}" if seconds is not None else f"{stamp}  {text}"
    try:
        path = APP_DIR / "logs" / "startup_timing.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > 200_000:
            path.write_text("", encoding="utf-8")
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError:
        pass


def status(text: str) -> None:
    log(text)
    folder = os.environ.get(ENV_DIR)
    if not folder:
        return
    try:
        Path(folder, "status").write_text(str(text)[:200], encoding="utf-8")
    except OSError:
        pass


def ready() -> float | None:
    """Close the splash. Returns seconds since launch, if known."""
    seconds = elapsed()
    log("Studio window is open")
    folder = os.environ.pop(ENV_DIR, None)
    os.environ.pop(ENV_T0, None)
    if folder:
        try:
            Path(folder, "ready").write_text("1", encoding="utf-8")
        except OSError:
            pass
    return seconds


def failed(text: str) -> None:
    """Show the error on the splash for a few seconds, then close it."""
    log("Start failed: " + str(text))
    folder = os.environ.get(ENV_DIR)
    if folder:
        try:
            Path(folder, "failed").write_text(str(text)[:300], encoding="utf-8")
        except OSError:
            pass


def _run(folder: Path) -> None:
    import tkinter as tk
    from tkinter import ttk

    started = time.monotonic()
    root = tk.Tk()
    root.overrideredirect(True)
    root.configure(bg="#15243A")
    root.attributes("-topmost", True)
    frame = tk.Frame(root, bg="#15243A", padx=28, pady=22)
    frame.pack()
    try:
        logo = tk.PhotoImage(master=root, file=str(APP_DIR / "assets" / "cv_waste_studio_64.png"))
        tk.Label(frame, image=logo, bg="#15243A").grid(row=0, column=0, rowspan=3, padx=(0, 18))
    except (tk.TclError, OSError):
        logo = None
    tk.Label(frame, text="Starting CV Waste Studio ...", fg="white", bg="#15243A",
             font=("Segoe UI", 13, "bold")).grid(row=0, column=1, sticky="w")
    step = tk.StringVar(value="Opening the launcher")
    tk.Label(frame, textvariable=step, fg="#9DACBD", bg="#15243A", font=("Segoe UI", 9),
             width=48, anchor="w").grid(row=1, column=1, sticky="w", pady=(4, 8))
    bar = ttk.Progressbar(frame, mode="indeterminate", length=340)
    bar.grid(row=2, column=1, sticky="w")
    bar.start(12)
    root.update_idletasks()
    x = (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2
    y = (root.winfo_screenheight() - root.winfo_reqheight()) // 3
    root.geometry(f"+{x}+{y}")

    def close():
        try:
            for name in ("status", "ready", "failed"):
                (folder / name).unlink(missing_ok=True)
            folder.rmdir()
        except OSError:
            pass
        root.destroy()

    def poll():
        elapsed = int(time.monotonic() - started)
        if (folder / "ready").exists() or elapsed > MAX_SECONDS:
            return close()
        if (folder / "failed").exists():
            bar.stop()
            try:
                step.set("Start failed: " + (folder / "failed").read_text(encoding="utf-8"))
            except OSError:
                step.set("Start failed. See the logs folder.")
            return root.after(8000, close)
        try:
            text = (folder / "status").read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        step.set(f"{text or 'Opening the launcher'}  ({elapsed} s)")
        root.after(250, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    try:
        _run(Path(sys.argv[1]))
    except Exception:
        pass
