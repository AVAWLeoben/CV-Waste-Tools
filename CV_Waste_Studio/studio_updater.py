# -*- coding: utf-8 -*-
"""Startup update check for CV Waste Studio.

At startup Studio reads its local ``version.json`` and the ``version.json`` of
the same folder on GitHub. When the GitHub version is newer, Studio shows an
"Update CV-Waste-Studio" window. "Update and restart" replaces the local files
with the GitHub files and starts Studio again.

Two ways to get the GitHub files:

* Git checkout (for example a GitHub Desktop clone): ``git fetch`` for the
  check and ``git pull --ff-only`` for the update. This uses the git login
  that is already on the machine, so private repositories work.
* Plain folder (unzipped copy): the GitHub REST API for ``version.json`` and
  the branch zip. ``update_source.json`` names the repository. For a private
  repository, set the environment variable CVWS_GITHUB_TOKEN to a read-only
  token.

Local files that are not on GitHub (logs, results, your own files) are never
deleted. Files that the zip update replaces are first copied to a backup
folder in the user configuration folder.

Set CVWS_NO_UPDATE_CHECK=1, or "check_at_startup": false in
update_source.json, to switch the startup check off.
"""
from __future__ import annotations

from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile

APP_DIR = Path(__file__).resolve().parent
VERSION_FILE = APP_DIR / "version.json"
SOURCE_FILE = APP_DIR / "update_source.json"
NETWORK_TIMEOUT = 8
GIT_TIMEOUT = 25
# Never copied from GitHub over local files, and never part of a backup.
SKIP_PARTS = {".git", "logs", "__pycache__", ".pytest_cache"}

if os.name == "nt":
    CONFIG_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CVWasteTools"
else:
    CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "cv-waste-tools"
STATE_FILE = CONFIG_DIR / "update_state.json"
BACKUP_DIR = CONFIG_DIR / "update_backups"


class UpdateError(RuntimeError):
    pass


class NotPublished(UpdateError):
    """GitHub has no version.json yet: nothing to compare. Not an error."""


def _not_published(where: str) -> NotPublished:
    return NotPublished(
        f"There is no version.json on GitHub ({where}) yet, so Studio cannot compare "
        "versions. Push the CV_Waste_Studio folder with its version.json to GitHub once. "
        "After that, Studio finds new versions automatically.")


# ----------------------------------------------------------------- versions
def parse_version(text) -> tuple:
    """'19.6.0' -> (19, 6, 0). Text that is not a number is ignored."""
    return tuple(int(part) for part in re.findall(r"\d+", str(text or "")))


def is_newer(remote, local) -> bool:
    r, l = parse_version(remote), parse_version(local)
    width = max(len(r), len(l))
    return r + (0,) * (width - len(r)) > l + (0,) * (width - len(l))


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}


def local_version(app_dir: Path = APP_DIR) -> dict:
    return _read_json(app_dir / "version.json")


def load_source(app_dir: Path = APP_DIR) -> dict:
    source = {"owner": "", "repo": "", "branch": "main", "subdir": "CV_Waste_Studio",
              "check_at_startup": True}
    source.update(_read_json(app_dir / "update_source.json"))
    return source


def skipped_version() -> str:
    return str(_read_json(STATE_FILE).get("skipped_version", ""))


def skip_version(version: str) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        data = _read_json(STATE_FILE)
        data["skipped_version"] = str(version)
        STATE_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def check_enabled(app_dir: Path = APP_DIR) -> bool:
    if os.environ.get("CVWS_NO_UPDATE_CHECK") == "1":
        return False
    return bool(load_source(app_dir).get("check_at_startup", True))


# ---------------------------------------------------------------------- git
def _git(args, cwd, timeout=GIT_TIMEOUT):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        result = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True,
                                timeout=timeout, env=env, creationflags=flags, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise UpdateError(f"git {' '.join(args)}: {exc}") from exc
    if result.returncode != 0:
        raise UpdateError((result.stderr or result.stdout or "git failed").strip())
    return result.stdout.strip()


def git_checkout(app_dir: Path = APP_DIR):
    """Return (repo_root, upstream such as 'origin/main', subdir) or None."""
    if shutil.which("git") is None:
        return None
    try:
        root = Path(_git(["rev-parse", "--show-toplevel"], app_dir, timeout=10)).resolve()
        upstream = _git(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
                        app_dir, timeout=10)
    except UpdateError:
        return None
    if "/" not in upstream:
        return None
    subdir = app_dir.resolve().relative_to(root).as_posix()
    return root, upstream, "" if subdir == "." else subdir


# ------------------------------------------------------------------- GitHub
def _token():
    return os.environ.get("CVWS_GITHUB_TOKEN", "")


def _request(url, accept):
    headers = {"Accept": accept, "User-Agent": "cv-waste-studio-updater",
               "X-GitHub-Api-Version": "2022-11-28"}
    if _token():
        headers["Authorization"] = "Bearer " + _token()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                    timeout=NETWORK_TIMEOUT) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise UpdateError("GitHub answered 404: version.json is not on GitHub yet, or "
                              "update_source.json names the wrong repository. A private "
                              "repository also needs CVWS_GITHUB_TOKEN.") from exc
        raise UpdateError(f"GitHub answered {exc.code} for {url}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise UpdateError(f"No connection to GitHub: {exc}") from exc


def _api_base(source):
    if not source.get("owner") or not source.get("repo"):
        raise UpdateError("update_source.json has no GitHub owner/repo.")
    return f"https://api.github.com/repos/{source['owner']}/{source['repo']}"


def remote_version(app_dir: Path = APP_DIR) -> tuple[dict, str]:
    """Return (GitHub version.json, method), method being 'git' or 'zip'."""
    checkout = git_checkout(app_dir)
    if checkout:
        root, upstream, subdir = checkout
        remote = upstream.split("/", 1)[0]
        _git(["fetch", "--quiet", remote], root)
        path = f"{subdir}/version.json" if subdir else "version.json"
        try:
            text = _git(["show", f"{upstream}:{path}"], root, timeout=10)
        except UpdateError as exc:
            if "not in" in str(exc) or "does not exist" in str(exc):
                raise _not_published(upstream) from exc
            raise
        try:
            return json.loads(text), "git"
        except json.JSONDecodeError as exc:
            raise UpdateError(f"version.json on {upstream} is not valid JSON") from exc
    source = load_source(app_dir)
    path = "/".join(p for p in (source.get("subdir", "").strip("/"), "version.json") if p)
    _api_base(source)  # reports a missing owner/repo
    if _token():  # private repository: REST API with the token
        url = f"{_api_base(source)}/contents/{path}?ref={source.get('branch', 'main')}"
    else:  # public repository: no API rate limit
        url = (f"https://raw.githubusercontent.com/{source['owner']}/{source['repo']}/"
               f"{source.get('branch', 'main')}/{path}")
    try:
        data = _request(url, "application/vnd.github.raw")
    except UpdateError as exc:
        if "404" in str(exc):
            raise _not_published(f"{source['owner']}/{source['repo']}, "
                                 f"{source.get('branch', 'main')}") from exc
        raise
    try:
        return json.loads(data), "zip"
    except json.JSONDecodeError as exc:
        raise UpdateError("version.json on GitHub is not valid JSON") from exc


def check_for_update(app_dir: Path = APP_DIR, respect_skip=True):
    """Return an info dict when GitHub has a newer version, else None.

    Raises UpdateError when GitHub cannot be reached or read.
    """
    local = local_version(app_dir)
    remote, method = remote_version(app_dir)
    remote_v = str(remote.get("version", ""))
    if not is_newer(remote_v, local.get("version", "0")):
        return None
    if respect_skip and remote_v == skipped_version():
        return None
    return {"local": str(local.get("version", "unknown")), "remote": remote_v,
            "notes": str(remote.get("notes", "")), "date": str(remote.get("date", "")),
            "method": method}


# ------------------------------------------------------------------- update
def _fix_shell_script(path: Path):
    """Linux needs LF line endings and the execute bit on .sh files."""
    if os.name == "nt" or path.suffix != ".sh":
        return
    data = path.read_bytes()
    if b"\r\n" in data:
        path.write_bytes(data.replace(b"\r\n", b"\n"))
    path.chmod(path.stat().st_mode | 0o111)


def _skip(relative: Path) -> bool:
    return any(part in SKIP_PARTS for part in relative.parts)


def apply_zip(data: bytes, subdir: str, app_dir: Path = APP_DIR, log=print) -> int:
    """Copy the files of ``subdir`` in a GitHub branch zip over ``app_dir``."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIR / stamp
    count = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive, \
            tempfile.TemporaryDirectory(prefix="cvws_update_") as tmp:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        if not names:
            raise UpdateError("The GitHub zip is empty.")
        top = names[0].split("/", 1)[0]
        prefix = "/".join(p for p in (top, subdir.strip("/")) if p) + "/"
        wanted = [n for n in names if n.startswith(prefix)]
        if not any(n == prefix + "version.json" for n in wanted):
            raise UpdateError(f"The GitHub zip has no {subdir or '.'}/version.json.")
        staging = Path(tmp)
        for name in wanted:
            relative = Path(*name[len(prefix):].split("/"))
            if ".." in relative.parts or relative.is_absolute() or _skip(relative):
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
        # Every file is read before the first local file changes.
        for source in sorted(staging.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(staging)
            target = app_dir / relative
            new = source.read_bytes()
            if target.is_file():
                if target.read_bytes() == new:
                    continue
                (backup / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup / relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".update_tmp")
            partial.write_bytes(new)
            os.replace(partial, target)
            _fix_shell_script(target)
            count += 1
    if count and backup.exists():
        log(f"Replaced files were backed up to {backup}")
    return count


def apply_update(app_dir: Path = APP_DIR, log=print) -> str:
    """Download and install the GitHub version. Returns a short summary."""
    checkout = git_checkout(app_dir)
    if checkout:
        root, upstream, _subdir = checkout
        log(f"Updating the git checkout {root} from {upstream} ...")
        try:
            output = _git(["pull", "--ff-only"], root, timeout=180)
        except UpdateError as exc:
            raise UpdateError(
                "git pull did not complete. If you changed files in this folder, commit or "
                "discard the changes (for example in GitHub Desktop) and try again.\n\n"
                + str(exc)) from exc
        for script in app_dir.glob("*.sh"):
            try:
                _fix_shell_script(script)
            except OSError:
                pass
        return output.splitlines()[-1] if output else "Updated with git pull."
    source = load_source(app_dir)
    if _token():
        url = f"{_api_base(source)}/zipball/{source.get('branch', 'main')}"
    else:
        url = (f"https://codeload.github.com/{source['owner']}/{source['repo']}/zip/"
               f"refs/heads/{source.get('branch', 'main')}")
    log(f"Downloading {source['owner']}/{source['repo']} ({source.get('branch', 'main')}) ...")
    global NETWORK_TIMEOUT
    old_timeout, NETWORK_TIMEOUT = NETWORK_TIMEOUT, 180
    try:
        data = _request(url, "application/vnd.github+json")
    finally:
        NETWORK_TIMEOUT = old_timeout
    count = apply_zip(data, source.get("subdir", ""), app_dir, log)
    return f"{count} files updated."


def restart_studio(release=None):
    """Start a new Studio process with the same arguments. The caller then closes."""
    if release:
        release()  # free the single-instance lock before the new process checks it
    try:
        import studio_splash
        studio_splash.start()
        studio_splash.status("Restarting after the update")
    except Exception:
        pass  # the splash is optional
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    args = [sys.executable, "-u", str(APP_DIR / "greenplast_launcher.py"), *sys.argv[1:]]
    subprocess.Popen(args, cwd=str(APP_DIR), stdin=subprocess.DEVNULL, creationflags=flags)


# ----------------------------------------------------------------------- UI
def show_update_dialog(root, info, busy=lambda: False, release=None, log=print, post=None):
    """Show the "Update CV-Waste-Studio" window for ``info`` from check_for_update.

    ``post(fn, *args)`` must run ``fn`` on the Tk thread; worker threads use it.
    """
    post = post or (lambda fn, *args: root.after(0, fn, *args))
    import tkinter as tk
    from tkinter import messagebox, ttk

    win = tk.Toplevel(root)
    win.title("Update CV-Waste-Studio")
    win.transient(root)
    win.resizable(False, False)
    body = ttk.Frame(win, padding=20)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="A new version of CV Waste Studio is on GitHub.",
              font=("Segoe UI", 12, "bold")).pack(anchor="w")
    versions = ttk.Frame(body)
    versions.pack(anchor="w", pady=(10, 6))
    rows = (("Installed version:", info["local"]),
            ("GitHub version:", info["remote"] + (f"  ({info['date']})" if info.get("date") else "")))
    for row, (label, value) in enumerate(rows):
        ttk.Label(versions, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
        ttk.Label(versions, text=value).grid(row=row, column=1, sticky="w")
    if info.get("notes"):
        notes = tk.Text(body, height=7, width=64, wrap="word", relief="flat",
                        background="#F3F6FB", font=("Segoe UI", 9))
        notes.insert("1.0", info["notes"])
        notes.configure(state="disabled")
        notes.pack(fill="x", pady=(0, 8))
    how = ("git pull in this folder" if info.get("method") == "git" else
           "download from GitHub. Replaced files are backed up first")
    ttk.Label(body, text=f"Update method: {how}.\nStudio restarts when the update is complete.",
              style="Muted.TLabel", wraplength=470).pack(anchor="w")
    status = tk.StringVar(value="")
    ttk.Label(body, textvariable=status, wraplength=470).pack(anchor="w", pady=(8, 0))
    progress = ttk.Progressbar(body, mode="indeterminate", length=470)
    buttons = ttk.Frame(body)
    buttons.pack(fill="x", pady=(14, 0))

    def later():
        win.destroy()

    def skip():
        skip_version(info["remote"])
        log(f"Update {info['remote']} skipped. Studio asks again at the next newer version.")
        win.destroy()

    def done(result, error):
        progress.stop()
        if error:
            status.set("")
            progress.pack_forget()
            for child in buttons.winfo_children():
                child.configure(state="normal")
            log("Update failed: " + error)
            messagebox.showerror("Update CV-Waste-Studio", "The update failed.\n\n" + error,
                                 parent=win)
            return
        log("Update complete: " + result)
        status.set("Update complete. Studio restarts now ...")
        try:
            restart_studio(release)
        except OSError as exc:
            messagebox.showinfo("Update CV-Waste-Studio",
                                f"The update is installed, but Studio could not restart ({exc}).\n"
                                "Close Studio and start it again.", parent=win)
            return
        root.after(600, root.destroy)

    def update():
        if busy():
            messagebox.showwarning("Update CV-Waste-Studio",
                                   "A job is running. Let it finish, then update.", parent=win)
            return
        for child in buttons.winfo_children():
            child.configure(state="disabled")
        status.set("Updating ...")
        progress.pack(anchor="w", pady=(6, 0), before=buttons)
        progress.start(15)

        def worker():
            try:
                result, error = apply_update(log=lambda m: post(log, m)), None
            except Exception as exc:  # report every failure in the window
                result, error = None, str(exc)
            post(done, result, error)

        threading.Thread(target=worker, daemon=True, name="StudioUpdate").start()

    ttk.Button(buttons, text="Update and restart", style="Accent.TButton",
               command=update).pack(side="left")
    ttk.Button(buttons, text="Later", command=later).pack(side="left", padx=8)
    ttk.Button(buttons, text="Skip this version", command=skip).pack(side="right")
    win.protocol("WM_DELETE_WINDOW", later)
    win.update_idletasks()
    x = root.winfo_rootx() + max(0, (root.winfo_width() - win.winfo_width()) // 2)
    y = root.winfo_rooty() + max(0, (root.winfo_height() - win.winfo_height()) // 3)
    win.geometry(f"+{x}+{y}")
    win.lift()
    win.focus_set()
    return win


def start_background_check(root, busy=lambda: False, release=None, log=print,
                           respect_skip=True, report_current=False, post=None):
    """Check GitHub in a thread; show the update window on the Tk thread if needed."""
    post = post or (lambda fn, *args: root.after(0, fn, *args))
    if respect_skip and not check_enabled():
        return

    def finish(info, error):
        if isinstance(error, NotPublished):
            log("Update check: no version.json on GitHub yet. Nothing to compare.")
            if report_current:
                from tkinter import messagebox
                messagebox.showinfo("Update CV-Waste-Studio",
                                    f"Installed version: {local_version().get('version', 'unknown')}"
                                    "\n\n" + str(error), parent=root)
        elif error:
            log("Update check: " + str(error))
            if report_current:
                from tkinter import messagebox
                messagebox.showwarning("Update CV-Waste-Studio",
                                       "Studio could not check GitHub for updates.\n\n"
                                       + str(error), parent=root)
        elif info:
            log(f"Update check: GitHub has version {info['remote']} "
                f"(installed: {info['local']}).")
            show_update_dialog(root, info, busy=busy, release=release, log=log, post=post)
        else:
            current = local_version().get("version", "unknown")
            log(f"Update check: version {current} is up to date.")
            if report_current:
                from tkinter import messagebox
                messagebox.showinfo("Update CV-Waste-Studio",
                                    f"CV Waste Studio {current} is up to date.", parent=root)

    def worker():
        try:
            info, error = check_for_update(respect_skip=respect_skip), None
        except Exception as exc:  # no network etc.: Studio must still start
            info, error = None, exc
        try:
            post(finish, info, error)
        except RuntimeError:
            pass  # window already closed

    threading.Thread(target=worker, daemon=True, name="StudioUpdateCheck").start()
