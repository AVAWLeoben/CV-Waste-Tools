# CV Waste Studio v19.6: update check at startup

## What it does
About 2 seconds after Studio opens, it compares its local `version.json`
with the `version.json` of the same folder on GitHub. The check runs in the
background, so the window does not wait for it.

When the GitHub version is newer, the window "Update CV-Waste-Studio" opens:

* **Update and restart**: gets the new files from GitHub, then closes Studio
  and starts it again with the same settings.
* **Later**: asks again at the next start.
* **Skip this version**: does not ask again until a still newer version is on
  GitHub.

Environment & setup also has a **Check for updates** button. It ignores
"Skip this version" and also tells you when you are up to date.

If there is no network, or GitHub cannot be read, Studio starts as usual and
writes one line in the Environment & setup log.

## How the files are updated
* **Folder is a git clone** (for example GitHub Desktop, as in
  `Documents/GitHub/CV-Waste-Tools`): Studio uses `git fetch` and
  `git pull --ff-only`. It uses the git login that is already on the machine,
  so a private repository works. If you changed tracked files in the folder,
  the pull stops and tells you. Commit or discard the changes, then update.
* **Folder is an unzipped copy**: Studio downloads the branch zip from GitHub
  and copies the files of the `CV_Waste_Studio` folder over the local files.
  Before a file is replaced, Studio copies the old file to
  `~/.config/cv-waste-tools/update_backups/<time>/` (Windows:
  `%LOCALAPPDATA%\CVWasteTools\update_backups\<time>\`).
  Local files that are not on GitHub, and the `logs` folder, are never
  changed or deleted. On Linux, `.sh` files get LF line endings and the
  execute permission.

## Settings: `update_source.json`
Used only for unzipped copies. Git clones read the repository from git.

```json
{
  "owner": "AVAWLeoben",
  "repo": "CV-Waste-Tools",
  "branch": "main",
  "subdir": "CV_Waste_Studio",
  "check_at_startup": true
}
```

For a private repository, set the environment variable `CVWS_GITHUB_TOKEN`
to a fine-grained token with read access to "Contents" of that repository.
The repository is public now, so no token is necessary.
Set `CVWS_NO_UPDATE_CHECK=1` or `"check_at_startup": false` to switch the
startup check off.

## How to release a new version
1. Make the code changes.
2. Increase `"version"` in `CV_Waste_Studio/version.json` (for example
   19.6.0 to 19.6.1), and set `"date"` and `"notes"`. The notes show in the
   update window.
3. Commit and push to the branch in `update_source.json` (default `main`).

Studio offers an update only when the version number goes up. A push without
a new version number does not show the window.

If `requirements.txt` changes, use "Recheck / repair environment" once after
the update.
