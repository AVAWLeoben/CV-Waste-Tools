# CV Waste Studio v19.6.3: reuse and repair the Conda environment

## Why Studio installed a new environment
* A PyTorch import that took longer than 150 s (common on Windows after a
  reboot, a driver update or with antivirus) counted as "not usable".
  When no environment passed, Studio built a new one.
* The check required `ultralytics.data.split`, which older Ultralytics
  versions do not have, and it rejected Python 3.14.
* A repair always downloaded PyTorch again (`--upgrade`, or
  `--force-reinstall` for Pascal GPUs such as the GTX 1060).

## What changed
* The environment Studio used last is checked first, with up to 10 minutes.
  Other environments get 5 minutes. To pin an environment, set
  `CVWS_CONDA_ENV` to its name or full path.
* If a check is only slow (timeout), Studio installs nothing. It tells you to
  start again, which is normally much faster.
* The log lists why each environment was not usable.
* Repair of the cv-waste-tools environment installs only what is missing:
  * PyTorch is kept when it works with the GPU. It is replaced only when it
    is missing, is a CPU-only build, or is the wrong build for a Pascal GPU.
    Then only torch and torchvision are replaced; the CUDA libraries that are
    already there are kept.
  * `pip install -r requirements.txt` skips every package that is already
    installed.
  * Tk is installed alone when only Tk is missing.
* Studio never installs into your other environments.

## No more "y" prompts
* New environments use only the conda-forge channel
  (`--override-channels -c conda-forge`). conda-forge has no Terms of Service
  prompt. Anaconda's "defaults" channels have one.
* conda and pip run with `-y`, `CONDA_ALWAYS_YES=true`, `PIP_NO_INPUT=1` and
  no keyboard input, so they can never wait for an answer.
* If a .condarc or Conda version still asks for the Terms of Service, Studio
  stops with a clear message. Run `conda tos accept` once in a terminal after
  you read the terms, or remove "defaults" from .condarc.

## PyTorch mirror (v19.6.5)
Set `CVWS_TORCH_INDEX_URL` to use a company mirror or proxy for the PyTorch
wheels instead of download.pytorch.org.
