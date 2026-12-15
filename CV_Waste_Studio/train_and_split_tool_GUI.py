# -*- coding: utf-8 -*-
"""Create no-copy Ultralytics dataset splits and optionally train YOLO.

Default: integrated dataset/training GUI. Run with --autosplit for split-only GUI.
"""

import os
import re
import subprocess
import sys

# Workaround for possible OpenMP library conflicts (Spyder / Windows).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# --- OPTIONAL DEPENDENCIES ---
def _load_dependency(import_name, pip_name):
    """Import a dependency; install it into the running Python environment if needed."""
    try:
        return __import__(import_name)
    except ImportError:
        print(f"Installing missing dependency: {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        return __import__(import_name)


def _build_model_filename(version, size):
    """Return a model name such as yolov8n.pt, yolo11s.pt, or yolo26m.pt."""
    version_key = str(version).lower().strip()
    size_key = str(size).lower().strip()

    if version_key in ("rt-detr", "rtdetr"):
        if size_key not in ("l", "x"):
            raise ValueError("RT-DETR model size must be l or x.")
        return f"rtdetr-{size_key}.pt"

    if size_key not in ("n", "s", "m", "l", "x"):
        raise ValueError(f"Invalid YOLO model size: {size!r}")

    versions = {
        "8": "yolov8", "v8": "yolov8", "yolov8": "yolov8",
        "10": "yolov10", "v10": "yolov10", "yolov10": "yolov10",
        "11": "yolo11", "v11": "yolo11", "yolo11": "yolo11",
        "12": "yolo12", "v12": "yolo12", "yolo12": "yolo12",
        "26": "yolo26", "v26": "yolo26", "yolo26": "yolo26",
    }
    if version_key not in versions:
        raise ValueError(f"Unsupported YOLO version: {version!r}")
    return f"{versions[version_key]}{size_key}.pt"


def _normalize_device_choice(device):
    """Normalize supported device settings without probing hardware."""
    if device is None:
        return "auto"
    value = str(device).strip().lower()
    if value in ("auto", "automatic", "auto (cpu default)", "auto (prefer gpu)"):
        return "auto"
    if value in ("0", "gpu", "gpu 0", "cuda:0", "gpu 0 (cuda/rocm)"):
        return "gpu"
    if value == "cpu":
        return "cpu"
    raise ValueError(f"Invalid training device: {device!r}. Choose 'auto', 0, or 'cpu'.")


from augmentation_options import (validate_augmentation, edit_augmentation, only_changed as augmentation_changes,
                                  summary as augmentation_summary_text)
from training_hyperparameters import (edit_hyperparameters, validate_hyperparameters,
                                      summary as hyperparameter_summary, KEYS as HYPERPARAMETER_KEYS)
from training_yaml_import import parse_training_yaml, validate_training_overrides, validate_patience
import best_model_metric
import run_naming
import time_group_split


def _validate_cls_weight(value):
    """Parse a non-negative, finite YOLO classification-loss weight."""
    import math

    try:
        weight = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError) as exc:
        raise ValueError("CLS loss weight must be a number (e.g. 0.5).") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("CLS loss weight must be finite and at least 0.")
    return weight


# Verified wheel families: CUDA 12.6, 13.0, and 13.2.
# Pair torch 2.14.1 with its matching torchvision 0.29.1 release.
_TORCH_VERSION = "2.14.1"
_TORCHVISION_VERSION = "0.29.1"


def _nvidia_gpu_info():
    """Return (GPU model, maximum supported CUDA version) reported by nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True,
            timeout=15, check=False, errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    output = result.stdout
    version_match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
    # Use a second, machine-readable query for the GPU name.
    try:
        name_result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
            check=False, errors="replace",
        )
        name = name_result.stdout.strip().splitlines()[0] if name_result.returncode == 0 else "NVIDIA GPU"
    except (OSError, subprocess.TimeoutExpired, IndexError):
        name = "NVIDIA GPU"
    version = (int(version_match[1]), int(version_match[2])) if version_match else None
    return name, version


def _cuda_index_for_driver(max_cuda):
    """Choose a documented CUDA wheel that the installed driver can support."""
    if max_cuda is None:
        raise RuntimeError(
            "nvidia-smi did not report the driver's CUDA version. "
            "Check the NVIDIA driver and install PyTorch manually from "
            "https://pytorch.org/get-started/locally/."
        )
    if max_cuda >= (13, 2):
        return "cu132"
    if max_cuda >= (13, 0):
        return "cu130"
    if max_cuda >= (12, 6):
        return "cu126"
    raise RuntimeError(
        f"NVIDIA driver reports CUDA {max_cuda[0]}.{max_cuda[1]}, "
        "but this script's supported PyTorch wheels require CUDA 12.6 or later. "
        "Update the NVIDIA driver, then try again."
    )


def _probe_pytorch():
    """Inspect PyTorch in a fresh process (important when replacing installed wheels)."""
    probe_code = (
        "import torch; "
        "print('TORCH_VERSION=' + str(torch.__version__)); "
        "print('CUDA_BUILD=' + str(torch.version.cuda)); "
        "print('HIP_BUILD=' + str(getattr(torch.version, 'hip', None))); "
        "print('GPU_AVAILABLE=' + str(torch.cuda.is_available())); "
        "print('GPU_NAME=' + (torch.cuda.get_device_name(0) "
        "if torch.cuda.is_available() else 'none'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True, text=True, check=False, timeout=90,
        errors="replace",
    )
    if result.returncode != 0:
        return {"ok": False, "error": (result.stderr or result.stdout).strip()}
    details = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            details[key] = value.strip()
    return {"ok": "GPU_AVAILABLE" in details, **details}


def _ensure_gpu_pytorch(device, auto_install_cuda):
    """Optionally repair a CPU-only PyTorch install, before importing Ultralytics."""
    preference = _normalize_device_choice(device)
    print(f"Python executable: {sys.executable}")
    existing = _probe_pytorch()
    if existing["ok"]:
        print(f"PyTorch version: {existing.get('TORCH_VERSION', 'unknown')}")
        print(f"PyTorch CUDA build: {existing.get('CUDA_BUILD', 'unknown')}")
        print(f"GPU visible to PyTorch: {existing.get('GPU_AVAILABLE', 'False')}")
    else:
        print("PyTorch is missing or could not be loaded: " + existing.get("error", "unknown"))

    # Auto now prefers GPU when available, but does not reinstall PyTorch
    # inside a tool process. Environment setup belongs to the launcher.
    if preference in ("auto", "cpu") or existing.get("GPU_AVAILABLE") == "True":
        return

    # A CUDA build is already installed. Reinstalling cannot fix a missing
    # driver or an unsupported GPU, so do not repeat the download every run.
    if existing["ok"] and existing.get("CUDA_BUILD") not in (None, "None", ""):
        message = (
            "CUDA-enabled PyTorch is installed, but it cannot access a GPU. "
            "Check nvidia-smi, NVIDIA driver compatibility, and GPU support."
        )
        if preference == "gpu":
            raise RuntimeError(message)
        print("WARNING: " + message + " Using CPU.")
        return

    gpu = _nvidia_gpu_info()
    if gpu is None:
        if preference == "gpu":
            raise RuntimeError(
                "GPU 0 was requested, but PyTorch cannot access it and nvidia-smi "
                "cannot detect an NVIDIA GPU. Install/check your NVIDIA driver "
                "and run nvidia-smi from this terminal."
            )
        print("WARNING: NVIDIA GPU/driver not detected; using CPU. "
              "No CUDA packages were installed.")
        return

    name, maximum_cuda = gpu
    print(f"NVIDIA GPU detected: {name}")
    print("Driver maximum CUDA version: " + (
        f"{maximum_cuda[0]}.{maximum_cuda[1]}" if maximum_cuda else "unknown"
    ))
    if not auto_install_cuda:
        if preference == "gpu":
            raise RuntimeError(
                "GPU requested but PyTorch cannot access it. Enable 'Install "
                "CUDA-enabled PyTorch' in the setup window, or install a CUDA "
                "build manually using https://pytorch.org/get-started/locally/."
            )
        print("WARNING: GPU is detected but CUDA PyTorch installation was disabled; "
              "using CPU.")
        return

    cuda_variant = _cuda_index_for_driver(maximum_cuda)
    index_url = f"https://download.pytorch.org/whl/{cuda_variant}"
    # Explicit opt-in from the setup form; force replacement of +cpu wheels.
    command = [
        sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall",
        f"torch=={_TORCH_VERSION}", f"torchvision=={_TORCHVISION_VERSION}",
        "--index-url", index_url,
    ]
    print(f"Installing CUDA-enabled PyTorch ({cuda_variant}) in this Python environment...")
    print("This may download several GB and change packages in the active environment.")
    print("Command: " + subprocess.list2cmdline(command))
    try:
        subprocess.check_call(command)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"CUDA PyTorch installation failed (exit code {exc.returncode}). "
            f"Check the pip messages above and use {index_url} for troubleshooting."
        ) from exc

    updated = _probe_pytorch()
    if not updated["ok"] or updated.get("GPU_AVAILABLE") != "True":
        raise RuntimeError(
            "CUDA PyTorch was installed, but a fresh Python process still cannot "
            "access the GPU. Verify your driver/GPU compatibility and check "
            f"the installation output. Probe: {updated}"
        )
    print(f"CUDA PyTorch ready: {updated.get('TORCH_VERSION')} | "
          f"GPU: {updated.get('GPU_NAME')}")
    if "torch" in sys.modules:
        raise RuntimeError(
            "PyTorch was already imported in this process before the CUDA "
            "installation. Restart the Python process or Spyder kernel, then "
            "run DSL_train.py again."
        )


def _select_training_device(device, torch):
    """Prefer GPU 0 for Auto, allow CPU only when requested/no NVIDIA is detected."""
    preference = _normalize_device_choice(device)
    available = bool(torch.cuda.is_available())
    print(f"Active PyTorch version: {torch.__version__}")
    print(f"Active CUDA build: {torch.version.cuda or 'not installed'}")
    print(f"GPU visible to PyTorch: {'Yes' if available else 'No'}")
    if preference == "auto":
        if available:
            gpu = torch.cuda.get_device_name(0)
            try:
                assert torch.ones(2, device="cuda:0").sum().item() == 2
            except Exception as exc:
                raise RuntimeError(f"CUDA was detected, but cannot execute on {gpu}: {exc}") from exc
            print(f"Selected training device: GPU 0 ({gpu}) [automatic].")
            return 0
        # Do not hide an accidentally selected CPU-only Conda environment.
        if _nvidia_gpu_info() is not None:
            raise RuntimeError(
                "NVIDIA GPU is present but PyTorch cannot access CUDA. "
                "Recheck/repair the CV Waste Tools environment, or choose CPU explicitly."
            )
        print("Selected training device: CPU (no NVIDIA GPU available).")
        return "cpu"
    if preference == "cpu":
        print("Selected training device: CPU (requested explicitly).")
        return "cpu"
    if not available:
        raise RuntimeError(
            "GPU 0 was selected but CUDA-enabled PyTorch is not available in this "
            "Python process. Check the NVIDIA driver and the PyTorch installation."
        )
    print(f"Selected training device: GPU 0 ({torch.cuda.get_device_name(0)}).")
    return 0


# --- SHARED GUI CONTROLS ---
def _select_multiple_directories(parent, initial_dir=None, title="Select dataset folders"):
    """Choose several folders in one dialog, with Ctrl/Shift multi-selection.

    Tkinter's native askdirectory only returns one path. This custom dialog
    lets users add many sibling folders at once, and accumulate folders from
    different locations before clicking Done. No extra package is required.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import studio_paths
    studio_paths.install_dialog_defaults()
    from pathlib import Path

    current = Path(studio_paths.start_dir(initial_dir)).resolve()
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.geometry("820x650")
    dialog.minsize(660, 500)
    dialog.transient(parent)
    dialog.columnconfigure(0, weight=1)
    dialog.rowconfigure(2, weight=1)
    dialog.rowconfigure(5, weight=1)

    ttk.Label(dialog, text="Select multiple folders with Ctrl-click or Shift-click; then Add selected.",
              padding=(14, 12, 14, 4)).grid(row=0, column=0, sticky="w")
    navigation = ttk.Frame(dialog, padding=(14, 3, 14, 6))
    navigation.grid(row=1, column=0, sticky="ew")
    navigation.columnconfigure(0, weight=1)
    location_var = tk.StringVar(value=str(current))
    location_entry = ttk.Entry(navigation, textvariable=location_var)
    location_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))

    folder_frame = ttk.Frame(dialog, padding=(14, 0, 14, 0))
    folder_frame.grid(row=2, column=0, sticky="nsew")
    folder_frame.rowconfigure(0, weight=1)
    folder_frame.columnconfigure(0, weight=1)
    folder_list = tk.Listbox(folder_frame, selectmode="extended", exportselection=False,
                             activestyle="dotbox", height=10)
    folder_list.grid(row=0, column=0, sticky="nsew")
    folder_scroll = ttk.Scrollbar(folder_frame, orient="vertical", command=folder_list.yview)
    folder_scroll.grid(row=0, column=1, sticky="ns")
    folder_list.configure(yscrollcommand=folder_scroll.set)
    displayed = []
    basket = []

    selected_title = tk.StringVar(value="Selected folders (0)")
    ttk.Label(dialog, textvariable=selected_title, padding=(14, 10, 14, 3)).grid(
        row=4, column=0, sticky="w")
    basket_frame = ttk.Frame(dialog, padding=(14, 0, 14, 0))
    basket_frame.grid(row=5, column=0, sticky="nsew")
    basket_frame.columnconfigure(0, weight=1)
    basket_frame.rowconfigure(0, weight=1)
    basket_list = tk.Listbox(basket_frame, height=5, selectmode="extended", exportselection=False)
    basket_list.grid(row=0, column=0, sticky="nsew")
    basket_scroll = ttk.Scrollbar(basket_frame, command=basket_list.yview)
    basket_scroll.grid(row=0, column=1, sticky="ns")
    basket_list.configure(yscrollcommand=basket_scroll.set)

    def navigate(path):
        nonlocal current, displayed
        candidate = Path(str(path).strip().strip('"')).expanduser()
        try:
            candidate = candidate.resolve()
            if not candidate.is_dir():
                raise NotADirectoryError(candidate)
            children = sorted((p for p in candidate.iterdir() if p.is_dir()),
                              key=lambda p: p.name.casefold())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot open folder", str(exc), parent=dialog)
            return
        current = candidate
        location_var.set(str(current))
        displayed = children
        folder_list.delete(0, tk.END)
        for folder in displayed:
            folder_list.insert(tk.END, folder.name)

    def go_up():
        navigate(current.parent)

    def browse_location():
        path = filedialog.askdirectory(parent=dialog, initialdir=str(current),
                                       title="Navigate to a folder", mustexist=True)
        if path:
            navigate(path)

    ttk.Button(navigation, text="Go", command=lambda: navigate(location_var.get())).grid(
        row=0, column=1, padx=(0, 5))
    ttk.Button(navigation, text="Up", command=go_up).grid(row=0, column=2, padx=(0, 5))
    ttk.Button(navigation, text="Browse location...", command=browse_location).grid(row=0, column=3)
    location_entry.bind("<Return>", lambda _event: navigate(location_var.get()))

    def enter_folder(_event=None):
        indices = folder_list.curselection()
        if indices:
            navigate(displayed[indices[0]])

    folder_list.bind("<Double-Button-1>", enter_folder)

    def add_folders(paths):
        for folder in paths:
            folder = Path(folder).resolve()
            if folder not in basket:
                basket.append(folder)
                basket_list.insert(tk.END, str(folder))
        selected_title.set(f"Selected folders ({len(basket)})")

    def add_selected():
        indices = folder_list.curselection()
        if not indices:
            messagebox.showinfo("Select folders", "Select one or more folders from the list. "
                                "Use Ctrl-click or Shift-click to select multiple.", parent=dialog)
            return
        add_folders([displayed[i] for i in indices])

    def remove_selected():
        for i in reversed(basket_list.curselection()):
            del basket[i]
            basket_list.delete(i)
        selected_title.set(f"Selected folders ({len(basket)})")

    actions = ttk.Frame(dialog, padding=(14, 8, 14, 0))
    actions.grid(row=3, column=0, sticky="ew")
    ttk.Button(actions, text="Add selected folders", command=add_selected).pack(side="left", padx=(0, 8))
    ttk.Button(actions, text="Add current folder", command=lambda: add_folders([current])).pack(side="left")
    ttk.Button(actions, text="Remove from selection", command=remove_selected).pack(side="right")
    chosen = []

    def confirm():
        chosen.extend(str(folder) for folder in basket)
        dialog.destroy()

    footer = ttk.Frame(dialog, padding=14)
    footer.grid(row=6, column=0, sticky="e")
    ttk.Button(footer, text="Cancel", command=dialog.destroy).pack(side="right", padx=(8, 0))
    ttk.Button(footer, text="Add folders to dataset", command=confirm).pack(side="right")
    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    navigate(current)
    dialog.grab_set()
    folder_list.focus_set()
    parent.wait_window(dialog)
    return chosen


def _make_split_sliders(parent, initial_weights, tk, ttk):
    """Return text variables for three linked sliders that always total 100%."""
    initial = [float(x) for x in initial_weights]
    total = sum(initial)
    if total <= 0:
        initial = [80.0, 10.0, 10.0]
        total = 100.0
    values = [round(100.0 * x / total, 1) for x in initial[:2]]
    values.append(round(100.0 - sum(values), 1))
    texts = [tk.StringVar(value=f"{v:g}") for v in values]
    sliders = []
    syncing = False

    parent.columnconfigure(1, weight=1)
    for i, name in enumerate(("Train", "Validation", "Test")):
        ttk.Label(parent, text=name).grid(row=i, column=0, sticky="w", padx=(0, 12), pady=7)
        scale = ttk.Scale(parent, from_=0, to=100, orient="horizontal")
        scale.grid(row=i, column=1, sticky="ew", padx=(0, 12), pady=7)
        sliders.append(scale)
        entry = ttk.Entry(parent, textvariable=texts[i], width=7, justify="right")
        entry.grid(row=i, column=2, sticky="e", pady=7)
        ttk.Label(parent, text="%").grid(row=i, column=3, sticky="w", padx=(4, 0))

        def submit_entry(_event=None, index=i):
            try:
                number = float(texts[index].get().replace(",", "."))
                if not 0 <= number <= 100 or not __import__("math").isfinite(number):
                    raise ValueError("out of range")
            except ValueError:
                texts[index].set(f"{values[index]:g}")
                return
            adjust(index, number)

        entry.bind("<Return>", submit_entry)
        entry.bind("<FocusOut>", submit_entry)

    def adjust(index, requested):
        nonlocal syncing
        if syncing:
            return
        number = round(max(0, min(100, float(requested))), 1)
        remaining = round(100 - number, 1)
        a, b = [i for i in range(3) if i != index]
        other_sum = values[a] + values[b]
        portion = values[a] / other_sum if other_sum > 0 else 0.5
        a_new = round(remaining * portion, 1)
        b_new = round(remaining - a_new, 1)
        values[index], values[a], values[b] = number, a_new, b_new
        syncing = True
        try:
            for i in range(3):
                texts[i].set(f"{values[i]:g}")
                sliders[i].set(values[i])
        finally:
            syncing = False

    for i, scale in enumerate(sliders):
        scale.configure(command=lambda val, index=i: adjust(index, round(float(val))))
    syncing = True
    for i, scale in enumerate(sliders):
        scale.set(values[i])
    syncing = False
    return texts


# --- NO-COPY ULTRALYTICS AUTOSPLIT TOOL ---
def _autosplit_source_paths(dataset_paths):
    """Normalize one directory or a sequence, retaining selection order."""
    from pathlib import Path

    if dataset_paths is None:
        return []
    if isinstance(dataset_paths, (str, os.PathLike)):
        dataset_paths = [dataset_paths]
    seen = set()
    result = []
    for item in dataset_paths:
        text = os.fspath(item).strip().strip('"')
        if not text:
            continue
        path = Path(os.path.expanduser(text)).resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"Dataset folder not found: {path}")
        # images/ and labels/ are two halves of one YOLO source, not two
        # independent datasets. Normalize either selection to their parent.
        if (path.name.lower() in ("images", "labels")
                and (path.parent / "images").is_dir()
                and (path.parent / "labels").is_dir()):
            path = path.parent
        if path not in seen:
            result.append(path)
            seen.add(path)
    return result


def _autosplit_layout(selected):
    """Return (images directory, dataset root) for a source selection."""
    if selected.name.lower() == "images":
        return selected, selected.parent
    if (selected / "images").is_dir():
        return selected / "images", selected
    return selected, selected


def _show_autosplit_configuration(dataset_paths, weights, ignore_empty_images,
                                  output_dir):
    """GUI: add/remove source folders, choose output folder and split settings."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import studio_paths
    studio_paths.install_dialog_defaults()
    from pathlib import Path

    root = tk.Tk()
    root.title("Ultralytics AutoSplit - Multiple Datasets, No Copies")
    root.geometry("840x680")
    root.minsize(720, 570)
    try:
        ttk.Style(root).theme_use("clam")
    except tk.TclError:
        pass

    content = ttk.Frame(root, padding=18)
    content.pack(fill="both", expand=True)
    content.columnconfigure(1, weight=1)
    content.rowconfigure(1, weight=1)

    ttk.Label(content, text="Combine Dataset Folders into Split Lists",
              font=("Segoe UI", 15, "bold")).grid(
        row=0, column=0, columnspan=4, sticky="w", pady=(0, 12)
    )
    ttk.Label(content, text="Source folders").grid(
        row=1, column=0, sticky="nw", padx=(0, 12), pady=6
    )
    source_frame = ttk.Frame(content)
    source_frame.grid(row=1, column=1, columnspan=2, sticky="nsew", pady=6)
    source_frame.columnconfigure(0, weight=1)
    source_frame.rowconfigure(0, weight=1)
    source_list = tk.Listbox(source_frame, height=7, selectmode="extended",
                             exportselection=False)
    source_list.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(source_frame, command=source_list.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    source_list.configure(yscrollcommand=scrollbar.set)

    sources = [str(p) for p in dataset_paths]
    for path in sources:
        source_list.insert(tk.END, path)

    output_var = tk.StringVar(value=str(output_dir) if output_dir else "")
    output_auto = not bool(output_dir)

    def update_default_output():
        if not output_auto or not sources:
            return
        first = Path(sources[0])
        images_dir, root_dir = _autosplit_layout(first)
        if len(sources) > 1:
            output_var.set(str(root_dir / "combined_split_lists"))
        elif images_dir == root_dir:
            output_var.set(str(root_dir / "split_lists"))
        else:
            output_var.set(str(root_dir))

    update_default_output()

    actions = ttk.Frame(content)
    actions.grid(row=1, column=3, sticky="n", padx=(12, 0), pady=6)

    def add_folder():
        initial = studio_paths.start_dir(Path(sources[-1]).parent if sources else None)
        chosen = _select_multiple_directories(root, initial, "Add dataset folders")
        for selected in chosen:
            path = str(Path(selected).resolve())
            if path not in sources:
                sources.append(path)
                source_list.insert(tk.END, path)
        if chosen:
            update_default_output()

    def remove_selected():
        for idx in reversed(source_list.curselection()):
            del sources[idx]
            source_list.delete(idx)
        update_default_output()

    ttk.Button(actions, text="Add Folder(s)...", command=add_folder).pack(
        fill="x", pady=(0, 8))
    ttk.Button(actions, text="Remove Selected", command=remove_selected).pack(fill="x")

    ttk.Label(
        content,
        text="Each folder can contain images/ + labels/ or image files beside their .txt labels.",
        foreground="#555555",
    ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(2, 12))

    ttk.Label(content, text="Output folder").grid(
        row=3, column=0, sticky="w", padx=(0, 12), pady=6)
    ttk.Entry(content, textvariable=output_var).grid(
        row=3, column=1, columnspan=2, sticky="ew", pady=6)

    def browse_output():
        nonlocal output_auto
        initial = studio_paths.start_dir(output_var.get().strip())
        chosen = filedialog.askdirectory(parent=root, title="Choose Output Folder",
                                         initialdir=initial, mustexist=True)
        if chosen:
            output_auto = False
            output_var.set(chosen)

    ttk.Button(content, text="Browse...", command=browse_output).grid(
        row=3, column=3, padx=(12, 0), pady=6)

    ttk.Label(content, text="Split percentages").grid(
        row=4, column=0, sticky="nw", padx=(0, 12), pady=8)
    ratios = ttk.Frame(content)
    ratios.grid(row=4, column=1, columnspan=3, sticky="ew", pady=8)
    split_vars = _make_split_sliders(ratios, weights, tk, ttk)

    ignore_var = tk.BooleanVar(value=bool(ignore_empty_images))
    ttk.Checkbutton(
        content,
        text="IGNORE EMPTY IMAGES (missing, empty or whitespace-only .txt labels)",
        variable=ignore_var,
    ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(12, 4))
    ttk.Label(
        content,
        text="Combines all selected folders into train.txt / val.txt / test.txt + autosplit_data.yaml.",
        foreground="#555555",
    ).grid(row=6, column=0, columnspan=4, sticky="w", pady=(4, 3))
    ttk.Label(
        content, text="Only file paths are written. Source images and annotations stay in place.",
        foreground="#555555",
    ).grid(row=7, column=0, columnspan=4, sticky="w", pady=(0, 8))

    result = {}

    def confirm():
        if not sources:
            messagebox.showerror("Missing Dataset", "Add at least one source folder.",
                                 parent=root)
            return
        try:
            paths = _autosplit_source_paths(sources)
            values = tuple(float(v.get().strip().replace(",", ".")) for v in split_vars)
            if (not all(0 <= v <= 100 for v in values)
                    or abs(sum(values) - 100) > 0.01):
                raise ValueError("Train, validation and test percentages must add up to 100.")
            if values[0] == 0:
                raise ValueError("Training percentage must be above zero.")
            dest = output_var.get().strip().strip('"')
            if not dest:
                raise ValueError("Select an output folder.")
            dest = Path(os.path.expanduser(dest)).resolve()
            if dest.exists() and not dest.is_dir():
                raise ValueError("Output path exists but is not a folder.")
        except (ValueError, NotADirectoryError) as exc:
            messagebox.showerror("Invalid Settings", str(exc), parent=root)
            return
        existing = [str(dest / filename) for filename in
                    ("train.txt", "val.txt", "test.txt", "autosplit_data.yaml")
                    if (dest / filename).exists()]
        if existing and not messagebox.askyesno(
            "Replace Existing Split Lists",
            "These output files already exist and will be replaced:\n\n"
            + "\n".join(existing) + "\n\nContinue?", parent=root,
        ):
            return
        result.update({
            "dataset_paths": paths,
            "output_dir": dest,
            "weights": tuple(v / 100 for v in values),
            "ignore_empty_images": ignore_var.get(),
        })
        root.destroy()

    controls = ttk.Frame(content)
    controls.grid(row=8, column=0, columnspan=4, sticky="e", pady=(6, 0))
    ttk.Button(controls, text="Cancel", command=root.destroy).pack(
        side="left", padx=(0, 10))
    ttk.Button(controls, text="Create Combined Split Lists", command=confirm).pack(side="left")
    def close_standalone():
        if replace_panel.busy:
            messagebox.showwarning("Label operation running", "Wait for class replacement to finish.", parent=root)
        else:
            root.destroy()
    root.protocol("WM_DELETE_WINDOW", close_standalone)
    root.mainloop()
    return result or None


def _autosplit_read_names(dataset_root):
    """Get explicit class names from an original dataset YAML, if supplied."""
    import yaml

    for filename in ("data.yaml", "dataset.yaml"):
        source = dataset_root / filename
        if source.is_file():
            data = yaml.safe_load(source.read_text(encoding="utf-8-sig")) or {}
            if not isinstance(data, dict):
                raise ValueError(f"Invalid class YAML: {source}")
            names = data.get("names")
            if isinstance(names, list):
                return {i: str(name) for i, name in enumerate(names)}
            if isinstance(names, dict) and names:
                try:
                    return {int(key): str(value) for key, value in names.items()}
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid class ID in {source}") from exc
    return None


def _autosplit_combined_names(sources, eligible_images, label_for):
    """Validate that source datasets use compatible class IDs and names."""
    names = None
    names_origin = None
    for _, root_dir in sources:
        source_names = _autosplit_read_names(root_dir)
        if source_names is None:
            continue
        if names is None:
            names, names_origin = source_names, root_dir
        elif source_names != names:
            raise ValueError(
                f"Class names do not match across dataset folders:\n"
                f"  {names_origin}: {names}\n  {root_dir}: {source_names}\n"
                "Class ID mappings must be identical before combining datasets."
            )

    max_class_id = -1
    for image in eligible_images:
        label = label_for(image)
        if not label.is_file():
            continue
        with label.open("r", encoding="utf-8-sig", errors="replace") as stream:
            for line in stream:
                columns = line.split()
                if not columns:
                    continue
                try:
                    class_id = int(columns[0])
                except ValueError:
                    continue
                if class_id >= 0:
                    max_class_id = max(max_class_id, class_id)

    if names is None:
        if max_class_id > 1000:
            raise ValueError("Unexpected class ID > 1000; check annotation files.")
        return {i: f"class_{i}" for i in range(max(1, max_class_id + 1))}, True

    if max_class_id >= 0 and max_class_id not in names:
        raise ValueError(
            f"Annotation uses class ID {max_class_id}, but the supplied data.yaml "
            "does not define that ID. Check class mappings before training."
        )
    return names, False


def autosplit_dataset(dataset_path=None, weights=(0.8, 0.2, 0.0),
                      ignore_empty_images=False, dataset_paths=None, output_dir=None,
                      oversample=None, group_by_recording=None):
    """Combine one or more datasets into YOLO split lists, without copying images.

    ``dataset_path`` accepts one folder or a list of folders for compatibility.
    ``dataset_paths`` is the clearer multi-source keyword argument.
    With no paths provided, opens a Tkinter window allowing the user to add
    multiple source folders, remove selections, choose an output directory,
    set split ratios and toggle IGNORE EMPTY IMAGES (off by default, so
    background images without labels stay in the split, as in Ultralytics).

    Each source may contain ``images/`` and ``labels/`` subfolders, or mixed
    images and labels together. The function invokes Ultralytics autosplit
    individually on each images folder, then combines the split assignments
    into three absolute-path manifests with duplicate paths removed. Existing
    autosplit_*.txt files in source folders are restored, not overwritten.

    IMPORTANT: Class IDs must have the same meaning in every source dataset.
    When data.yaml class names exist, mismatches raise an error. If no class
    YAML exists, placeholder names are generated and need user verification.
    """
    import math
    from pathlib import Path

    oversample = validate_oversample(oversample)
    group_by_recording = time_group_split.validate_settings(group_by_recording)
    weights = tuple(float(w) for w in weights)
    if (len(weights) != 3 or not all(math.isfinite(w) and w >= 0 for w in weights)
            or sum(weights) <= 0 or weights[0] <= 0):
        raise ValueError("weights must be (train, val, test), nonnegative, with train > 0.")
    weights = tuple(w / sum(weights) for w in weights)

    if dataset_path is not None and dataset_paths is not None:
        raise ValueError("Use dataset_path or dataset_paths, not both.")
    supplied = dataset_paths if dataset_paths is not None else dataset_path
    selected_paths = _autosplit_source_paths(supplied)

    if not selected_paths:
        options = _show_autosplit_configuration([], weights, ignore_empty_images, output_dir)
        if options is None:
            print("AutoSplit cancelled by the user.")
            return None
        selected_paths = options["dataset_paths"]
        weights = options["weights"]
        ignore_empty_images = options["ignore_empty_images"]
        output_dir = options["output_dir"]

    sources = [_autosplit_layout(p) for p in selected_paths]
    if output_dir is None:
        first_images, first_root = sources[0]
        if len(selected_paths) > 1:
            output_dir = first_root / "combined_split_lists"
        else:
            output_dir = first_root / "split_lists" if first_images == first_root else first_root
    output_dir = Path(os.path.expanduser(os.fspath(output_dir).strip().strip('"'))).resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output folder is not a directory: {output_dir}")

    _load_dependency("ultralytics", "ultralytics")
    from ultralytics.data.split import autosplit
    from ultralytics.data.utils import IMG_FORMATS, img2label_paths
    import yaml

    def label_for(image):
        return Path(img2label_paths([str(image)])[0])

    def nonempty_label(label):
        if not label.is_file():
            return False
        with label.open("r", encoding="utf-8-sig", errors="replace") as stream:
            return any(line.strip() for line in stream)

    raw_names = ("train", "val", "test")
    combined = {split: [] for split in raw_names}
    seen_images = set()
    stats = {
        "excluded_empty_images": 0,
        "excluded_duplicates": 0,
        "excluded_old_split_images": 0,
    }
    total_seen = 0
    print(f"Combining {len(sources)} source dataset(s), no image/label copies.")
    print(f"Ignore empty images: {'YES' if ignore_empty_images else 'NO'}")
    print(f"Output folder: {output_dir}")
    for idx, (images_dir, root_dir) in enumerate(sources, start=1):
        print(f"[{idx}/{len(sources)}] Ultralytics autosplit: {images_dir}")
        if not any(p.is_file() and p.suffix[1:].lower() in IMG_FORMATS
                   for p in images_dir.rglob("*")):
            raise ValueError(f"No supported images found in {images_dir}")

        intermediates = {
            kind: images_dir.parent / f"autosplit_{kind}.txt"
            for kind in raw_names
        }
        # Ultralytics deletes/recreates intermediates in images_dir.parent.
        # Preserve any user files already present there, even after a failure.
        original = {path: path.read_bytes() if path.exists() else None
                    for path in intermediates.values()}
        try:
            autosplit(path=images_dir, weights=weights, annotated_only=False)
            for kind, raw in intermediates.items():
                if not raw.is_file():
                    continue
                for entry in raw.read_text(encoding="utf-8-sig").splitlines():
                    if not entry.strip():
                        continue
                    image = (raw.parent / entry.strip()).resolve()
                    if not image.is_file():
                        raise FileNotFoundError(f"Ultralytics AutoSplit returned missing image: {image}")
                    total_seen += 1
                    if image in seen_images:
                        stats["excluded_duplicates"] += 1
                        continue
                    seen_images.add(image)
                    # Exclude previously generated split directories from source scans.
                    if images_dir == root_dir:
                        parts = image.relative_to(images_dir).parts
                        if parts and (parts[0].lower() in (
                                "split_lists", "combined_split_lists", "splitted_dataset")
                                or parts[0].lower().startswith("splitted_dataset_")):
                            stats["excluded_old_split_images"] += 1
                            continue
                    if ignore_empty_images and not nonempty_label(label_for(image)):
                        stats["excluded_empty_images"] += 1
                        continue
                    combined[kind].append(image)
        finally:
            for path, previous_bytes in original.items():
                if previous_bytes is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(previous_bytes)

    recording_report = None
    if group_by_recording is not None:
        # Replace the random assignment: whole recordings (by file-name timestamp) per split.
        pool = sorted((image for kind in raw_names for image in combined[kind]), key=str)
        combined, recording_report = time_group_split.split_by_recording(
            pool, weights, lambda image: _label_class_counts(label_for(image)), group_by_recording)
        stats["recording_groups"] = recording_report["groups"]
        stats["guard_dropped"] = recording_report["guard_dropped"]
        stats["untimed_images"] = recording_report["untimed_images"]
    total = sum(len(group) for group in combined.values())
    if not total:
        raise ValueError("No eligible images found. Check your labels and the ignore-empty setting.")
    if not combined["train"]:
        raise ValueError("Train split is empty. Increase train percentage or add more images.")

    images = [image for group in combined.values() for image in group]
    names, placeholders = _autosplit_combined_names(sources, images, label_for)
    if recording_report is not None:
        for line in time_group_split.report_lines(
                recording_report, combined, names if isinstance(names, dict) else dict(enumerate(names))):
            print(line, flush=True)
    if oversample:
        # Repeat train images that contain the chosen class; val/test stay untouched.
        target_class = resolve_class_choice(oversample["class"], names)
        with_class = [image for image in combined["train"]
                      if target_class in _label_classes(label_for(image))]
        extra = [image for image in with_class for _ in range(oversample["factor"] - 1)]
        combined["train"] = combined["train"] + extra
        stats["oversampled_images"] = len(with_class)
        stats["oversample_extra_entries"] = len(extra)
        class_name = names.get(target_class, target_class) if isinstance(names, dict) else target_class
        print(f"Oversampling: {len(with_class)} train images contain class {target_class} ({class_name}); "
              f"each listed {oversample['factor']}x in train.txt (+{len(extra)} entries). "
              "Validation and test lists are unchanged.", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for kind, group in combined.items():
        target = output_dir / f"{kind}.txt"
        target.write_text("".join(f"{p.as_posix()}\n" for p in group), encoding="utf-8")
        results[kind] = str(target)
        print(f"{kind}: {len(group)} images -> {target}")
        if weights[raw_names.index(kind)] > 0 and not group:
            print(f"WARNING: {kind} received no images. "
                  + ("Too few time groups for this split; use shorter blocks or add recordings."
                     if group_by_recording is not None else "This is a random split; try more images."))

    yaml_data = {
        "path": str(output_dir),
        "train": "train.txt",
        "val": "val.txt",
        "names": names,
    }
    if weights[2] > 0:
        yaml_data["test"] = "test.txt"
    yaml_path = output_dir / "autosplit_data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8")

    if placeholders:
        print("NOTE: No shared class names found in source data.yaml files. "
              "Verify/edit the class names in autosplit_data.yaml before training.")
    print(f"Total eligible image paths: {total}")
    print(f"Excluded missing/empty/whitespace labels: {stats['excluded_empty_images']}")
    print(f"Deduplicated overlapping source paths: {stats['excluded_duplicates']}")
    print(f"YOLO dataset configuration: {yaml_path}")
    print("Source images, labels and pre-existing AutoSplit files were left unchanged.")
    return {
        **results,
        "yaml": str(yaml_path),
        "counts": {kind: len(group) for kind, group in combined.items()},
        "source_folders": [str(p) for p in selected_paths],
        "output_dir": str(output_dir),
        **stats,
    }


def validate_oversample(oversample):
    """None, or {"class": id or name, "factor": int 2..20}."""
    if not oversample:
        return None
    if not isinstance(oversample, dict):
        raise ValueError("Oversampling must be a settings object.")
    try:
        factor = int(str(oversample.get("factor", 1)).strip())
    except (TypeError, ValueError):
        raise ValueError("Oversampling: repeat count must be a whole number.") from None
    if factor == 1:
        return None
    if not 2 <= factor <= 20:
        raise ValueError("Oversampling: repeat count must be from 1 to 20.")
    if oversample.get("class") is None or not str(oversample.get("class")).strip():
        raise ValueError("Oversampling: choose the class whose images are repeated.")
    return {"class": oversample["class"], "factor": factor}


def resolve_class_choice(value, names):
    """Class id from an id, "id: name" or a name, checked against the dataset names."""
    return best_model_metric._resolve_class(value, names)


def _label_class_counts(label):
    """Counter of boxes per class id in a YOLO label file (empty when missing)."""
    from collections import Counter
    counts = Counter()
    if not label.is_file():
        return counts
    with label.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            parts = line.split()
            if parts and not parts[0].startswith("#"):
                try:
                    counts[int(float(parts[0]))] += 1
                except ValueError:
                    continue
    return counts


def _label_classes(label):
    """Set of class ids in a YOLO label file (empty when missing)."""
    classes = set()
    if not label.is_file():
        return classes
    with label.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            parts = line.split()
            if parts and not parts[0].startswith("#"):
                try:
                    classes.add(int(float(parts[0])))
                except ValueError:
                    continue
    return classes


def resolve_existing_dataset_yaml(selection):
    """Validate a pre-split YOLO dataset configuration without modifying it.

    Accepts an explicit YAML filename or a directory with data.yaml,
    dataset.yaml or autosplit_data.yaml. Ultralytics remains responsible
    for checking whether all referenced image data can be loaded.
    """
    from pathlib import Path
    import yaml

    raw = str(selection or "").strip().strip('"')
    if not raw:
        raise ValueError("Select an existing dataset YAML or its containing folder.")
    path = Path(raw).expanduser().resolve()
    if path.is_dir():
        candidates = [path / name for name in (
            "data.yaml", "dataset.yaml", "autosplit_data.yaml", "data.yml",
        )]
        found = [candidate for candidate in candidates if candidate.is_file()]
        if len(found) == 0:
            raise FileNotFoundError(
                f"No data.yaml, dataset.yaml or autosplit_data.yaml found in {path}. "
                "Select a YOLO dataset YAML with train, val and names entries."
            )
        path = found[0]
    if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml"):
        raise FileNotFoundError(f"Existing dataset YAML not found: {path}")
    try:
        contents = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid dataset YAML ({path.name}): {exc}") from exc
    if not isinstance(contents, dict):
        raise ValueError("Dataset YAML must contain a mapping of YOLO configuration fields.")
    for part in ("train", "val"):
        selected = contents.get(part)
        if not selected or not isinstance(selected, (str, list)) or (isinstance(selected, list) and (
                not selected or not all(isinstance(value, str) and value.strip() for value in selected))):
            raise ValueError(f"Existing dataset YAML needs a non-empty '{part}' entry.")
    names = contents.get("names")
    nc = contents.get("nc")
    if isinstance(names, list):
        if not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError("Dataset 'names' must contain non-empty class names.")
        class_count = len(names)
    elif isinstance(names, dict):
        if not names or not all(str(n).strip() for n in names.values()):
            raise ValueError("Dataset 'names' must contain non-empty class names.")
        try:
            ids = sorted(int(k) for k in names)
        except (ValueError, TypeError) as exc:
            raise ValueError("Dataset class-name IDs must be integers.") from exc
        if ids != list(range(len(ids))):
            raise ValueError("Dataset class-name IDs must begin at 0 and be consecutive.")
        class_count = len(names)
    elif isinstance(nc, int) and nc > 0:
        # YOLO supports nc-only configurations in certain versions, but
        # names are preferable for readable evaluation results.
        class_count = nc
    else:
        raise ValueError("Dataset YAML needs 'names' (list or ID mapping) or a valid 'nc'.")
    return {"yaml": str(path), "classes": class_count,
            "train": contents["train"], "val": contents["val"],
            "test": contents.get("test")}


# Cache cleanup is opt-in to the disk-cache training path.  Only image-specific
# .npy files missing before THIS run may be removed; never glob/delete all .npy.
_CACHE_IMAGE_EXTENSIONS = frozenset((
    ".bmp", ".dng", ".heic", ".heif", ".jpeg", ".jpg", ".jpe",
    ".jp2", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm",
))


def _disk_cache_candidates(dataset_yaml, config):
    """Locate Ultralytics image cache paths in train and val (dir, TXT or image)."""
    from pathlib import Path

    yaml_dir = Path(dataset_yaml).resolve().parent
    root = Path(str(config.get("path") or yaml_dir)).expanduser()
    if not root.is_absolute():
        root = (yaml_dir / root).resolve()
    result = set()

    def images_for(entry, base, manifest=False):
        raw = str(entry).strip()
        if not raw or raw.startswith(("http://", "https://")):
            return
        path = Path(raw).expanduser()
        if not path.is_absolute():
            # In Ultralytics TXT lists, ./image.jpg is relative to the list.
            if manifest and raw.startswith(("./", ".\\")):
                path = base / raw[2:]
            else:
                path = base / path
        path = path.resolve()
        if path.is_dir():
            for image in path.rglob("*"):
                if image.suffix.lower() in _CACHE_IMAGE_EXTENSIONS and image.is_file():
                    result.add(image.with_suffix(".npy"))
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    images_for(line, path.parent, manifest=True)
        elif path.is_file() and path.suffix.lower() in _CACHE_IMAGE_EXTENSIONS:
            result.add(path.with_suffix(".npy"))

    for split in ("train", "val"):
        entries = config.get(split, [])
        for entry in entries if isinstance(entries, list) else [entries]:
            if entry is None:
                continue
            # Some YOLO YAMLs omit path and use paths relative to the YAML.
            # Prefer the declared dataset root; fall back to the YAML folder.
            target = Path(str(entry)).expanduser()
            if target.is_absolute() or (root / target).exists():
                images_for(entry, root)
            else:
                images_for(entry, yaml_dir)
    return result


def _remove_new_disk_cache(paths, manifest=None):
    """Delete only cache candidates recorded absent before the run."""
    from pathlib import Path

    count, released, errors = 0, 0, []
    for value in paths:
        path = Path(value)
        if path.suffix.lower() != ".npy":
            errors.append(f"Refusing non-cache path: {path}")
            continue
        try:
            if path.is_file():
                released += path.stat().st_size
                path.unlink()
                count += 1
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    print(f"Disk image cache cleanup: deleted {count} new .npy file(s) "
          f"({released / (1024 ** 3):.2f} GiB).", flush=True)
    for message in errors[:12]:
        print(f"WARNING: Disk cache cleanup: {message}", flush=True)
    if errors and len(errors) > 12:
        print(f"WARNING: ... and {len(errors) - 12} more cleanup errors.", flush=True)
    if manifest is not None and not errors:
        Path(manifest).unlink(missing_ok=True)
    return count, errors


def cleanup_disk_cache_manifest(manifest):
    """Finish cleanup after a forcibly stopped Windows job (whose finally cannot run)."""
    import json
    from pathlib import Path

    target = Path(manifest)
    if not target.is_file():
        return 0, []
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != "cv-waste-disk-cache-v1":
        raise ValueError(f"Unrecognised cache manifest: {target}")
    return _remove_new_disk_cache(payload["created_candidates"], target)


def _save_disk_cache_manifest(manifest, candidates):
    """Write the absent-before-training list atomically for forced-stop recovery."""
    import json
    from pathlib import Path

    target = Path(manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps({"format": "cv-waste-disk-cache-v1",
                               "created_candidates": sorted(map(str, candidates))}),
                   encoding="utf-8")
    tmp.replace(target)


# --- ALL-IN-ONE MULTI-DATASET SPLIT + TRAIN (NO IMAGE/LABEL COPYING) ---
def _all_in_one_gui(parent=None, on_submit=None, on_preannotate=None, sanitise_options=None, replace_classes_options=None):
    """Build the original split/train form in a standalone window or embedded page.

    An embedded form calls on_submit(validated_settings), without destroying
    its parent; standalone mode keeps its original return-value behaviour.
    """
    import math
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import studio_paths
    studio_paths.install_dialog_defaults()
    from pathlib import Path

    embedded = parent is not None
    root = parent.winfo_toplevel() if embedded else tk.Tk()
    if not embedded:
        root.title("YOLO Dataset Builder")
        root.geometry("880x735")
        root.minsize(760, 660)
        try:
            ttk.Style(root).theme_use("clam")
        except tk.TclError:
            pass
    main = ttk.Frame(parent if embedded else root, padding=16)
    main.pack(fill="both", expand=True)
    if not embedded:
        ttk.Label(main, text="YOLO Dataset Builder",
                  font=("Segoe UI", 17, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Label(main, text="Combine datasets using path lists. No images or labels are copied.",
                  foreground="#555555").pack(anchor="w", pady=(0, 14))

    # These are independent operations. Existing-split training does not call
    # autosplit or write to the selected dataset directory.
    operation = tk.StringVar(value="split_train")
    mode_bar = ttk.Frame(main)
    mode_bar.pack(fill="x", pady=(0, 10))
    ttk.Label(mode_bar, text="Workflow:", font=("Segoe UI", 10, "bold")).pack(
        side="left", padx=(0, 14))
    for label, value in (("Split + train", "split_train"),
                         ("Split only", "split_only"),
                         ("Train existing split", "train_existing")):
        ttk.Radiobutton(mode_bar, text=label, variable=operation,
                        value=value).pack(side="left", padx=(0, 15))

    existing_frame = ttk.Frame(main, padding=(12, 12))
    existing_frame.columnconfigure(1, weight=1)
    ttk.Label(existing_frame, text="Existing YOLO dataset").grid(
        row=0, column=0, sticky="w", padx=(0, 12), pady=3)
    existing_yaml = tk.StringVar()
    existing_entry = ttk.Entry(existing_frame, textvariable=existing_yaml)
    existing_entry.grid(row=0, column=1, sticky="ew", pady=3)
    existing_preview = tk.StringVar(value="Select data.yaml, autosplit_data.yaml, or a folder containing one.")
    ttk.Label(existing_frame, textvariable=existing_preview, foreground="#60718A",
              wraplength=730).grid(row=1, column=0, columnspan=3, sticky="w", pady=(5, 0))

    def check_existing_yaml(show_error=True):
        try:
            info = resolve_existing_dataset_yaml(existing_yaml.get())
            existing_yaml.set(info["yaml"])
            existing_preview.set(f"YAML metadata valid · {info['classes']} classes · "
                                 "train and val defined · file paths checked at training start")
            if not results_custom:
                results_folder.set(str(Path(info["yaml"]).parent / "training_runs"))
            return info
        except (OSError, ValueError) as exc:
            existing_preview.set(str(exc))
            if show_error:
                messagebox.showerror("Existing dataset", str(exc), parent=root)
            return None

    def browse_existing_yaml():
        path = filedialog.askopenfilename(
            parent=root, title="Choose existing YOLO dataset configuration",
            filetypes=[("YOLO YAML", "*.yaml *.yml"), ("All files", "*.*")])
        if path:
            existing_yaml.set(path)
            check_existing_yaml(False)

    def browse_existing_folder():
        selected = filedialog.askdirectory(parent=root,
            title="Choose existing YOLO split folder (contains data.yaml)",
            mustexist=True)
        if selected:
            existing_yaml.set(selected)
            check_existing_yaml(False)

    ttk.Button(existing_frame, text="Browse YAML…", command=browse_existing_yaml).grid(
        row=0, column=2, padx=(12, 0))
    existing_actions = ttk.Frame(existing_frame)
    existing_actions.grid(row=2, column=1, sticky="w", pady=(7, 0))
    ttk.Button(existing_actions, text="Browse split folder…",
               command=browse_existing_folder).pack(side="left", padx=(0, 10))
    ttk.Button(existing_actions, text="Check dataset",
               command=check_existing_yaml).pack(side="left")
    # Reserve the bottom command row before packing the expandable notebook.
    buttons = ttk.Frame(main)
    buttons.pack(side="bottom", fill="x", pady=(12, 0))
    notebook = ttk.Notebook(main)
    notebook.pack(fill="both", expand=True)
    split_page = ttk.Frame(notebook)
    train_page = ttk.Frame(notebook)
    notebook.add(split_page, text="1. Dataset & split")
    notebook.add(train_page, text="2. Model & training")
    preannotate_page = ttk.Frame(notebook)
    notebook.add(preannotate_page, text="3. Pre-Annotate")
    sanitise_page = ttk.Frame(notebook)
    notebook.add(sanitise_page, text="4. Sanitise Datasets")
    from dataset_sanitise_ui import DatasetSanitisePanel
    sanitise_panel = DatasetSanitisePanel(sanitise_page, **(sanitise_options or {}))
    sanitise_panel.pack(fill="both", expand=True)
    main.sanitise_panel = sanitise_panel
    replace_page = ttk.Frame(notebook)
    notebook.add(replace_page, text="5. Replace Classes")
    from class_replacement_ui import ReplaceClassesPanel
    replace_panel = ReplaceClassesPanel(replace_page, **(replace_classes_options or {}))
    replace_panel.pack(fill="both", expand=True)
    main.replace_classes_panel = replace_panel
    split_page.columnconfigure(0, weight=1)
    split_page.rowconfigure(0, weight=1)
    split_canvas = tk.Canvas(split_page, highlightthickness=0, bd=0, background="#FFFFFF")
    split_canvas.grid(row=0, column=0, sticky="nsew")
    split_scroll = ttk.Scrollbar(split_page, orient="vertical", command=split_canvas.yview)
    split_scroll.grid(row=0, column=1, sticky="ns")
    split_canvas.configure(yscrollcommand=split_scroll.set)
    split_tab = ttk.Frame(split_canvas, padding=18)
    split_window = split_canvas.create_window((0, 0), window=split_tab, anchor="nw")
    split_canvas.bind("<Configure>", lambda event: split_canvas.itemconfigure(
        split_window, width=event.width))
    split_tab.bind("<Configure>", lambda _e: split_canvas.configure(
        scrollregion=split_canvas.bbox("all")))
    split_tab.columnconfigure(1, weight=1)
    train_page.columnconfigure(0, weight=1)
    train_page.rowconfigure(0, weight=1)
    training_canvas = tk.Canvas(train_page, highlightthickness=0, bd=0)
    training_canvas.grid(row=0, column=0, sticky="nsew")
    training_scroll = ttk.Scrollbar(train_page, orient="vertical",
                                    command=training_canvas.yview)
    training_scroll.grid(row=0, column=1, sticky="ns")
    training_canvas.configure(yscrollcommand=training_scroll.set)
    train_tab = ttk.Frame(training_canvas, padding=18)
    train_tab.columnconfigure(1, weight=1)
    training_window = training_canvas.create_window((0, 0), window=train_tab, anchor="nw")
    training_canvas.bind("<Configure>", lambda event: training_canvas.itemconfigure(
        training_window, width=event.width))
    train_tab.bind("<Configure>", lambda _event: training_canvas.configure(
        scrollregion=training_canvas.bbox("all")))

    def training_mousewheel(event):
        if getattr(event, "num", 0) == 4:
            delta = -1
        elif getattr(event, "num", 0) == 5:
            delta = 1
        else:
            delta = -int(event.delta / 120) if event.delta else 0
        if delta:
            training_canvas.yview_scroll(delta, "units")

    def enable_training_scroll(_event):
        root.bind_all("<MouseWheel>", training_mousewheel)
        root.bind_all("<Button-4>", training_mousewheel)
        root.bind_all("<Button-5>", training_mousewheel)

    def disable_training_scroll(_event):
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.unbind_all(sequence)

    training_canvas.bind("<Enter>", enable_training_scroll)
    training_canvas.bind("<Leave>", disable_training_scroll)

    def split_mousewheel(event):
        if getattr(event, "num", 0) == 4:
            delta = -1
        elif getattr(event, "num", 0) == 5:
            delta = 1
        else:
            delta = -int(event.delta / 120) if event.delta else 0
        if delta:
            split_canvas.yview_scroll(delta, "units")

    split_canvas.bind("<Enter>", lambda _e: (
        root.bind_all("<MouseWheel>", split_mousewheel),
        root.bind_all("<Button-4>", split_mousewheel),
        root.bind_all("<Button-5>", split_mousewheel)))
    split_canvas.bind("<Leave>", disable_training_scroll)

    # Sources: a list of independently labeled mixed folders or YOLO roots.
    sources = []
    ttk.Label(split_tab, text="Source folders").grid(row=0, column=0, sticky="nw", pady=6)
    list_frame = ttk.Frame(split_tab)
    list_frame.grid(row=0, column=1, sticky="nsew", padx=12, pady=6)
    list_frame.columnconfigure(0, weight=1)
    list_frame.rowconfigure(0, weight=1)
    folders = tk.Listbox(list_frame, height=5, selectmode="extended", exportselection=False)
    folders.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(list_frame, command=folders.yview)
    scroll.grid(row=0, column=1, sticky="ns")
    folders.config(yscrollcommand=scroll.set)
    split_output = tk.StringVar()
    results_folder = tk.StringVar()
    output_custom = False
    results_custom = False

    def fill_defaults():
        if not sources:
            return
        root_dir = _autosplit_layout(Path(sources[0]))[1]
        default = root_dir / "combined_split_lists"
        if not output_custom:
            split_output.set(str(default))
        if not results_custom:
            results_folder.set(str(Path(split_output.get()) / "training_runs"))

    def append_sources(paths):
        try:
            selected = _autosplit_source_paths(paths)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Dataset folders", str(exc), parent=root)
            return
        for path in selected:
            normalized = str(path)
            if normalized not in sources:
                sources.append(normalized)
                folders.insert(tk.END, normalized)
        if selected:
            fill_defaults()

    def add_source():
        # One native folder dialog: no custom picker + second navigation window.
        initial = studio_paths.start_dir(Path(sources[-1]).parent if sources else None)
        path = filedialog.askdirectory(parent=root, initialdir=initial,
                                       title="Add a dataset folder", mustexist=True)
        if path:
            append_sources([path])

    def add_pasted_sources():
        import re
        paths = [p.strip().strip('"') for p in re.split(r"[;\n]+", pasted_paths.get())
                 if p.strip()]
        if paths:
            append_sources(paths)
            pasted_paths.set("")

    def remove_source():
        for index in reversed(folders.curselection()):
            folders.delete(index)
            sources.pop(index)
        fill_defaults()

    actions = ttk.Frame(split_tab)
    actions.grid(row=0, column=2, sticky="n", pady=6)
    ttk.Button(actions, text="Add folder…", command=add_source).pack(fill="x", pady=(0, 8))
    ttk.Button(actions, text="Remove selected", command=remove_source).pack(fill="x")
    pasted_paths = tk.StringVar()
    paste_bar = ttk.Frame(split_tab)
    paste_bar.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 12))
    paste_bar.columnconfigure(0, weight=1)
    ttk.Entry(paste_bar, textvariable=pasted_paths).grid(
        row=0, column=0, sticky="ew", padx=(0, 10))
    ttk.Button(paste_bar, text="Add pasted path(s)", command=add_pasted_sources).grid(
        row=0, column=1)
    ttk.Label(paste_bar, text="Paste one folder path or multiple paths separated by ;  "
              "·  images/ + labels/ are recognised as one dataset",
              foreground="#555555").grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))

    ttk.Label(split_tab, text="Split-list output").grid(row=2, column=0, sticky="w", pady=7)
    ttk.Entry(split_tab, textvariable=split_output).grid(row=2, column=1, sticky="ew", padx=12)

    def browse_output():
        nonlocal output_custom
        initial = studio_paths.start_dir(Path(split_output.get()).parent if split_output.get() else None)
        path = filedialog.askdirectory(parent=root, title="Choose split output folder",
                                       initialdir=str(initial), mustexist=True)
        if path:
            output_custom = True
            split_output.set(path)
            fill_defaults()

    ttk.Button(split_tab, text="Browse...", command=browse_output).grid(row=2, column=2)
    ttk.Label(split_tab, text="Train / Val / Test %").grid(row=3, column=0, sticky="nw", pady=8)
    pframe = ttk.Frame(split_tab)
    pframe.grid(row=3, column=1, columnspan=2, sticky="ew", padx=12, pady=8)
    percentages = _make_split_sliders(pframe, (80, 10, 10), tk, ttk)
    ttk.Label(split_tab, text="Adjust any split; totals remain 100%.",
              foreground="#555555").grid(row=4, column=0, columnspan=3,
                                             sticky="w", pady=(0, 8))
    # Off by default: Ultralytics trains on unlabeled background images, which
    # teaches the model to suppress false positives.
    ignore_empty = tk.BooleanVar(value=False)
    ttk.Checkbutton(split_tab, variable=ignore_empty,
                    text="Exclude background images (no annotations) from train and val").grid(
        row=5, column=0, columnspan=3, sticky="w", pady=(15, 10))
    ttk.Label(split_tab, text="Class names (optional)").grid(row=6, column=0, sticky="w", pady=8)
    class_names = tk.StringVar()
    ttk.Entry(split_tab, textvariable=class_names).grid(
        row=6, column=1, columnspan=2, sticky="ew", padx=12)
    ttk.Label(split_tab,
              text="Comma-separated, e.g. plastic, metal. Leave blank to use data.yaml "
                   "from the dataset folders (or generated class_0 names).",
              wraplength=740, foreground="#555555").grid(
        row=7, column=0, columnspan=3, sticky="w", pady=(4, 12))
    # Keep each SensoRTC recording (file-name timestamp) inside one split: no near-duplicate leakage.
    ttk.Label(split_tab, text="Split by recording time").grid(row=8, column=0, sticky="nw", pady=8)
    recording_frame = ttk.Frame(split_tab)
    recording_frame.grid(row=8, column=1, columnspan=2, sticky="w", padx=12, pady=8)
    group_recordings = tk.BooleanVar(value=False)
    recording_mode = tk.StringVar(value="Time blocks of")
    recording_amount = tk.StringVar(value="5")
    recording_guard = tk.StringVar(value="1")
    first_line = ttk.Frame(recording_frame)
    first_line.pack(anchor="w")
    ttk.Checkbutton(first_line, variable=group_recordings, text="Use file-name timestamps:").pack(side="left")
    mode_box = ttk.Combobox(first_line, textvariable=recording_mode, state="readonly", width=14,
                            values=("Time blocks of", "Whole days"))
    mode_box.pack(side="left", padx=6)
    amount_box = ttk.Spinbox(first_line, from_=0.5, to=3600, increment=1, width=6,
                             textvariable=recording_amount)
    amount_box.pack(side="left")
    unit = ttk.Label(first_line, text="s")
    unit.pack(side="left", padx=(4, 12))
    ttk.Label(first_line, text="drop frames within").pack(side="left")
    ttk.Spinbox(first_line, from_=0, to=60, increment=0.5, width=5,
                textvariable=recording_guard).pack(side="left", padx=6)
    ttk.Label(first_line, text="s of the other split").pack(side="left")
    ttk.Label(recording_frame, foreground="#555555", wraplength=720,
              text="Frames of one block (or day) stay in the same split, so near-identical frames never end up "
                   "in train and val. Names like aufnahme_20260812_152811_930.jpg. Belt >= 1 m/s with a ~1 m "
                   "view: frames over 1 s apart show different objects.").pack(anchor="w", pady=(3, 0))

    def recording_mode_changed(*_):
        by_day = recording_mode.get().startswith("Whole")
        amount_box.configure(state="disabled" if by_day else "normal")
    mode_box.bind("<<ComboboxSelected>>", recording_mode_changed)

    def recording_settings():
        if not group_recordings.get():
            return None
        by_day = recording_mode.get().startswith("Whole")
        return time_group_split.validate_settings({
            "mode": "day" if by_day else "block", "block_seconds": recording_amount.get(),
            "guard_seconds": recording_guard.get()})
    # Repeat images of a rare class in train.txt only (validation is untouched).
    ttk.Label(split_tab, text="Oversample a class").grid(row=9, column=0, sticky="w", pady=8)
    oversample_frame = ttk.Frame(split_tab)
    oversample_frame.grid(row=9, column=1, columnspan=2, sticky="w", padx=12)
    ttk.Label(oversample_frame, text="List train images containing").pack(side="left", padx=(0, 6))
    oversample_class = tk.StringVar()

    def fill_oversample_classes():
        names = None
        if class_names.get().strip():
            names = dict(enumerate(n.strip() for n in class_names.get().split(",")))
        else:
            for source in sources:
                try:
                    names = _autosplit_read_names(Path(source))
                except Exception:
                    names = None
                if names:
                    break
        oversample_class_box.configure(values=[f"{i}: {n}" for i, n in sorted((names or {}).items())])

    oversample_class_box = ttk.Combobox(oversample_frame, textvariable=oversample_class, width=18,
                                        postcommand=fill_oversample_classes)
    oversample_class_box.pack(side="left", padx=(0, 6))
    ttk.Label(oversample_frame, text="this many times:").pack(side="left", padx=(0, 6))
    oversample_factor = tk.StringVar(value="1")
    ttk.Spinbox(oversample_frame, from_=1, to=20, increment=1, width=5,
                textvariable=oversample_factor).pack(side="left")
    ttk.Label(split_tab, text="1 = off. Only train.txt gets the repeats; val and test are unchanged, "
                              "so validation metrics stay honest.",
              wraplength=740, foreground="#555555").grid(row=10, column=0, columnspan=3, sticky="w")
    ttk.Label(split_tab, text="Output: train.txt, val.txt, test.txt and autosplit_data.yaml.",
              wraplength=740, foreground="#555555").grid(
        row=11, column=0, columnspan=3, sticky="w", pady=10)

    # Only show the training settings when training is selected.
    yaml_header = ttk.Frame(train_tab)
    yaml_header.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 12))
    yaml_header.columnconfigure(0, weight=1)
    ttk.Label(yaml_header, text="Training configuration",
              font=("Segoe UI", 12, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
    ttk.Label(yaml_header, text="Import Ultralytics args.yaml / best_hyperparameters.yaml").grid(
        row=1, column=0, sticky="w", pady=(0, 5))
    yaml_source = tk.StringVar()
    yaml_status = tk.StringVar(value="Optional · imports advanced train settings, not old model/dataset/output paths")
    imported_advanced = {}
    ttk.Entry(yaml_header, textvariable=yaml_source, state="readonly").grid(
        row=2, column=0, sticky="ew", padx=(0, 10))
    ttk.Button(yaml_header, text="Browse / import…",
               command=lambda: browse_training_yaml()).grid(row=2, column=1, padx=(0, 6))
    ttk.Button(yaml_header, text="Remove import",
               command=lambda: clear_training_yaml()).grid(row=2, column=2)
    ttk.Label(yaml_header, textvariable=yaml_status, foreground="#555555",
              wraplength=700).grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def field(label, row):
        ttk.Label(train_tab, text=label).grid(row=row, column=0,
                                              sticky="w", padx=(0, 15), pady=8)

    version = tk.StringVar(value="11")
    size = tk.StringVar(value="l")
    from model_architecture import RTDETR, YOLO, identify_architecture, choose_architecture
    model_type = tk.StringVar(value=YOLO)
    model_row = ttk.Frame(train_tab)
    model_row.grid(row=1, column=1, sticky="w", pady=8)
    field("Model type / version", 1)
    ttk.Combobox(model_row, textvariable=model_type, values=(YOLO, RTDETR),
                 width=12, state="readonly").pack(side="left", padx=(0, 8))
    version_picker = ttk.Combobox(model_row, textvariable=version, values=("8", "11", "26"), width=7, state="readonly")
    version_picker.pack(side="left")
    field("Model size", 2)
    size_picker = ttk.Combobox(train_tab, textvariable=size, values=("n", "s", "m", "l", "x"), width=16, state="readonly")
    size_picker.grid(row=2, column=1, sticky="w", pady=8)
    def adapt_model_type(*_):
        is_rt = model_type.get() == RTDETR
        version_picker.configure(state="disabled" if is_rt else "readonly")
        size_picker.configure(values=("l", "x") if is_rt else ("n", "s", "m", "l", "x"))
        if is_rt and size.get() not in ("l", "x"):
            size.set("l")
    def selected_version():
        return "rtdetr" if model_type.get() == RTDETR else version.get()
    field("Pretrained weights (.pt)", 3)
    custom_weights = tk.StringVar()
    ttk.Entry(train_tab, textvariable=custom_weights).grid(row=3, column=1,
                                                            sticky="ew", pady=8)

    def choose_weights():
        path = filedialog.askopenfilename(parent=root, title="Select existing Ultralytics weights",
                                          filetypes=[("PyTorch Ultralytics weights", "*.pt")])
        if path:
            custom_weights.set(path)
            found = identify_architecture(path)
            if found: model_type.set(found)

    ttk.Button(train_tab, text="Browse...", command=choose_weights).grid(row=3, column=2,
                                                                           padx=(12, 0))
    ttk.Label(train_tab, text="Optional: choose an existing best.pt to fine-tune; "
              "otherwise use version + size.", foreground="#555555").grid(
        row=4, column=1, columnspan=2, sticky="w")
    field("Training duration", 5)
    duration_mode = tk.StringVar(value="Epochs")
    duration = tk.StringVar(value="100")
    durations = ttk.Frame(train_tab)
    durations.grid(row=5, column=1, sticky="w", pady=8)
    duration_picker = ttk.Combobox(durations, textvariable=duration_mode,
                                   values=("Epochs", "Hours"), state="readonly", width=12)
    duration_picker.pack(side="left", padx=(0, 8))
    ttk.Entry(durations, textvariable=duration, width=12).pack(side="left")
    duration_picker.bind("<<ComboboxSelected>>", lambda _event: duration.set(
        "100" if duration_mode.get() == "Epochs" else "1"))
    field("Early stopping (patience)", 6)
    patience = tk.StringVar(value="100")
    ttk.Entry(train_tab, textvariable=patience, width=15).grid(row=6, column=1, sticky="w")
    ttk.Label(train_tab, text="Epochs without validation fitness improvement. 0 = disabled.",
              foreground="#555555", wraplength=260).grid(row=6, column=2, sticky="w", padx=(8, 0))
    field("Batch size", 7)
    batch = tk.StringVar(value="16")
    ttk.Entry(train_tab, textvariable=batch, width=15).grid(row=7, column=1, sticky="w")
    field("Image size (imgsz)", 8)
    imgsz = tk.StringVar(value="640")
    ttk.Entry(train_tab, textvariable=imgsz, width=15).grid(row=8, column=1, sticky="w")
    field("Cache", 9)
    cache = tk.StringVar(value="off")
    ttk.Combobox(train_tab, textvariable=cache, values=("off", "ram", "disk"),
                 width=15, state="readonly").grid(row=9, column=1, sticky="w", pady=8)
    ttk.Label(train_tab, text="disk = builds .npy files next to the images on the first epoch, "
              "then much faster. ram = fastest but needs lots of memory. "
              "Recommended for large images.", wraplength=600,
              foreground="#555555").grid(row=10, column=1, columnspan=2, sticky="w")
    field("Workers", 11)
    workers = tk.StringVar(value="8")
    ttk.Entry(train_tab, textvariable=workers, width=15).grid(row=11, column=1, sticky="w")
    ttk.Label(train_tab, text="Dataloader worker processes. 0 = main process only (slowest).",
              wraplength=260, foreground="#555555").grid(
        row=11, column=2, sticky="w", padx=(8, 0))
    model_type.trace_add("write", adapt_model_type)
    def adapt_custom_weights(*_):
        found = identify_architecture(custom_weights.get())
        if found: model_type.set(found)
    custom_weights.trace_add("write", adapt_custom_weights)
    field("Training device", 13)
    choices = {"auto": "Auto (prefer GPU)", "cpu": "CPU", "gpu": "GPU 0 (CUDA)"}
    device = tk.StringVar(value=choices["auto"])
    ttk.Combobox(train_tab, textvariable=device, values=tuple(choices.values()),
                 width=25, state="readonly").grid(row=13, column=1, sticky="w", pady=8)
    cuda_install = tk.BooleanVar(value=False)
    cuda_checkbox = ttk.Checkbutton(train_tab, variable=cuda_install,
                                    text="Install CUDA PyTorch if needed (NVIDIA, opt-in)")
    cuda_checkbox.grid(row=14, column=0, columnspan=3, sticky="w", pady=(0, 10))

    def toggle_cuda(*_args):
        if device.get() == choices["gpu"]:
            cuda_checkbox.state(["!disabled"])
        else:
            cuda_install.set(False)
            cuda_checkbox.state(["disabled"])

    device.trace_add("write", toggle_cuda)
    toggle_cuda()
    field("Training results folder", 15)
    ttk.Entry(train_tab, textvariable=results_folder).grid(row=15, column=1,
                                                            sticky="ew", pady=8)

    def browse_results():
        nonlocal results_custom
        path = filedialog.askdirectory(parent=root, title="Choose training results folder",
                                       initialdir=studio_paths.start_dir(results_folder.get()), mustexist=True)
        if path:
            results_custom = True
            results_folder.set(path)

    ttk.Button(train_tab, text="Browse...", command=browse_results).grid(row=15, column=2,
                                                                           padx=(12, 0))
    field("Run name", 16)
    run_name = tk.StringVar(value=run_naming.AUTO)
    ttk.Entry(train_tab, textvariable=run_name).grid(row=16, column=1, sticky="ew")
    ttk.Label(train_tab, text="auto = e.g. YOLOv8s_1024_clspw_1", foreground="#555555").grid(
        row=16, column=2, sticky="w", padx=(12, 0))
    compact_progress = tk.BooleanVar(value=True)
    ttk.Checkbutton(train_tab, variable=compact_progress,
                    text="Compact console log (live progress and graphs still update)").grid(
        row=17, column=0, columnspan=3, sticky="w", pady=(12, 6))
    ttk.Label(train_tab, text="Training creates model checkpoints and metrics in the results folder.",
              foreground="#555555").grid(row=18, column=0, columnspan=3,
                                           sticky="w", pady=(6, 0))

    cleanup_disk_cache = tk.BooleanVar(value=True)
    cleanup_box = ttk.Checkbutton(
        train_tab, variable=cleanup_disk_cache,
        text="Delete newly created disk .npy caches after training (also on error)")
    cleanup_box.grid(row=19, column=0, columnspan=3, sticky="w", pady=(12, 5))
    ttk.Label(train_tab, text="Existing .npy caches are preserved; images and labels are untouched.",
              foreground="#555555", wraplength=620).grid(
        row=20, column=1, columnspan=2, sticky="w")

    def update_cache_cleanup(*_args):
        cleanup_box.state(["!disabled"] if cache.get() == "disk" else ["disabled"])

    cache.trace_add("write", update_cache_cleanup)
    update_cache_cleanup()

    augmentation = {}
    augmentation_summary = tk.StringVar(value=augmentation_summary_text({}))
    def apply_augmentation(values):
        # Values equal to the Ultralytics default are not kept: training then
        # uses the library default, as with an untouched window.
        values = augmentation_changes(values)
        augmentation.clear()
        augmentation.update(values)
        augmentation_summary.set(augmentation_summary_text(values))
    ttk.Button(train_tab, text="Augmentation / close mosaic…", command=lambda: edit_augmentation(
        root, augmentation, apply_augmentation)).grid(row=21, column=0, sticky="w", pady=(12, 6))
    ttk.Label(train_tab, textvariable=augmentation_summary, wraplength=600).grid(
        row=21, column=1, columnspan=2, sticky="w", padx=(8, 0))

    # Optimizer, learning rate, warmup and loss weights (incl. CLS) in one window.
    hyperparameters = {}
    hyperparameter_text = tk.StringVar(value="Ultralytics defaults")
    def apply_hyperparameters(values):
        hyperparameters.clear()
        hyperparameters.update(values)
        hyperparameter_text.set(hyperparameter_summary(values))
    ttk.Button(train_tab, text="Hyperparameters…", command=lambda: edit_hyperparameters(
        root, hyperparameters, apply_hyperparameters,
        rtdetr=model_type.get() == RTDETR)).grid(row=22, column=0, sticky="w", pady=(6, 6))
    ttk.Label(train_tab, textvariable=hyperparameter_text, wraplength=600).grid(
        row=22, column=1, columnspan=2, sticky="w", padx=(8, 0))

    # Extra best_<metric>.pt files; Ultralytics best.pt and early stopping stay stock.
    def best_metric_class_names():
        """Class names from the chosen dataset, for the class list (best effort)."""
        try:
            import yaml
            if operation.get() == "train_existing" and existing_yaml.get().strip():
                info = resolve_existing_dataset_yaml(existing_yaml.get())
                data = yaml.safe_load(Path(info["yaml"]).read_text(encoding="utf-8-sig")) or {}
                names = data.get("names")
                return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in (names or {}).items()}
            if class_names.get().strip():
                return dict(enumerate(n.strip() for n in class_names.get().split(",")))
            for source in sources:
                found = _autosplit_read_names(Path(source))
                if found:
                    return found
        except Exception:
            return None
        return None

    extra_best = []
    extra_best_text = tk.StringVar(value=best_model_metric.summary_text([]))

    def apply_extra_best(values):
        extra_best[:] = values
        extra_best_text.set(best_model_metric.summary_text(values, best_metric_class_names()))
    ttk.Button(train_tab, text="Extra best checkpoints…", command=lambda: best_model_metric.edit_extra_metrics(
        root, extra_best, apply_extra_best, best_metric_class_names)).grid(row=23, column=0, sticky="w", pady=(6, 6))
    ttk.Label(train_tab, textvariable=extra_best_text, wraplength=600).grid(
        row=23, column=1, columnspan=2, sticky="w", padx=(8, 0))

    def chosen_best_metric():
        return best_model_metric.validate_best_metrics(extra_best, best_metric_class_names())

    def _training_yaml_preview(info):
        """Inspect the exact imported settings before altering the form."""
        import json
        dialog = tk.Toplevel(root)
        dialog.title("Import Ultralytics training parameters")
        dialog.transient(root)
        dialog.geometry("700x540")
        dialog.minsize(540, 360)
        content = ttk.Frame(dialog, padding=16)
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="Review training YAML import",
                  font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(content, text="Model, dataset, run name and output folder stay under GUI control.",
                  foreground="#555555").pack(anchor="w", pady=(4, 9))
        from tkinter.scrolledtext import ScrolledText
        details = ScrolledText(content, wrap="word", height=18, font=("Consolas", 9))
        details.pack(fill="both", expand=True)
        groups = [
            ("Visible fields (applied to GUI)", info["visible"]),
            ("Augmentation parameters", info["augmentation"]),
            ("Advanced model.train() settings", info["advanced"]),
            ("Ignored / protected args.yaml fields", info["skipped"]),
        ]
        details.insert("end", "Source: " + info["source"] + "\n\n")
        for title, settings in groups:
            details.insert("end", f"{title} ({len(settings)}):\n")
            details.insert("end", (json.dumps(settings, indent=2, ensure_ascii=False)
                                   if settings else "(none)") + "\n\n")
        details.configure(state="disabled")
        actions = ttk.Frame(content)
        actions.pack(fill="x", pady=(12, 0))

        def apply_import():
            ui = info["visible"]
            # Hyperparameters go to their own window; the rest stays "advanced".
            imported_hp = {k: v for k, v in info["advanced"].items() if k in HYPERPARAMETER_KEYS}
            if "cls" in ui:
                imported_hp["cls"] = ui["cls"]
            try:
                imported_hp = validate_hyperparameters(imported_hp)
            except ValueError as exc:
                messagebox.showerror("Invalid training YAML", str(exc), parent=dialog)
                return
            if "time" in ui:
                duration_mode.set("Hours")
                duration.set(str(ui["time"]))
            elif "epochs" in ui:
                duration_mode.set("Epochs")
                duration.set(str(ui["epochs"]))
            for key, var in (("patience", patience), ("batch", batch), ("imgsz", imgsz),
                             ("workers", workers), ("cache", cache)):
                if key in ui:
                    var.set(str(ui[key]))
            if "device" in ui:
                device.set(choices[ui["device"]])
            apply_augmentation(info["augmentation"])
            apply_hyperparameters(imported_hp)
            imported_advanced.clear()
            imported_advanced.update({k: v for k, v in info["advanced"].items()
                                      if k not in HYPERPARAMETER_KEYS})
            yaml_source.set(info["source"])
            yaml_status.set(
                f"Imported: {len(ui)} GUI, {len(info['augmentation'])} augmentation, "
                f"{len(imported_hp)} hyperparameter, {len(imported_advanced)} advanced settings. "
                f"{len(info['skipped'])} ignored/protected; settings in the GUI may be edited.")
            dialog.destroy()

        ttk.Button(actions, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(actions, text="Apply settings", command=apply_import).pack(
            side="right", padx=(0, 8))
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        return dialog

    def browse_training_yaml():
        selected = filedialog.askopenfilename(
            parent=root, title="Import Ultralytics training arguments",
            filetypes=[("Ultralytics YAML", "*.yaml *.yml"), ("All files", "*.*")],
        )
        if not selected:
            return
        try:
            info = parse_training_yaml(selected)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid training YAML", str(exc), parent=root)
            return
        _training_yaml_preview(info)

    def clear_training_yaml():
        yaml_source.set("")
        imported_advanced.clear()
        yaml_status.set("Import cleared. Current visible fields and augmentation selections remain editable.")

    # 3. Pre-Annotate: independent of the selected split/training workflow.
    preannotate_page.columnconfigure(0, weight=1)
    annotate_canvas = tk.Canvas(preannotate_page, highlightthickness=0, bd=0)
    annotate_canvas.grid(row=0, column=0, sticky="nsew")
    preannotate_page.rowconfigure(0, weight=1)
    annotate_scroll = ttk.Scrollbar(preannotate_page, orient="vertical",
                                    command=annotate_canvas.yview)
    annotate_scroll.grid(row=0, column=1, sticky="ns")
    annotate_canvas.configure(yscrollcommand=annotate_scroll.set)
    annotate_tab = ttk.Frame(annotate_canvas, padding=18)
    annotate_tab.columnconfigure(1, weight=1)
    annotate_window = annotate_canvas.create_window((0, 0), window=annotate_tab, anchor="nw")
    annotate_canvas.bind("<Configure>", lambda e: annotate_canvas.itemconfigure(
        annotate_window, width=e.width))
    annotate_tab.bind("<Configure>", lambda _e: annotate_canvas.configure(
        scrollregion=annotate_canvas.bbox("all")))
    annotate_canvas.bind("<Enter>", lambda _e: (
        root.bind_all("<MouseWheel>", lambda ev: annotate_canvas.yview_scroll(
            -int(ev.delta / 120), "units") if ev.delta else None),
        root.bind_all("<Button-4>", lambda _ev: annotate_canvas.yview_scroll(-1, "units")),
        root.bind_all("<Button-5>", lambda _ev: annotate_canvas.yview_scroll(1, "units"))))
    annotate_canvas.bind("<Leave>", disable_training_scroll)

    ttk.Label(annotate_tab, text="Generate YOLO bounding-box annotations",
              font=("Segoe UI", 12, "bold")).grid(row=0, column=0, columnspan=3,
                                                     sticky="w", pady=(0, 8))
    ttk.Label(annotate_tab, text="Images are not moved. Existing .txt labels are "
              "preserved by default. Review generated predictions before training.",
              wraplength=700, foreground="#555555").grid(
        row=1, column=0, columnspan=3, sticky="w", pady=(0, 12))

    def annotate_field(row, caption):
        ttk.Label(annotate_tab, text=caption).grid(row=row, column=0,
                                                    sticky="w", padx=(0, 12), pady=7)

    anno_dataset = tk.StringVar()
    annotate_field(2, "Dataset / images folder")
    ttk.Entry(annotate_tab, textvariable=anno_dataset).grid(row=2, column=1,
                                                             sticky="ew", pady=7)
    def browse_anno_dataset():
        folder = filedialog.askdirectory(parent=root, title="Select images or dataset root")
        if folder:
            anno_dataset.set(folder)
    ttk.Button(annotate_tab, text="Browse…", command=browse_anno_dataset).grid(
        row=2, column=2, padx=(10, 0))

    annotate_field(3, "Model source")
    anno_model_source = tk.StringVar(value="Ultralytics pretrained")
    ttk.Combobox(annotate_tab, state="readonly", textvariable=anno_model_source,
                 values=("Ultralytics pretrained", "Trained .pt file"), width=23).grid(
        row=3, column=1, sticky="w", pady=7)
    annotate_field(4, "Pretrained model")
    anno_pretrained = tk.StringVar(value="yolo11l.pt")
    model_options = tuple(_build_model_filename(v, z)
                          for v in ("8", "11", "26") for z in ("n", "s", "m", "l", "x")) + ("rtdetr-l.pt", "rtdetr-x.pt")
    anno_pretrained_widget = ttk.Combobox(annotate_tab, textvariable=anno_pretrained,
                                          values=model_options, state="readonly", width=23)
    anno_pretrained_widget.grid(row=4, column=1, sticky="w", pady=7)
    annotate_field(5, "Trained weights (.pt)")
    anno_weights = tk.StringVar()
    anno_weights_widget = ttk.Entry(annotate_tab, textvariable=anno_weights)
    anno_weights_widget.grid(row=5, column=1, sticky="ew", pady=7)
    def browse_anno_model():
        chosen = filedialog.askopenfilename(parent=root, title="Choose trained Ultralytics weights",
                                             filetypes=[("Ultralytics weights", "*.pt")])
        if chosen:
            anno_weights.set(chosen)
    anno_browse_widget = ttk.Button(annotate_tab, text="Browse…", command=browse_anno_model)
    anno_browse_widget.grid(row=5, column=2, padx=(10, 0))

    def change_model_source(*_args):
        custom = anno_model_source.get() == "Trained .pt file"
        anno_pretrained_widget.configure(state="disabled" if custom else "readonly")
        anno_weights_widget.configure(state="normal" if custom else "disabled")
        anno_browse_widget.configure(state="normal" if custom else "disabled")
    anno_model_source.trace_add("write", change_model_source)
    change_model_source()

    annotate_field(6, "Confidence (conf)")
    anno_conf = tk.StringVar(value="0.25")
    ttk.Entry(annotate_tab, textvariable=anno_conf, width=16).grid(row=6, column=1, sticky="w")
    annotate_field(7, "NMS IoU (iou)")
    anno_iou = tk.StringVar(value="0.70")
    anno_iou_entry = ttk.Entry(annotate_tab, textvariable=anno_iou, width=16)
    anno_iou_entry.grid(row=7, column=1, sticky="w")
    anno_agnostic = tk.BooleanVar(value=True)
    anno_agnostic_check = ttk.Checkbutton(
        annotate_tab, variable=anno_agnostic,
        text="Class-agnostic NMS (one box per object across classes)")
    anno_agnostic_check.grid(row=7, column=2, sticky="w", padx=(10, 0))
    def adapt_anno_model(*_):
        source = anno_weights.get() if anno_model_source.get() == "Trained .pt file" else anno_pretrained.get()
        state = "disabled" if identify_architecture(source) == RTDETR else "normal"
        anno_iou_entry.configure(state=state)
        anno_agnostic_check.configure(state=state)
    for var in (anno_model_source, anno_weights, anno_pretrained):
        var.trace_add("write", adapt_anno_model)
    annotate_field(8, "Maximum detections (max_det)")
    anno_max_det = tk.StringVar(value="300")
    ttk.Entry(annotate_tab, textvariable=anno_max_det, width=16).grid(row=8, column=1, sticky="w")
    annotate_field(9, "Inference image size")
    anno_imgsz = tk.StringVar(value="1280")
    ttk.Entry(annotate_tab, textvariable=anno_imgsz, width=16).grid(row=9, column=1, sticky="w")
    annotate_field(10, "Inference device")
    anno_device = tk.StringVar(value="auto")
    ttk.Combobox(annotate_tab, state="readonly", textvariable=anno_device,
                 values=("auto", "0", "cpu"), width=16).grid(row=10, column=1, sticky="w")
    annotate_field(11, "Optional labels output")
    anno_labels = tk.StringVar()
    ttk.Entry(annotate_tab, textvariable=anno_labels).grid(row=11, column=1,
                                                            sticky="ew", pady=7)
    def browse_anno_labels():
        chosen = filedialog.askdirectory(parent=root, title="Choose output labels folder")
        if chosen:
            anno_labels.set(chosen)
    ttk.Button(annotate_tab, text="Browse…", command=browse_anno_labels).grid(
        row=11, column=2, padx=(10, 0))
    ttk.Label(annotate_tab, text="Leave blank: sibling labels/ for images/, "
              "or alongside images in a mixed folder.", foreground="#555555",
              wraplength=680).grid(row=12, column=1, columnspan=2, sticky="w")
    anno_overwrite = tk.BooleanVar(value=False)
    ttk.Checkbutton(annotate_tab, variable=anno_overwrite,
                    text="Overwrite existing annotation files (otherwise skip)").grid(
        row=13, column=0, columnspan=3, sticky="w", pady=(12, 6))
    ttk.Label(annotate_tab, text="Important: pretrained COCO class IDs may not match "
              "your dataset's class IDs. Check class mappings and manually review "
              "generated labels before training.", foreground="#B53A43",
              wraplength=700).grid(row=14, column=0, columnspan=3, sticky="w", pady=(8, 4))

    chosen_settings = {}

    def submit():
        if notebook.select() == str(replace_page):
            replace_panel.start_scan()
            return
        if notebook.select() == str(sanitise_page):
            sanitise_panel.start_scan()
            return
        if notebook.select() == str(preannotate_page):
            from preannotate_dataset import _settings
            annotation = {
                "dataset_folder": anno_dataset.get().strip().strip('"'),
                "model": (anno_weights.get().strip().strip('"')
                          if anno_model_source.get() == "Trained .pt file"
                          else anno_pretrained.get()),
                "conf": anno_conf.get(), "iou": anno_iou.get(),
                "max_det": anno_max_det.get(), "imgsz": anno_imgsz.get(),
                "device": anno_device.get(),
                "labels_folder": anno_labels.get().strip().strip('"') or None,
                "overwrite": anno_overwrite.get(),
                "agnostic_nms": bool(anno_agnostic.get()),
            }
            try:
                _settings(**annotation)
                annotation["architecture"] = choose_architecture(annotation["model"], root)
            except (ValueError, OSError) as exc:
                messagebox.showerror("Invalid pre-annotation settings", str(exc), parent=root)
                return
            if embedded:
                if on_preannotate is not None:
                    on_preannotate(annotation)
            else:
                chosen_settings["preannotate"] = annotation
                root.destroy()
            return
        mode = operation.get()
        existing_info = None
        try:
            if mode == "train_existing":
                existing_info = check_existing_yaml(show_error=False)
                if existing_info is None:
                    raise ValueError(existing_preview.get())
                # Sentinel: an existing split has neither source folders nor
                # new split percentages. Never overwrite existing manifests.
                values = {
                    "existing_data_yaml": existing_info["yaml"],
                    "train_after_split": True,
                    "dataset_paths": None,
                }
                default_project = str(Path(existing_info["yaml"]).parent / "training_runs")
            else:
                if not sources:
                    raise ValueError("Add at least one source dataset folder.")
                weights = [float(x.get().strip().replace(",", ".")) for x in percentages]
                if (not all(math.isfinite(w) and 0 <= w <= 100 for w in weights)
                        or abs(sum(weights) - 100) > 0.01 or weights[0] <= 0):
                    raise ValueError("Split percentages must add up to 100 (train > 0%).")
                if mode == "split_train" and weights[1] <= 0:
                    raise ValueError("Validation percentage must be above zero for training.")
                out = split_output.get().strip().strip('"')
                if not out:
                    raise ValueError("Choose a split output folder.")
                out = Path(out).expanduser().resolve()
                if out.exists() and not out.is_dir():
                    raise ValueError("Split output destination is not a folder.")
                names = [n.strip() for n in class_names.get().split(",")] if class_names.get().strip() else None
                if names is not None and (not all(names) or len(names) != len(set(names))):
                    raise ValueError("Class names must be nonempty and unique.")
                values = {
                    "dataset_paths": sources[:], "output_dir": out,
                    "weights": tuple(w / 100 for w in weights),
                    "ignore_empty_images": ignore_empty.get(),
                    "oversample": validate_oversample({"class": oversample_class.get(),
                                                       "factor": oversample_factor.get()}),
                    "group_by_recording": recording_settings(),
                    "class_names": names, "train_after_split": mode == "split_train",
                }
                default_project = str(out / "training_runs")
            if mode != "split_only":
                model_weights = custom_weights.get().strip().strip('"')
                if model_weights and not Path(model_weights).expanduser().is_file():
                    raise ValueError(f"Weights file not found: {model_weights}")
                if not model_weights:
                    _build_model_filename(selected_version(), size.get())
                architecture = choose_architecture(model_weights, root) if model_weights else model_type.get()
                n_patience = validate_patience(patience.get())
                n_batch = int(batch.get())
                n_imgsz = int(imgsz.get())
                n_workers = int(workers.get())
                if n_workers < 0:
                    raise ValueError("Workers must be a non-negative integer.")
                chosen_hp = validate_hyperparameters(hyperparameters)
                selected_cls_weight = 0.5 if architecture == RTDETR else _validate_cls_weight(
                    chosen_hp.pop("cls", 0.5))
                selected_best_metric = chosen_best_metric()
                if n_batch <= 0 or n_imgsz <= 0:
                    raise ValueError("Batch and image size must be positive integers.")
                duration_text = duration.get().strip().replace(",", ".")
                hours = None
                epochs = None
                if duration_mode.get() == "Hours":
                    hours = float(duration_text)
                    if not math.isfinite(hours) or hours <= 0:
                        raise ValueError("Training hours must be positive.")
                else:
                    epochs = int(duration_text)
                    if epochs <= 0:
                        raise ValueError("Training epochs must be positive.")
                results = results_folder.get().strip().strip('"')
                if not results_custom and mode == "train_existing":
                    results = default_project
                project_path = results or default_project
                values.update({
                    "version": selected_version(), "size": size.get(), "architecture": architecture,
                    "model_path": model_weights or None, "epochs": epochs,
                    "time": hours, "patience": n_patience, "batch": n_batch, "imgsz": n_imgsz,
                    "cache": cache.get(), "workers": n_workers,
                    "cleanup_disk_cache": cleanup_disk_cache.get(),
                    "cls_weight": selected_cls_weight,
                    "augmentation": validate_augmentation(augmentation),
                    "training_overrides": validate_training_overrides({**imported_advanced, **chosen_hp}),
                    "device": next(k for k, v in choices.items() if v == device.get()),
                    "auto_install_cuda": cuda_install.get(),
                    "project": project_path, "run_name": run_name.get().strip() or run_naming.AUTO,
                    "compact_progress": compact_progress.get(),
                    "extra_best_metrics": selected_best_metric,
                })
            if mode != "train_existing":
                existing = [str(out / p) for p in ("train.txt", "val.txt", "test.txt", "autosplit_data.yaml")
                            if (out / p).exists()]
                if existing and not messagebox.askyesno(
                    "Overwrite split files", "Replace these files?\n\n" + "\n".join(existing),
                    parent=root,
                ):
                    return
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=root)
            return
        chosen_settings.update(values)
        if embedded:
            on_submit(dict(values))
        else:
            root.destroy()

    if not embedded:
        ttk.Button(buttons, text="Cancel", command=root.destroy).pack(side="right")
    launch_button = ttk.Button(buttons, command=submit)
    launch_button.pack(side="right", padx=(0, 12))

    def update_launch(*_args):
        mode = operation.get()
        is_training = mode != "split_only"
        is_existing = mode == "train_existing"
        notebook.tab(train_page, state="normal" if is_training else "disabled")
        notebook.tab(split_page, state="disabled" if is_existing else "normal")
        if is_existing:
            existing_frame.pack(fill="x", pady=(0, 8), after=mode_bar)
            if notebook.select() not in (str(preannotate_page), str(sanitise_page), str(replace_page)):
                notebook.select(train_page)
        else:
            existing_frame.pack_forget()
            if not results_custom and sources:
                fill_defaults()
            if notebook.select() not in (str(preannotate_page), str(sanitise_page), str(replace_page)) and (
                    not is_training or notebook.select() == str(train_page)):
                notebook.select(split_page)
        update_action_button()

    def update_action_button(_event=None):
        if notebook.select() == str(replace_page):
            launch_button.configure(text="Scan labels")
        elif notebook.select() == str(sanitise_page):
            launch_button.configure(text="Scan dataset / preview")
        elif notebook.select() == str(preannotate_page):
            launch_button.configure(text="Start pre-annotation")
        else:
            launch_button.configure(text={
                "split_train": "Create splits + train",
                "split_only": "Create split lists",
                "train_existing": "Train existing dataset",
            }[operation.get()])

    notebook.bind("<<NotebookTabChanged>>", update_action_button, add="+")
    operation.trace_add("write", update_launch)
    update_launch()
    if embedded:
        return main, launch_button
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return chosen_settings or None


def _train_with_compact_progress(model, train_args, compact_progress=True, extra_callbacks=()):
    """Run native Ultralytics training, reporting throttled per-batch progress.

    Compact mode suppresses only the console tqdm bars. Ultralytics performs
    the same training and dataloading in both modes. Callbacks are registered
    for the duration of one model.train() invocation and removed afterward.
    """
    import time as _clock
    from contextlib import ExitStack
    from unittest.mock import patch
    from functools import partial
    from training_log import format_iteration_progress

    state = {"epoch": 0, "epochs": 0, "iteration": 0, "iterations": 0,
             "last_emit": 0.0}

    def emit_progress(force=False):
        if not state["iterations"]:
            return
        now = _clock.monotonic()
        if force or now - state["last_emit"] >= 0.5:
            print(format_iteration_progress(
                state["epoch"], state["epochs"], state["iteration"],
                state["iterations"]), flush=True)
            state["last_emit"] = now

    def epoch_start(trainer):
        state["epoch"] = int(trainer.epoch) + 1
        state["epochs"] = int(trainer.epochs)
        loader = getattr(trainer, "train_loader", None)
        state["iterations"] = len(loader) if loader is not None else 0
        state["iteration"] = 0
        emit_progress(force=True)

    def batch_end(trainer):
        state["iteration"] += 1
        emit_progress(force=state["iteration"] >= state["iterations"])

    def epoch_summary(trainer):
        from training_log import epoch_metrics_from_trainer, format_epoch_metrics, loss_summary
        event = epoch_metrics_from_trainer(trainer)
        # Ultralytics also calls this hook once for final best-model evaluation;
        # that is not an additional training epoch.
        if event["epoch"] > event["epochs"]:
            return
        # Always send epoch metrics to the live graph, even in non-compact mode.
        print(format_epoch_metrics(event), flush=True)
        if compact_progress:
            epoch, total = event["epoch"], event["epochs"]
            print(f"Training | epoch={epoch}/{total} | {loss_summary(trainer)}", flush=True)
            values = []
            for key, label in (("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall"),
                               ("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50–95"),
                               ("val/box_loss", "box_loss"), ("val/cls_loss", "cls_loss"),
                               ("val/dfl_loss", "dfl_loss")):
                if key in event["metrics"]:
                    values.append(f"{label}={event['metrics'][key]:.4f}")
            if values:
                print(f"Validation | epoch={epoch}/{total} | " + " | ".join(values), flush=True)
            from training_log import format_class_validation
            per_class = format_class_validation(event)
            if per_class:
                print(per_class, flush=True)

    with ExitStack() as stack:
        if hasattr(model, "add_callback"):
            callbacks = (("on_train_epoch_start", epoch_start),
                         ("on_train_batch_end", batch_end),
                         ("on_fit_epoch_end", epoch_summary)) + tuple(extra_callbacks)
            for event, callback in callbacks:
                model.add_callback(event, callback)
            if hasattr(model, "callbacks") and isinstance(model.callbacks, dict):
                def remove_callbacks():
                    for event, callback in callbacks:
                        entries = model.callbacks.get(event, [])
                        if callback in entries:
                            entries.remove(callback)
                stack.callback(remove_callbacks)

        if compact_progress:
            import ultralytics.engine.trainer as trainer_module
            import ultralytics.engine.validator as validator_module
            from ultralytics.utils import LOGGER
            from training_log import ReadableTrainingFilter
            formatter = ReadableTrainingFilter()
            LOGGER.addFilter(formatter)
            stack.callback(LOGGER.removeFilter, formatter)
            for module in (trainer_module, validator_module):
                original = getattr(module, "TQDM", None)
                if original is not None:
                    # Disable progress printing, not tqdm iteration or training.
                    stack.enter_context(patch.object(module, "TQDM", partial(original, disable=True)))
        return model.train(**train_args)


def _auto_run_name(model_file, imgsz, cls_weight, training_overrides, augmentation, oversample,
                   names, architecture):
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT as defaults
    except Exception:
        defaults = {}
    if oversample:
        try:
            oversample = {**oversample, "class": resolve_class_choice(oversample["class"], names)}
        except ValueError:
            pass
    return run_naming.auto_run_name(
        model_file, imgsz, cls_weight=cls_weight, overrides=training_overrides,
        augmentation=augmentation, augmentation_defaults=defaults, oversample=oversample,
        class_names=names, rtdetr=str(architecture or "").upper().replace("-", "") == "RTDETR")


def _named_best_copy(run_dir):
    """weights/<run name>.pt next to best.pt, so the file keeps its settings when shared."""
    import shutil
    from pathlib import Path
    best = Path(run_dir) / "weights" / "best.pt"
    if not best.is_file():
        return None
    target = best.with_name(Path(run_dir).name + ".pt")
    try:
        shutil.copy2(best, target)
    except OSError as exc:
        print(f"WARNING: Could not write {target.name}: {exc}", flush=True)
        return None
    print(f"Named copy of best.pt: {target}", flush=True)
    return target


def autosplit_and_train_model(
    dataset_paths=None, output_dir=None, weights=(0.8, 0.1, 0.1),
    ignore_empty_images=False, train_after_split=True, class_names=None,
    version="11", size="l", model_path=None, epochs=100, time=None,
    batch=16, imgsz=640, device="auto", auto_install_cuda=False,
    project=None, run_name="train", compact_progress=True, cls_weight=0.5,
    existing_data_yaml=None, cache="off", workers=8,
    cleanup_disk_cache=True, cache_cleanup_manifest=None, augmentation=None,
    training_overrides=None, architecture=None, patience=None, extra_best_metrics=None,
    oversample=None, group_by_recording=None,
):
    """Create YOLO split lists, split and train, or train an existing split.

    Pass existing_data_yaml (path to data.yaml, autosplit_data.yaml, or a
    containing directory) to skip splitting entirely. In existing mode, no
    source dataset YAML, image, label, or split manifest is changed.
    """
    import math
    from pathlib import Path

    existing_mode = existing_data_yaml is not None
    if dataset_paths is None and not existing_mode:
        settings = _all_in_one_gui()
        if settings is None:
            print("Cancelled: no split or training started.")
            return None
        if "preannotate" in settings:
            from preannotate_dataset import preannotate_dataset
            return preannotate_dataset(**settings["preannotate"])
        return autosplit_and_train_model(**settings)
    if existing_mode and dataset_paths:
        raise ValueError("Choose either existing_data_yaml or source folders, not both.")
    if existing_mode and not train_after_split:
        raise ValueError("Existing-dataset mode is training only; use split-only for new splits.")
    if not existing_mode:
        weights = tuple(float(w) for w in weights)
        if train_after_split and len(weights) == 3 and weights[1] <= 0:
            raise ValueError("Training requires a validation split above zero.")
    augmentation = validate_augmentation(augmentation)
    training_overrides = validate_training_overrides(training_overrides)
    if train_after_split:
        if patience is not None:
            patience = validate_patience(patience)
        batch = int(batch)
        imgsz = int(imgsz)
        if batch <= 0 or imgsz <= 0:
            raise ValueError("Batch and image size must be positive.")
        cls_weight = _validate_cls_weight(cls_weight)
        if cache is False or cache is None:
            cache = "off"
        elif cache is True:
            cache = "ram"
        if cache not in ("off", "ram", "disk"):
            raise ValueError("Cache must be 'off', 'ram', or 'disk'.")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ValueError("Workers must be a non-negative integer.")
        if not isinstance(cleanup_disk_cache, bool):
            raise ValueError("Disk cache cleanup must be enabled or disabled.")
        if time is not None:
            time = float(time)
            if not math.isfinite(time) or time <= 0:
                raise ValueError("Training time must be finite and positive.")
        else:
            epochs = int(epochs)
            if epochs <= 0:
                raise ValueError("Epochs must be positive.")
        model_file = (str(Path(model_path).expanduser().resolve()) if model_path else
                      _build_model_filename("rtdetr" if str(architecture).lower().replace("-", "") == "rtdetr" else version, size))
        if model_path and not Path(model_file).is_file():
            raise FileNotFoundError(f"Ultralytics weights not found: {model_file}")

    import yaml
    if existing_mode:
        details = resolve_existing_dataset_yaml(existing_data_yaml)
        yaml_file = Path(details["yaml"])
        config = yaml.safe_load(yaml_file.read_text(encoding="utf-8-sig"))
        if class_names is not None:
            raise ValueError("Edit class names in your original dataset YAML, "
                             "not through training settings.")
        split_result = None
        print(f"Using existing dataset split: {yaml_file}")
        print(f"Validated YAML metadata: {details['classes']} classes, train and val defined")
        print("Split generation SKIPPED; existing dataset and split files are read-only.")
    else:
        split_result = autosplit_dataset(
            dataset_paths=dataset_paths, output_dir=output_dir,
            weights=weights, ignore_empty_images=ignore_empty_images,
            oversample=oversample, group_by_recording=group_by_recording,
        )
        if split_result is None:
            return None
        yaml_file = Path(split_result["yaml"])
        config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        if isinstance(class_names, str):
            class_names = [n.strip() for n in class_names.split(",")]
        if class_names is not None:
            class_names = [str(n).strip() for n in class_names]
            if not class_names or any(not n for n in class_names) or len(set(class_names)) != len(class_names):
                raise ValueError("Class names must be nonempty and unique.")
            if len(class_names) < len(config["names"]):
                raise ValueError(f"Detected {len(config['names'])} class IDs, but received "
                                 f"only {len(class_names)} names. Update autosplit_data.yaml.")
            config["names"] = {i: n for i, n in enumerate(class_names)}
            yaml_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                                 encoding="utf-8")
            print(f"Using {len(class_names)} user-specified class names.")

        if not train_after_split:
            print("Split lists created; training was disabled.")
            return {"split": split_result, "training": None}
        if split_result["counts"]["val"] <= 0:
            raise ValueError("No validation images after filtering. Training did not start. "
                             "Increase validation % or add more labeled images. "
                             f"The lists remain at {split_result['output_dir']}")

    names = config.get("names", {})
    extra_best_metrics = best_model_metric.validate_best_metrics(extra_best_metrics, names or None)
    if isinstance(names, (dict, list)) and names and all(
            str(n).startswith("class_") for n in (
                names.values() if isinstance(names, dict) else names)):
        print("WARNING: Class names are placeholders. Check the dataset YAML "
              "for the correct names/IDs.")

    # Reuse the existing CUDA/CPU handling and optional dependency installer.
    device = _normalize_device_choice(device)
    _ensure_gpu_pytorch(device, auto_install_cuda)
    _load_dependency("ultralytics", "ultralytics")
    from model_architecture import load_model, identify_architecture, normalize_architecture, training_arguments
    architecture = normalize_architecture(architecture) or identify_architecture(model_file)
    import torch
    selected_device = _select_training_device(device, torch)

    project_dir = (Path(project).expanduser().resolve() if project else
                   (yaml_file.parent if existing_mode else
                    Path(split_result["output_dir"])) / "training_runs")
    project_dir.mkdir(parents=True, exist_ok=True)
    auto_named = run_naming.is_auto(run_name)
    if auto_named:
        run_name = run_naming.unique_run_name(project_dir, _auto_run_name(
            model_file, imgsz, cls_weight, training_overrides, augmentation, oversample, names, architecture))
        print(f"Run name: {run_name} (model, image size and settings that differ from the defaults)",
              flush=True)
    kwargs = {
        "data": str(yaml_file), "imgsz": imgsz, "batch": batch,
        "device": selected_device, "project": str(project_dir),
        "name": str(run_name).strip() or "train", "cls": cls_weight,
        "cache": False if cache == "off" else cache, "workers": workers,
    }
    kwargs.update(augmentation)
    kwargs.update(training_overrides)
    # Explicit GUI setting wins; legacy jobs may still supply an advanced override.
    if patience is not None:
        kwargs["patience"] = patience
    if "patience" in kwargs:
        print(f"Early stopping patience: {kwargs['patience']} epochs (0 = disabled)", flush=True)
    if augmentation:
        print(f"Augmentation overrides: {augmentation}")
    if training_overrides:
        print(f"Hyperparameters / advanced training parameters: {training_overrides}")
    if time is not None:
        kwargs["time"] = time
    else:
        kwargs["epochs"] = epochs
    if existing_mode:
        print(f"Training {model_file} on existing train/val split (no resplitting)")
    else:
        print(f"Training {model_file} on {sum(split_result['counts'].values())} images")
    print(f"Architecture: {architecture or 'auto'}", flush=True)
    loss_label = "native RT-DETR losses" if architecture == "RT-DETR" else f"cls: {cls_weight:g}"
    print(f"Data: {yaml_file} | device: {selected_device} | image size: {imgsz} "
          f"| cache: {cache} | workers: {workers} | {loss_label} "
          f"| delete new disk cache: {cleanup_disk_cache and cache == 'disk'}")
    new_cache_files = set()
    manifest = cache_cleanup_manifest if cache == "disk" and cleanup_disk_cache else None
    if cache == "disk" and cleanup_disk_cache:
        all_caches = _disk_cache_candidates(yaml_file, config)
        new_cache_files = {path for path in all_caches if not path.exists()}
        print(f"Disk cache cleanup armed: {len(new_cache_files)} new-file candidates; "
              f"{len(all_caches) - len(new_cache_files)} existing .npy file(s) protected.",
              flush=True)
        if manifest is not None:
            _save_disk_cache_manifest(manifest, new_cache_files)
    try:
        training_model = load_model(model_file, architecture)
        if type(getattr(training_model, "model", None)).__name__ == "RTDETRDetectionModel":
            architecture = "RT-DETR"
        kwargs = training_arguments(kwargs, architecture)
        from training_log import PerClassResults, PER_CLASS_CSV
        per_class_results = PerClassResults(names if isinstance(names, (dict, list, tuple)) else None)
        extra_callbacks = per_class_results.callbacks()
        print(f"Per-class values of each epoch are written to <run folder>/{PER_CLASS_CSV}", flush=True)
        if extra_best_metrics:
            tracker = best_model_metric.ExtraBestCheckpoints(extra_best_metrics, names)
            extra_callbacks += tracker.callbacks()
            print("Extra best checkpoints (best.pt itself is unchanged): " + ", ".join(tracker.names), flush=True)
        trained = _train_with_compact_progress(training_model, kwargs, compact_progress,
                                               extra_callbacks=extra_callbacks)
        run_dir = getattr(getattr(training_model, "trainer", None), "save_dir", None)
        if run_dir is not None:
            from training_log import format_training_run_dir
            print(format_training_run_dir(str(run_dir)), flush=True)
            if auto_named:
                _named_best_copy(run_dir)
    finally:
        if cache == "disk" and cleanup_disk_cache:
            _remove_new_disk_cache(new_cache_files, manifest)
    print(f"Training finished. Results saved in: {project_dir}")
    return {"split": split_result, "training": trained, "dataset_yaml": str(yaml_file)}


if __name__ == "__main__":
    # Default: combined no-copy split + training GUI.
    # --autosplit: split-only GUI (same no-copy backend).
    args = sys.argv[1:]
    if not args:
        autosplit_and_train_model()
    elif args == ["--autosplit"]:
        autosplit_dataset()
    else:
        raise SystemExit("Usage: python DSL_TOOLS_with_CLS_weight_clean.py [--autosplit]")
