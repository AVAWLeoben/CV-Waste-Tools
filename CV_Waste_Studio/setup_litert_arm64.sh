#!/usr/bin/env bash
# CV Waste Studio - LiteRT export on Linux ARM64 (Jetson Thor / Orin)
#
# WHY: Ultralytics' LiteRT export uses Google's litert-torch, which needs the
# native package litert-converter. Google publishes litert-converter wheels
# only for Linux x86-64 and macOS, so Ultralytics refuses LiteRT on ARM64
# ("LiteRT export only supported on Linux x86 and macOS").
#
# WHAT THIS SCRIPT DOES (one time):
#   1. Builds the litert-converter wheel for aarch64 from the official LiteRT
#      source, with Google's own Docker build script (ci/build_converter_with_docker.sh).
#      Tag v2.4.1 gives litert-converter 0.6.0, the version litert-torch 0.11 needs.
#   2. Installs that wheel, litert-torch and ai-edge-litert into the Python
#      environment you name. The installed torch, torchvision, tensorrt,
#      onnxruntime and numpy versions are pinned, so the JetPack CUDA PyTorch
#      and TensorRT are NOT replaced.
#
# USAGE:
#   bash setup_litert_arm64.sh /home/admin/miniconda3/envs/SenSoRTC-Thor/bin/python3.12
#   Optional environment variables:
#     LITERT_TAG=v2.4.1                LiteRT source tag to build
#     LITERT_BUILD_DIR=~/litert_build  Where the source and wheel are kept
#     LITERT_WHEEL=/path/to/litert_converter-*.whl   Skip the build, install this wheel
#
# NEEDS: aarch64 Linux, git, Docker (your user in the 'docker' group, or run
# with sudo), about 30 GB free disk, and network. The build takes about 1-3 h.
set -euo pipefail

PY="${1:-}"
LITERT_TAG="${LITERT_TAG:-v2.4.1}"
LITERT_BUILD_DIR="${LITERT_BUILD_DIR:-$HOME/litert_build}"
LITERT_TORCH_SPEC="${LITERT_TORCH_SPEC:-litert-torch>=0.11.0,<0.12}"
AI_EDGE_LITERT_SPEC="${AI_EDGE_LITERT_SPEC:-ai-edge-litert[model-utils]==2.4.1}"

die() { echo "ERROR: $*" >&2; exit 1; }

[ -n "$PY" ] || die "Give the Python of the export environment, e.g. ~/miniconda3/envs/SenSoRTC-Thor/bin/python3.12"
[ -x "$PY" ] || die "Not an executable Python: $PY"
ARCH="$(uname -m)"
[ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ] || die "This script is for Linux ARM64. This machine is $ARCH; on x86-64 use setup_yolo_export.sh."
[ "$(uname -s)" = "Linux" ] || die "Linux is required."

PYVER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PYVER" in
  3.10|3.11|3.12|3.13) ;;
  *) die "Python $PYVER is not supported by litert-converter (3.10 to 3.13)." ;;
esac
echo "Export Python: $PY (Python $PYVER)"

# Already installed?
if "$PY" -c 'import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ("litert_converter","litert_torch","ai_edge_litert")) else 1)'; then
  echo "litert-converter, litert-torch and ai-edge-litert are already installed. Checking the converter loads..."
  "$PY" -c 'import litert_converter, litert_torch; print("OK: litert_torch", getattr(litert_torch, "__version__", "?"))'
  echo "Nothing to do. In Studio, click Recheck environment."
  exit 0
fi

WHEEL="${LITERT_WHEEL:-}"
if [ -z "$WHEEL" ]; then
  command -v git >/dev/null || die "git is missing (sudo apt install git)."
  command -v docker >/dev/null || die "Docker is missing. JetPack includes it; else install docker.io."
  docker info >/dev/null 2>&1 || die "Docker is not usable by this user. Add yourself to the 'docker' group (sudo usermod -aG docker \$USER, then log in again), or run this script with sudo."
  SRC="$LITERT_BUILD_DIR/LiteRT-$LITERT_TAG"
  mkdir -p "$LITERT_BUILD_DIR"
  if [ ! -d "$SRC/.git" ]; then
    echo "Cloning LiteRT $LITERT_TAG ..."
    git clone --depth 1 --branch "$LITERT_TAG" https://github.com/google-ai-edge/LiteRT.git "$SRC"
  fi
  PYTAG="cp${PYVER/./}"
  if ! ls "$SRC"/dist/litert_converter-*-"$PYTAG"-*aarch64*.whl >/dev/null 2>&1; then
    echo "Building litert-converter for aarch64 / Python $PYVER (this takes 1-3 hours)..."
    ( cd "$SRC" && DOCKER_PYTHON_VERSION="$PYVER" bash ci/build_converter_with_docker.sh )
  fi
  WHEEL="$(ls -t "$SRC"/dist/litert_converter-*-"$PYTAG"-*aarch64*.whl 2>/dev/null | head -n 1 || true)"
  [ -n "$WHEEL" ] || die "The build finished without an aarch64 wheel in $SRC/dist. See the build output above."
fi
[ -f "$WHEEL" ] || die "Wheel not found: $WHEEL"
echo "Converter wheel: $WHEEL"

# Pin what is installed now, so pip cannot replace the Jetson CUDA builds.
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
"$PY" - "$CONSTRAINTS" <<'PYEOF'
import sys
from importlib import metadata
keep = ("torch", "torchvision", "torchaudio", "tensorrt", "tensorrt-cu12", "tensorrt-cu13",
        "onnxruntime", "onnxruntime-gpu", "numpy", "ultralytics", "opencv-python")
lines = []
for name in keep:
    try:
        lines.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print("Pinned:", ", ".join(lines) or "(none)")
PYEOF

"$PY" -m pip install -c "$CONSTRAINTS" "$WHEEL"
"$PY" -m pip install -c "$CONSTRAINTS" "$AI_EDGE_LITERT_SPEC" "$LITERT_TORCH_SPEC"

echo "Checking the installation..."
"$PY" - <<'PYEOF'
import torch, litert_converter, litert_torch, ai_edge_litert
print("torch", torch.__version__, "CUDA available:", torch.cuda.is_available())
print("litert_torch", getattr(litert_torch, "__version__", "?"))
PYEOF
echo
echo "Done. In CV Waste Studio > 07 Model Export, click 'Recheck environment'."
echo "LiteRT should show '✓ Ready · ARM64 converter'."
