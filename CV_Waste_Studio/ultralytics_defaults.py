"""Default training values of the installed Ultralytics package.

The settings windows show these values in their fields, so that no number
field is blank. The values come from the installed
``ultralytics/cfg/default.yaml``. The file is read as text: the package is not
imported, so torch does not load when a window opens. When Ultralytics or
PyYAML is not installed, the built-in values that the caller gives are used.
"""
import functools
import importlib.util
import math
from pathlib import Path


@functools.lru_cache(maxsize=1)
def installed_defaults():
    """Return default.yaml of the installed Ultralytics as a dict ({} if not found)."""
    try:
        spec = importlib.util.find_spec("ultralytics")
        if spec is None or not spec.origin:
            return {}
        path = Path(spec.origin).parent / "cfg" / "default.yaml"
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def default(key, fallback):
    """Installed default for key, or fallback when it is missing or of a different type.

    A number default must be a number (not a boolean); this keeps a damaged
    default.yaml from putting text in a number field.
    """
    value = installed_defaults().get(key)
    if isinstance(fallback, bool):
        return value if isinstance(value, bool) else fallback
    if isinstance(fallback, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return fallback
        if not math.isfinite(float(value)):
            return fallback
        return int(value) if isinstance(fallback, int) and float(value).is_integer() else float(value)
    return fallback if value is None else value


def defaults(fallbacks):
    """default() for each key of a dict of built-in fallback values."""
    return {key: default(key, value) for key, value in fallbacks.items()}


def same_number(value, reference):
    """True when two numbers are equal within float rounding."""
    try:
        return math.isclose(float(value), float(reference), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return False


def number_text(value):
    """Text for a number field: 0.015, 10, 0.5 (no '10.0', no '1e-05' for small values)."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        if value.is_integer():
            return str(int(value))
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        return "0" if text in ("", "-0") else text
    return str(value)
