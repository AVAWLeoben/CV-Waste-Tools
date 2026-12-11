"""Architecture routing for native Ultralytics detection APIs.

Inspect checkpoint pickle *opcodes*, not execute pickle, in the GUI. Export
metadata is a hint, not an inference implementation. Workers load trusted
weights through Ultralytics as before.
"""
from pathlib import Path
import json
import pickletools
import re
import zipfile

YOLO = 'YOLO'
RTDETR = 'RT-DETR'
RTDETR_WEIGHTS = ('rtdetr-l.pt', 'rtdetr-x.pt')
RTDETR_UNUSED_TRAIN = frozenset(('box', 'cls', 'dfl', 'rect', 'multi_scale'))


def normalize_architecture(value):
    if value is None or value == '':
        return None
    key = str(value).strip().lower().replace('-', '')
    if key == 'yolo':
        return YOLO
    if key == 'rtdetr':
        return RTDETR
    raise ValueError('Model type must be YOLO or RT-DETR.')


def _text_architecture(text):
    text = str(text).lower()
    if re.search(r'rt[-_ ]?detr', text):
        return RTDETR
    if re.search(r'\byolo(?:v?\d+|\b)', text):
        return YOLO
    return None


def _metadata_architecture(metadata):
    if not isinstance(metadata, dict):
        return None
    head = str(metadata.get('head', ''))
    if 'RTDETR' in head.upper(): return RTDETR
    if head in ('Detect', 'v10Detect', 'WorldDetect', 'YOLOEDetect', 'Segment', 'Pose', 'OBB', 'Classify'): return YOLO
    for key in ('architecture', 'model_type', 'model', 'description'):
        found = _text_architecture(metadata.get(key, ''))
        if found:
            return found
    return None


def identify_architecture(model):
    """Return a family or None. Never deserialize arbitrary Python objects."""
    path = Path(str(model).strip().strip('"')).expanduser()
    suffix = path.suffix.lower()
    if path.is_file():
        try:
            if suffix == '.pt' and zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    member = next((x for x in archive.infolist() if x.filename.endswith('/data.pkl')), None)
                    if member and member.file_size <= 32 * 1024 * 1024:
                        tokens = [str(arg) for op, arg, _ in pickletools.genops(archive.read(member))
                                  if op.name in ('GLOBAL', 'SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE')]
                        if any('RTDETRDetectionModel' in t or 'RTDETRDecoder' in t for t in tokens):
                            return RTDETR
                        if any(re.search(r'\b(?:DetectionModel|SegmentationModel|PoseModel|OBBModel|ClassificationModel|WorldModel|YOLOEModel)\b', t) for t in tokens):
                            return YOLO
            elif suffix == '.engine':
                with path.open('rb') as stream:
                    length = int.from_bytes(stream.read(4), 'little')
                    if 0 < length <= 1024 * 1024:
                        found = _metadata_architecture(json.loads(stream.read(length)))
                        if found: return found
            elif suffix == '.onnx':
                try:
                    import onnx
                    graph = onnx.load(str(path), load_external_data=False)
                    found = _metadata_architecture({x.key: x.value for x in graph.metadata_props})
                    if found: return found
                except Exception:
                    # Optional ONNX parser may reject a malformed/unsupported graph.
                    pass
            elif suffix in ('.torchscript', '.tflite') and zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    for entry in archive.infolist():
                        if entry.file_size < 1024 * 1024 and ('metadata' in entry.filename or entry.filename.endswith('config.txt')):
                            try:
                                found = _metadata_architecture(json.loads(archive.read(entry)))
                                if found: return found
                            except (ValueError, UnicodeError):
                                pass
        except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile):
            pass
        # Existing Studio export summary is optional and is never user-managed.
        if suffix != '.pt':
            try:
                summary = json.loads((path.parent / 'export_summary.json').read_text(encoding='utf-8'))
                if Path(summary.get('exported_model', '')).name == path.name:
                    found = normalize_architecture(summary.get('settings', {}).get('architecture'))
                    if found: return found
                    found = _text_architecture(Path(summary.get('source_model', '')).stem)
                    if found: return found
            except (OSError, ValueError, TypeError):
                pass
    # Only use recognisable model basenames; never infer from directory names.
    return _text_architecture(path.stem)


_INT_OPS = frozenset(('BININT', 'BININT1', 'BININT2', 'INT', 'LONG', 'LONG1'))
_MEMO_PUT = frozenset(('BINPUT', 'LONG_BINPUT', 'PUT', 'MEMOIZE'))
_MEMO_GET = frozenset(('BINGET', 'LONG_BINGET', 'GET'))
_STRING_OPS = frozenset(('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'BINUNICODE8'))


def _imgsz_value(ops, start):
    """Read an int or a short list/tuple of ints that follows an 'imgsz' key."""
    values = []
    for name, arg in ops[start:start + 12]:
        if name in _MEMO_PUT or (not values and name in ('EMPTY_LIST', 'MARK')):
            continue
        if name in _INT_OPS and isinstance(arg, int):
            values.append(arg)
            continue
        break
    if len(values) == 1 and 32 <= values[0] <= 8192:
        return values[0]
    if len(values) == 2 and all(32 <= v <= 8192 for v in values):
        return tuple(values)
    return None


def checkpoint_imgsz(model):
    """Return the training image size stored in an Ultralytics .pt checkpoint.

    Reads the 'imgsz' entry of the checkpoint's training arguments from the
    pickle opcodes, without executing the pickle. Returns None if not found.
    """
    path = Path(str(model).strip().strip('"')).expanduser()
    if path.suffix.lower() != '.pt' or not path.is_file():
        return None
    try:
        if not zipfile.is_zipfile(path):
            return None
        with zipfile.ZipFile(path) as archive:
            member = next((x for x in archive.infolist() if x.filename.endswith('/data.pkl')), None)
            if member is None or member.file_size > 32 * 1024 * 1024:
                return None
            ops = [(op.name, arg) for op, arg, _ in pickletools.genops(archive.read(member))]
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile):
        return None
    memo, next_index, last = {}, 0, None
    found, in_train_args = [], False
    for i, (name, arg) in enumerate(ops):
        if name in _STRING_OPS:
            last = arg
            in_train_args = in_train_args or arg == 'train_args'
            if arg == 'imgsz':
                found.append((in_train_args, _imgsz_value(ops, i + 1)))
        elif name in _MEMO_PUT:
            index = next_index if name == 'MEMOIZE' else int(arg)
            memo[index] = last
            next_index = max(next_index, index + 1) if name != 'MEMOIZE' else next_index + 1
        elif name in _MEMO_GET:
            last = memo.get(int(arg))
            in_train_args = in_train_args or last == 'train_args'
            if last == 'imgsz':
                found.append((in_train_args, _imgsz_value(ops, i + 1)))
        else:
            last = None
    # Ultralytics rebuilds model.args from the checkpoint's train_args when it
    # loads a .pt, so export/predict use that value. Fall back to any imgsz.
    preferred = [value for after, value in found if after and value is not None]
    others = [value for _, value in found if value is not None]
    return (preferred or others or [None])[0]


def _square(size):
    return size[0] if isinstance(size, (list, tuple)) and len(size) == 2 and size[0] == size[1] else size


def _parse_size(value):
    numbers = [int(x) for x in re.findall(r'\d+', str(value))]
    if len(numbers) in (1, 2) and all(32 <= n <= 8192 for n in numbers):
        return _square(numbers[0] if len(numbers) == 1 else tuple(numbers))
    return None


def model_imgsz(model):
    """Training/export image size of a .pt or .onnx model, or None if unknown.

    .pt: the checkpoint's training size. .onnx: the 'imgsz' metadata that
    Ultralytics writes on export (needs the optional onnx package), else the
    Studio export_summary.json next to the file.
    """
    path = Path(str(model).strip().strip('"')).expanduser()
    suffix = path.suffix.lower()
    if suffix == '.pt':
        size = checkpoint_imgsz(path)
        return _square(size) if size is not None else None
    if suffix != '.onnx' or not path.is_file():
        return None
    try:
        import onnx
        graph = onnx.load(str(path), load_external_data=False)
        props = {x.key: x.value for x in graph.metadata_props}
        if props.get('imgsz'):
            found = _parse_size(props['imgsz'])
            if found is not None:
                return found
    except Exception:
        # The onnx package is optional; fall back to the Studio export summary.
        pass
    try:
        summary = json.loads((path.parent / 'export_summary.json').read_text(encoding='utf-8'))
        if Path(summary.get('exported_model', '')).name == path.name:
            return _parse_size(summary.get('settings', {}).get('imgsz'))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def choose_architecture(model, parent=None):
    found = identify_architecture(model)
    if found:
        return found
    from tkinter import messagebox
    answer = messagebox.askyesnocancel('Model architecture',
        'Studio could not identify this model automatically.\n\n'
        'Is this an RT-DETR model?\nYes = RT-DETR   ·   No = YOLO   ·   Cancel = abort', parent=parent)
    if answer is None:
        raise ValueError('Model architecture selection cancelled.')
    return RTDETR if answer else YOLO


def load_model(model, architecture=None):
    """Native factory. Explicit fallback is supplied by the UI when needed."""
    family = normalize_architecture(architecture) or identify_architecture(model)
    if family == RTDETR:
        import os
        os.environ['YOLO_AUTOINSTALL'] = 'False'
    import ultralytics
    if family == RTDETR:
        factory = getattr(ultralytics, 'RTDETR', None)
        if factory is None:
            raise RuntimeError('The selected Ultralytics environment does not provide RTDETR. Select a compatible environment; Studio will not upgrade it automatically.')
        try:
            return factory(str(model))
        except (NotImplementedError, AssertionError) as exc:
            if Path(model).suffix.lower() != '.pt':
                raise RuntimeError('This Ultralytics release cannot load exported RT-DETR models natively. Choose a compatible runtime; Studio will not upgrade it automatically.') from exc
            raise
    instance = ultralytics.YOLO(str(model))
    # Older checkpoints may not be ZIP archives. Inspect the native loaded model.
    if family is None and type(getattr(instance, 'model', None)).__name__ == 'RTDETRDetectionModel':
        return ultralytics.RTDETR(str(model))
    return instance


def training_arguments(kwargs, architecture):
    result = dict(kwargs)
    if architecture == RTDETR:
        for key in RTDETR_UNUSED_TRAIN:
            result.pop(key, None)
        result.setdefault('amp', False)
        result.setdefault('deterministic', False)
    return result


def inference_arguments(kwargs, architecture):
    result = dict(kwargs)
    if architecture == RTDETR:
        for key in ('iou', 'agnostic_nms'):
            result.pop(key, None)
    return result
