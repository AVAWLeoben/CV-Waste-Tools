"""Read-only YOLO label discovery and backed-up class-ID replacement."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from datetime import datetime

_ID = re.compile(rb'[0-9]+\Z')
_ROW = re.compile(rb'^([ \t]*)([0-9]+)(?=[ \t])')
_BACKUPS = '.cv_waste_class_backups'


def class_id(value):
    value = str(value).strip()
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError('Class IDs must be nonnegative integers.')
    return int(value)


def parse(data):
    """Preserve every byte except the first token of selected annotation rows."""
    bom = b'\xef\xbb\xbf' if data.startswith(b'\xef\xbb\xbf') else b''
    rows = data[len(bom):].splitlines(keepends=True)
    counts = Counter()
    for row in rows:
        tokens = row.split()
        if not tokens:
            continue
        if len(tokens) < 5 or not _ID.fullmatch(tokens[0]) or not _ROW.match(row):
            raise ValueError('Not a YOLO annotation row')
        try:
            valid = all(math.isfinite(float(t)) for t in tokens[1:])
        except (ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError('Invalid annotation coordinates')
        counts[int(tokens[0])] += 1
    return bom, rows, counts


@dataclass
class Scan:
    folder: Path
    recursive: bool
    files: dict
    skipped: dict

    @property
    def counts(self):
        result = Counter()
        for _, counts in self.files.values():
            result.update(counts)
        return result

    def affected(self, source):
        return sum(source in c for _, c in self.files.values()), self.counts[source]


def candidates(folder, recursive):
    for root, dirs, names in os.walk(folder, followlinks=False):
        root = Path(root)
        dirs[:] = sorted(d for d in dirs if d != _BACKUPS and not (root/d).is_symlink()) if recursive else []
        for name in sorted(names):
            p = root/name
            if p.suffix.lower() == '.txt' and not p.is_symlink() and p.is_file():
                yield p


def scan(folder, recursive=False):
    if not str(folder).strip():
        raise ValueError('Select a label folder first.')
    folder = Path(folder).expanduser().resolve(strict=True)
    if not folder.is_dir() or folder == folder.parent:
        raise ValueError('Select a label folder, not a filesystem root.')
    files, skipped = {}, {}
    for p in candidates(folder, recursive):
        rel = p.relative_to(folder)
        data = p.read_bytes()
        try:
            _, _, counts = parse(data)
        except ValueError as exc:
            skipped[rel] = str(exc)
            continue
        files[rel] = (hashlib.sha256(data).digest(), counts)
    return Scan(folder, recursive, files, skipped)


def atomic_write(path, data):
    fd, name = tempfile.mkstemp(prefix='.class-replace-', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def replace(plan, source, target):
    source, target = class_id(source), class_id(target)
    if source == target or source not in plan.counts:
        raise ValueError('Choose an existing source class and a different target class.')
    current = scan(plan.folder, plan.recursive)
    if current.files != plan.files or current.skipped != plan.skipped:
        raise ValueError('Label files changed since the scan. Scan again before replacing.')
    affected = [(rel, digest) for rel, (digest, counts) in plan.files.items() if source in counts]
    backup_parent = plan.folder / _BACKUPS
    if backup_parent.is_symlink():
        raise ValueError('Backup directory must not be a symbolic link.')
    backup_parent.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=backup_parent))
    changed = []
    try:
        # Back up all affected files before modifying any original.
        for rel, digest in affected:
            path = plan.folder / rel
            if path.resolve() != path or path.is_symlink():
                raise ValueError(f'Unsafe label path: {rel}')
            data = path.read_bytes()
            if hashlib.sha256(data).digest() != digest:
                raise ValueError(f'Label changed since scan: {rel}')
            dest = backup / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        for rel, digest in affected:
            path = plan.folder / rel
            data = (backup / rel).read_bytes()
            if path.resolve() != path or hashlib.sha256(path.read_bytes()).digest() != digest:
                raise ValueError(f'Label changed during replacement: {rel}')
            bom, rows, _ = parse(data)
            def remap(row):
                m = _ROW.match(row)
                if m and int(m.group(2)) == source:
                    return row[:m.start(2)] + str(target).encode('ascii') + row[m.end(2):]
                return row
            atomic_write(path, bom + b''.join(map(remap, rows)))
            changed.append(rel)
    except Exception as exc:
        failed = []
        for rel in reversed(changed):
            try:
                atomic_write(plan.folder / rel, (backup / rel).read_bytes())
            except OSError:
                failed.append(str(rel))
        raise RuntimeError(f'Replacement failed: {exc}. Backup: {backup}. '
                           + (f'Manual restoration required: {", ".join(failed)}' if failed else 'Completed edits rolled back.')) from exc
    return len(changed), plan.counts[source], backup
