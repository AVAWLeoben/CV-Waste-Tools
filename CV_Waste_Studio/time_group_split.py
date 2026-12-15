"""Train/val/test split by recording time, so near-identical frames never end up on both sides.

SensoRTC names its frames with the recording date and time, e.g.
    aufnahme_20260812_152811_930.jpg  /  async_aufnahme_20261211_112354_253.jpg
          (YYYYMMDD_HHMMSS_milliseconds)

Two ways to group frames (sorted by that time):
  * "block": consecutive time blocks of N seconds (default 5 s). With the belt at
    >= 1 m/s and a ~1 m view, frames more than ~1 s apart show different objects,
    so blocks from one run may go to different splits.
  * "day":   one group per calendar day.
Whole groups are assigned so that image counts AND boxes per class follow the
requested percentages as closely as the group sizes allow. Finally a guard gap
(default 1 s) removes frames that are closer than that to a frame of another
split (removed from train first, so val keeps its frames). Images without a
timestamp are assigned one by one.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import random
import re

TIMESTAMP = re.compile(r"(?<!\d)(\d{8})[_-]?(\d{6})(?:[_.-](\d{1,6}))?(?!\d)")
SPLITS = ("train", "val", "test")
MODES = ("block", "day")
DEFAULTS = {"mode": "block", "block_seconds": 5.0, "guard_seconds": 1.0}
KEEP_PRIORITY = {"val": 3, "test": 2, "train": 1}  # who keeps a frame inside the guard gap


def frame_time(path):
    """Recording time from a file name, or None."""
    for match in TIMESTAMP.finditer(Path(path).stem):
        try:
            stamp = datetime.strptime(match[1] + match[2], "%Y%m%d%H%M%S")
        except ValueError:
            continue
        fraction = match[3] or ""
        if fraction:
            stamp += timedelta(microseconds=int(fraction.ljust(6, "0")[:6]))
        return stamp
    return None


def _number(value, label, low, high, allow_zero=False):
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        raise ValueError(f"{label}: enter a number.") from None
    if not ((low <= number if allow_zero else low < number) and number <= high):
        raise ValueError(f"{label}: use a value from {low:g} to {high:g}.")
    return number


def validate_settings(settings):
    """None (off) or a complete settings dict. Accepts a bare number as block seconds."""
    if settings is None or settings is False:
        return None
    if not isinstance(settings, dict):
        settings = {"mode": "block", "block_seconds": settings}
    result = {**DEFAULTS, **{k: v for k, v in settings.items() if v not in (None, "")}}
    unknown = set(result) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown recording-split setting: {', '.join(sorted(unknown))}")
    if result["mode"] not in MODES:
        raise ValueError("Recording split mode must be 'block' or 'day'.")
    result["block_seconds"] = _number(result["block_seconds"], "Time block (seconds)", 0, 3600)
    result["guard_seconds"] = _number(result["guard_seconds"], "Guard gap (seconds)", 0, 600, allow_zero=True)
    return result


def group_by_time(images, settings):
    """Return (groups, untimed_count, stamps). Untimed images are single-image groups."""
    settings = validate_settings(settings)
    stamps, groups, timed = {}, [], []
    for image in images:
        stamp = frame_time(image)
        if stamp is None:
            groups.append([image])
        else:
            stamps[image] = stamp
            timed.append((stamp, str(image), image))
    untimed = len(groups)
    timed.sort(key=lambda item: (item[0], item[1]))
    block = timedelta(seconds=settings["block_seconds"])
    current, start, previous = [], None, None
    for stamp, _key, image in timed:
        if current:
            new = (stamp - start >= block) if settings["mode"] == "block" else stamp.date() != start.date()
            if new:
                groups.append(current)
                current, start = [], None
        if start is None:
            start = stamp
        current.append(image)
        previous = stamp
    if current:
        groups.append(current)
    return groups, untimed, stamps


def assign_groups(groups, weights, class_counts, seed=0):
    """Assign whole groups to splits; returns {split: [images]}.

    Greedy: biggest groups first, each to the split furthest below its share of
    images and of boxes per class.
    """
    weights = [float(w) for w in weights]
    weights = [w / sum(weights) for w in weights]
    vectors = []
    for group in groups:
        boxes = Counter()
        for image in group:
            boxes.update(class_counts(image))
        vectors.append(boxes)
    totals = sum(vectors, Counter())
    n_images = sum(len(g) for g in groups) or 1
    classes = sorted(totals)
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: len(groups[i]), reverse=True)
    result = {split: [] for split in SPLITS}
    have_images = [0, 0, 0]
    have_boxes = [Counter(), Counter(), Counter()]
    image_weight = max(1, len(classes))  # images count as much as all classes together
    for i in order:
        group, boxes = groups[i], vectors[i]
        best, best_score = 0, None
        for s, share in enumerate(weights):
            if share <= 0:
                continue
            score = image_weight * (len(group) / n_images) * (share * n_images - have_images[s]) / n_images
            for c in classes:
                if boxes[c]:
                    score += (boxes[c] / totals[c]) * (share * totals[c] - have_boxes[s][c]) / totals[c]
            if best_score is None or score > best_score:
                best, best_score = s, score
        result[SPLITS[best]].extend(group)
        have_images[best] += len(group)
        have_boxes[best].update(boxes)
    return result


def apply_guard(combined, stamps, guard_seconds):
    """Drop frames closer than guard_seconds to a frame of another split. Returns dropped images."""
    if guard_seconds <= 0:
        return []
    owner = {image: split for split, members in combined.items() for image in members if image in stamps}
    timeline = sorted(owner, key=lambda image: (stamps[image], str(image)))
    guard = timedelta(seconds=guard_seconds)
    drop = set()
    for i, image in enumerate(timeline):
        mine = KEEP_PRIORITY[owner[image]]
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(timeline) and abs(stamps[timeline[j]] - stamps[image]) < guard:
                other = owner[timeline[j]]
                if other != owner[image] and KEEP_PRIORITY[other] > mine:
                    drop.add(image)
                    break
                j += step
            if image in drop:
                break
    for split in combined:
        combined[split] = [image for image in combined[split] if image not in drop]
    return [image for image in timeline if image in drop]


def split_by_recording(images, weights, class_counts, settings, seed=0):
    """Return (combined {split: [images]}, report)."""
    settings = validate_settings(settings)
    groups, untimed, stamps = group_by_time(list(images), settings)
    combined = assign_groups(groups, weights, class_counts, seed)
    owner = {image: split for split, members in combined.items() for image in members}
    groups_per_split = Counter(owner[g[0]] for g in groups if g)
    dropped = apply_guard(combined, stamps, settings["guard_seconds"])
    report = {"settings": settings, "groups": len(groups) - untimed, "untimed_images": untimed,
              "largest_group": max((len(g) for g in groups), default=0),
              "groups_per_split": groups_per_split, "guard_dropped": len(dropped),
              "boxes": {split: sum((class_counts(i) for i in members), Counter())
                        for split, members in combined.items()}}
    return combined, report


def report_lines(report, combined, names=None):
    names = names or {}
    settings = report["settings"]
    label = lambda c: f"{names[c]}" if c in names else str(c)
    how = (f"{settings['block_seconds']:g} s time blocks" if settings["mode"] == "block"
           else "one group per day")
    lines = [f"Split by recording time: {report['groups']} groups ({how}, largest {report['largest_group']} "
             "images)" + (f"; {report['untimed_images']} images without a timestamp were split one by one"
                          if report["untimed_images"] else "") + "."]
    if settings["guard_seconds"] > 0:
        lines.append(f"Guard gap {settings['guard_seconds']:g} s: {report['guard_dropped']} frame(s) closer than "
                     "that to another split were left out (train gives them up first).")
    for split in SPLITS:
        if not combined[split]:
            continue
        boxes = report["boxes"][split]
        per_class = ", ".join(f"{label(c)}: {n}" for c, n in sorted(boxes.items()))
        lines.append(f"  {split}: {len(combined[split])} images from {report['groups_per_split'][split]} "
                     f"group(s); boxes {per_class or 'none'}")
    return lines
