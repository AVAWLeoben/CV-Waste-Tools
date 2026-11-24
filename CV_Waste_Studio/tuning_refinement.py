"""Read a previous HPT result and propose an editable follow-up search.

A best_hyperparameters.yaml is a seed for a NEW experiment, not a tuner
checkpoint.  Genuine continuation is handled separately using the full run
folder and the original settings/optimizer state.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from hyperparameter_tuning import (RANGES, PROBABILITY_PARAMETERS, UNIT_INTERVAL_PARAMETERS,
                                   MOMENTUM_PARAMETERS, INTEGER_PARAMETERS,
                                   valid_parameter_value, validate_search_interval,
                                   best_trial, read_trials)

LOG_PARAMETERS = frozenset(('lr0', 'weight_decay'))


def saved_settings(folder):
    """Return Studio's original run configuration, when available."""
    folder = Path(folder)
    for path in (folder.parent / (folder.name + '.studio_tuning_settings.json'),
                 folder / 'studio_tuning_settings.json'):
        if path.is_file():
            try:
                content = json.loads(path.read_text(encoding='utf-8'))
                if isinstance(content, dict):
                    return content
            except (OSError, ValueError):
                pass
    return None


def ray_has_state(folder):
    """Fast disk-state check; actual Ray Tuner.can_restore is checked in worker."""
    folder = Path(folder)
    return (folder / 'tuner.pkl').is_file() and bool(list(folder.glob('experiment_state*.json')))


def load_tuning_source(path):
    """Read a saved tuning folder or a YAML, returning supported numeric values.

    No untrusted model/data/output locations are imported from arbitrary YAMLs.
    """
    import yaml

    path = Path(path).expanduser().resolve()
    if path.is_dir():
        folder = path
        yaml_path = folder / 'best_hyperparameters.yaml'
    elif path.is_file() and path.suffix.lower() in ('.yaml', '.yml'):
        yaml_path = path
        folder = path.parent if path.name == 'best_hyperparameters.yaml' else None
    else:
        raise ValueError('Choose a saved HPT folder or a best_hyperparameters.yaml file.')
    config = saved_settings(folder) if folder else None
    source_space = (config or {}).get('space')
    if not isinstance(source_space, dict):
        source_space = {}
    winner = None
    values = {}
    if yaml_path.is_file():
        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding='utf-8-sig'))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f'Unable to read best YAML: {exc}') from exc
        if not isinstance(raw, dict):
            raise ValueError('Best hyperparameters YAML must contain a parameter mapping.')
        if isinstance(raw.get('hyperparameters'), dict):
            raw = raw['hyperparameters']
        values = raw
    elif folder:
        winner = best_trial(read_trials(folder))
        if winner is None:
            try:
                from ray_tune_support import read_ray_trials
                winner = best_trial(read_ray_trials(folder))
            except (OSError, ValueError):
                pass
        if winner:
            values = winner['hyperparameters']
        else:
            raise ValueError('No best YAML or successful native/Ray tuning records in this folder.')
    else:
        raise ValueError('Best hyperparameters YAML is missing.')
    numeric = {}
    for key, value in values.items():
        if key not in RANGES or isinstance(value, bool):
            continue
        try:
            center = float(value)
        except (TypeError, ValueError):
            continue
        if valid_parameter_value(key, center):
            numeric[key] = center
    if not numeric:
        raise ValueError('No supported numeric hyperparameters with valid values.')
    return {'hyperparameters': numeric, 'source': str(path), 'folder': folder,
            'settings': config, 'previous_space': source_space,
            'winner': winner, 'engine': (config or {}).get('engine')}


def propose_refinement(values, previous_space=None, width=0.20, threshold=0.07):
    """Propose a follow-up space, retaining meaningful user-defined ranges.

    The suggested starting intervals are used for defaults, but are NOT hard
    caps. A search which found cls=8 must be refinable beyond cls=4.
    """
    if not 0 < width <= 2:
        raise ValueError('Search width must be greater than 0 and at most 200%.')
    if not 0 <= threshold <= 0.5:
        raise ValueError('Boundary threshold must lie between 0 and 0.5.')
    previous_space = previous_space or {}
    proposals = {}
    for key, center in values.items():
        if key not in RANGES or not valid_parameter_value(key, center):
            continue
        center = float(center)
        preset_lo, preset_hi = RANGES[key]
        saved_bounds = previous_space.get(key)
        try:
            old_lo, old_hi = validate_search_interval(key, saved_bounds[0], saved_bounds[1])
        except (TypeError, ValueError, IndexError, KeyError):
            if preset_lo <= center <= preset_hi:
                old_lo, old_hi = preset_lo, preset_hi
            else:
                radius = max(abs(center)*width, (preset_hi-preset_lo)*.012)
                old_lo, old_hi = max(0., center-radius), center+radius
                if key == 'lr0':
                    old_lo = max(1e-12, old_lo)
        # Keep historical narrowing within recommended bounds only if the
        # entire old search and winner were themselves inside that preset.
        use_preset_limits = (preset_lo <= center <= preset_hi and
                             preset_lo <= old_lo < old_hi <= preset_hi)
        fraction = (center-old_lo)/(old_hi-old_lo)
        at_min, at_max = fraction <= threshold, fraction >= 1-threshold
        if key in LOG_PARAMETERS and center > 0:
            lo, hi = center/(1+width), center*(1+width)
        else:
            radius = max(abs(center)*width, (preset_hi-preset_lo)*.012)
            lo, hi = center-radius, center+radius
        if at_min and old_lo > (preset_lo if use_preset_limits else 0):
            lo = min(lo, old_lo-(old_hi-old_lo)*.15)
        if at_max:
            hi = max(hi, old_hi+(old_hi-old_lo)*.15) if not use_preset_limits or old_hi < preset_hi else hi
        lo = max(preset_lo if use_preset_limits else (1e-12 if key == 'lr0' else 0.), lo)
        if use_preset_limits:
            hi = min(preset_hi, hi)
        if key in UNIT_INTERVAL_PARAMETERS:
            hi = min(hi, 1.)
        if key in MOMENTUM_PARAMETERS:
            hi = min(hi, .999999)
        if key in INTEGER_PARAMETERS:
            lo, hi = float(math.floor(lo)), float(math.ceil(hi))
            if lo == hi:
                hi += 1
        if lo >= hi:
            continue
        try:
            validate_search_interval(key, lo, hi)
        except ValueError:
            continue
        flag = ('Near lower bound' if at_min else 'Near upper bound' if at_max else '')
        if flag and use_preset_limits and (center <= preset_lo or center >= preset_hi):
            flag += ' (preset edge)'
        proposals[key] = {'center': center, 'min': lo, 'max': hi,
                          'warning': flag, 'previous': (old_lo, old_hi)}
    return proposals


def source_resume_status(folder):
    """Return a safe, user-facing resume capability assessment."""
    folder = Path(folder).expanduser().resolve()
    original = saved_settings(folder)
    if not original:
        return False, 'The original Studio settings JSON is missing. Import the best YAML to start a new search.'
    if original.get('engine') == 'ray':
        if not ray_has_state(folder):
            return False, 'Ray Tuner state is missing. A best YAML cannot restore Ray history.'
        return True, 'Ray can restore unfinished trials from its saved state, subject to a runtime compatibility check.'
    if (folder / 'tune_results.ndjson').is_file():
        return True, 'Native tuning history is available for continuation.'
    return False, 'Native tune_results.ndjson is missing; use a new refinement search.'
