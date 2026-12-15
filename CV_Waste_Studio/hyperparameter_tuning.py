"""Native Ultralytics tuner integration and safe, dependency-light results reader.

No search algorithm or custom training loop lives here: only validation, launch
arguments, and parsing Ultralytics' own tune_results.ndjson output.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from model_architecture import identify_architecture, normalize_architecture, RTDETR, RTDETR_UNUSED_TRAIN, load_model, training_arguments
import ultralytics_defaults

# Ultralytics default of close_mosaic (installed default.yaml, else 10). The
# HPT window shows it in the "Close mosaic" field.
CLOSE_MOSAIC_DEFAULT = ultralytics_defaults.default('close_mosaic', 10)

# Suggested starting intervals, NOT hard limits. Both native and Ray/Optuna
# modes must accept user-defined ranges outside these presets when meaningful.
# Full native mode omits the space argument and defers to Ultralytics.
RANGES = {
    'lr0': (1e-5, 1e-2), 'lrf': (0.01, 1.0),
    'momentum': (0.7, .98), 'weight_decay': (0., .001),
    'warmup_epochs': (0., 5.), 'warmup_momentum': (0., .95),
    'box': (1., 20.), 'cls': (.1, 4.), 'dfl': (.4, 12.),
    'hsv_h': (0., .1), 'hsv_s': (0., .9), 'hsv_v': (0., .9),
    'degrees': (0., 45.), 'translate': (0., .9),
    'scale': (0., .95), 'shear': (0., 10.),
    'perspective': (0., .001), 'flipud': (0., 1.),
    'fliplr': (0., 1.), 'mosaic': (0., 1.),
    'mixup': (0., 1.), 'close_mosaic': (0., 10.),
}
# Physical/value-domain restrictions only; these are different from the
# suggested intervals above.  The user is free to tune e.g. cls above 4.0.
PROBABILITY_PARAMETERS = frozenset(('flipud', 'fliplr', 'mosaic', 'mixup'))
UNIT_INTERVAL_PARAMETERS = PROBABILITY_PARAMETERS | frozenset(('hsv_h', 'hsv_s', 'hsv_v'))
MOMENTUM_PARAMETERS = frozenset(('momentum', 'warmup_momentum'))
INTEGER_PARAMETERS = frozenset(('close_mosaic',))


def valid_parameter_value(key, value):
    """Whether a scalar is meaningful for an Ultralytics tuning parameter."""
    if key not in RANGES or isinstance(value, bool):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(v) or v < 0:
        return False
    if key == 'lr0' and v <= 0:
        return False
    if key in UNIT_INTERVAL_PARAMETERS and v > 1:
        return False
    if key in MOMENTUM_PARAMETERS and v >= 1:
        return False
    if key in INTEGER_PARAMETERS and not v.is_integer():
        return False
    return True


def validate_search_interval(key, lower, upper):
    """Validate an editable interval without enforcing arbitrary preset caps."""
    if key not in RANGES:
        raise ValueError(f'Unsupported tuning parameter: {key}')
    if isinstance(lower, bool) or isinstance(upper, bool):
        raise ValueError(f'{key}: bounds must be numeric.')
    try:
        lo, hi = float(lower), float(upper)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{key}: bounds must be numbers.') from exc
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f'{key}: bounds must be finite and satisfy min < max.')
    if not valid_parameter_value(key, lo) or not valid_parameter_value(key, hi):
        if key in UNIT_INTERVAL_PARAMETERS:
            reason = 'must be within [0, 1]'
        elif key in MOMENTUM_PARAMETERS:
            reason = 'must be >= 0 and < 1'
        elif key == 'lr0':
            reason = 'must be > 0'
        elif key in INTEGER_PARAMETERS:
            reason = 'must be nonnegative integers'
        else:
            reason = 'must be nonnegative'
        raise ValueError(f'{key}: both bounds {reason}.')
    return lo, hi


PRESETS = {
    'Core optimisation': ('lr0', 'lrf', 'momentum', 'weight_decay', 'warmup_epochs', 'box', 'cls', 'dfl'),
    'Augmentation': ('hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'fliplr', 'mosaic', 'mixup'),
    'Balanced': ('lr0', 'lrf', 'momentum', 'weight_decay', 'box', 'cls',
                 'hsv_s', 'hsv_v', 'translate', 'scale', 'mosaic'),
    'Full native': (),
}


def _int(value, label, low=0, high=100000):
    if isinstance(value, bool):
        raise ValueError(f'{label} must be an integer from {low} to {high}.')
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} must be an integer from {low} to {high}.') from exc
    if str(number) != str(value).strip() or not low <= number <= high:
        raise ValueError(f'{label} must be an integer from {low} to {high}.')
    return number


def fixed_close_mosaic(value):
    """close_mosaic to fix for every trial, or None for the Ultralytics default.

    The field always shows a number. The default value (10) means the same as
    a blank field: it is not passed, so it does not block a search space that
    tunes close_mosaic, and old saved runs without the key still match.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    number = _int(value, 'Close mosaic (close_mosaic) epochs', 0, 1000)
    return None if number == CLOSE_MOSAIC_DEFAULT else number


def _saved_close_mosaic(value):
    try:
        return fixed_close_mosaic(value)
    except ValueError:
        return value


def validate_settings(config):
    """Validate before launching a subprocess; do not touch source splits."""
    if not isinstance(config, dict):
        raise ValueError('Tuning configuration must be an object.')
    from train_and_split_tool_GUI import resolve_existing_dataset_yaml, _normalize_device_choice
    dataset = resolve_existing_dataset_yaml(config.get('data', ''))
    model = str(config.get('model', 'yolo11l.pt')).strip().strip('"')
    if not model or not model.lower().endswith('.pt'):
        raise ValueError('Select pretrained YOLO detection weights or a local .pt file.')
    if '/' in model or '\\' in model or Path(model).is_absolute():
        if not Path(model).is_file():
            raise ValueError(f'Weights file does not exist: {model}')
        model = str(Path(model).resolve())
    output = Path(config.get('output_dir') or Path(dataset['yaml']).parent / 'hyperparameter_tuning').expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise ValueError('Tuning results path must be a directory.')
    name = str(config.get('name', '')).strip()
    if name and (name in ('.', '..') or Path(name).name != name or any(x in name for x in '/\\:')):
        raise ValueError('Run name must be a simple folder name.')
    epochs = _int(config.get('epochs', 25), 'Epochs per trial', 1, 1000)
    trials = _int(config.get('iterations', 20), 'Tuning trials', 2, 1000)
    imgsz = _int(config.get('imgsz', 640), 'Image size', 32, 8192)
    batch = _int(config.get('batch', 16), 'Batch size', 1, 1024)
    workers = _int(config.get('workers', 8), 'Dataloader workers', 0, 128)
    cache = str(config.get('cache', 'off')).lower()
    if cache not in ('off', 'disk', 'ram'):
        raise ValueError('Cache must be off, disk or ram.')
    optimizer = str(config.get('optimizer', 'AdamW')).strip()
    if optimizer not in ('auto', 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'):
        raise ValueError('Unsupported optimiser.')
    space = config.get('space')
    if space is not None:
        if not isinstance(space, dict) or not space:
            raise ValueError('Select at least one parameter, or use Full native space.')
        normalized = {}
        for key, bounds in space.items():
            if key not in RANGES:
                raise ValueError(f'Unsupported tuning parameter: {key}')
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f'{key}: specify minimum and maximum.')
            normalized[key] = validate_search_interval(key, bounds[0], bounds[1])
        space = normalized
    architecture = normalize_architecture(config.get("architecture")) or identify_architecture(model)
    if architecture == RTDETR:
        space = {k: v for k, v in (space or RANGES).items() if k not in RTDETR_UNUSED_TRAIN}
        if not space: raise ValueError("Select at least one RT-DETR-compatible tuning parameter.")
    # Fixed close_mosaic for every trial. Blank or the Ultralytics default
    # (10) = not fixed: the trials use the default, or tune it when it is in
    # the search space.
    close_mosaic = fixed_close_mosaic(config.get('close_mosaic'))
    if close_mosaic is not None:
        if space is None:
            raise ValueError('Full native space tunes close_mosaic itself. Set the Close mosaic '
                             f'field to the default ({CLOSE_MOSAIC_DEFAULT}), or select a preset / custom parameters.')
        if 'close_mosaic' in space:
            raise ValueError('close_mosaic is ticked in the search space. Set the Close mosaic '
                             f'field to the default ({CLOSE_MOSAIC_DEFAULT}), or untick close_mosaic.')
    engine = str(config.get('engine', 'native')).strip().lower()
    if engine not in ('native', 'ray'):
        raise ValueError('Tuning mode must be native or ray.')
    grace_period = _int(config.get('grace_period', 10), 'ASHA grace period', 1, 1000)
    if engine == 'ray' and grace_period > epochs:
        raise ValueError('ASHA grace period must not exceed epochs per trial.')
    resume = bool(config.get('resume', False))
    if resume and not name:
        raise ValueError('To resume, select a named run folder.')
    if resume:
        from tuning_refinement import saved_settings, ray_has_state
        folder = output / name
        saved = saved_settings(folder)
        if saved is None and engine == 'ray':
            raise ValueError('Original Studio/Ray settings missing; a YAML alone cannot resume search history.')
        if saved is not None and saved.get('engine', 'native') != engine:
            raise ValueError('Resuming requires the original tuning algorithm.')
        if engine == 'ray':
            if not ray_has_state(folder):
                raise ValueError('Ray Tune experiment state missing; use Refine for a new run.')
        elif not (folder / 'tune_results.ndjson').is_file():
            raise ValueError('Selected run has no tune_results.ndjson to resume.')
        # A genuine resume must not silently change its dataset, architecture,
        # resources, optimizer, or original hyperparameter search bounds.
        unchanged = ('model', 'data', 'epochs', 'imgsz', 'batch', 'workers',
                     'cache', 'optimizer', 'device', 'space', 'grace_period', 'architecture')
        for field in unchanged:
            if saved is not None and field in saved and field in config:
                value = config[field]
                if field == 'space' and value is not None:
                    value = {k: tuple(map(float, v)) for k, v in value.items()}
                old_value = saved[field]
                if field == 'space' and old_value is not None:
                    old_value = {k: tuple(map(float, v)) for k, v in old_value.items()}
                if field in ('model', 'data'):
                    value, old_value = str(value), str(old_value)
                if value != old_value:
                    raise ValueError(f'Resume cannot change {field}; start a new refinement run instead.')
        if saved is not None and _saved_close_mosaic(saved.get('close_mosaic')) != close_mosaic:
            raise ValueError('Resume cannot change close_mosaic; start a new refinement run instead.')
        if engine == 'ray' and 'iterations' in saved and trials != int(saved['iterations']):
            raise ValueError('Ray restores unfinished trials only. To request additional trials, start a new refinement run.')
    return {
        'data': str(dataset['yaml']), 'model': model, 'output_dir': str(output),
        'name': name, 'epochs': epochs, 'iterations': trials, 'batch': batch,
        'imgsz': imgsz, 'workers': workers, 'cache': cache,
        'optimizer': optimizer, 'device': _normalize_device_choice(config.get('device', 'auto')),
        'space': space, 'resume': resume, 'engine': engine,
        'grace_period': grace_period, **({'close_mosaic': close_mosaic} if close_mosaic is not None else {}),
        **({'architecture': architecture} if config.get('architecture') or architecture == RTDETR else {}),
    }


def tune_arguments(settings, run_name):
    """Arguments passed verbatim to the native model.tune(**kwargs)."""
    d = {'data': settings['data'], 'epochs': settings['epochs'],
         'iterations': settings['iterations'], 'batch': settings['batch'],
         'imgsz': settings['imgsz'], 'workers': settings['workers'],
         'cache': False if settings['cache'] == 'off' else settings['cache'],
         'optimizer': settings['optimizer'], 'project': settings['output_dir'],
         'name': run_name, 'exist_ok': settings['resume'],
         'resume': settings['resume'], 'plots': False,
         'save': True, 'val': True, 'device': settings['device']}
    if settings['space'] is not None:
        d['space'] = settings['space']
    if settings.get('close_mosaic') is not None:
        d['close_mosaic'] = settings['close_mosaic']
    if settings.get('engine') == 'ray':
        if not settings['resume']:
            d.pop('resume', None)
        d['use_ray'] = True
        d['search_alg'] = 'optuna'
        d['grace_period'] = settings['grace_period']
        d['gpu_per_trial'] = 0 if d['device'] == 'cpu' else 1
    return training_arguments(d, settings.get("architecture") or identify_architecture(settings["model"]))


def read_trials(folder):
    """Read complete NDJSON records, tolerating an in-progress final line.

    Each record comes from Ultralytics, not a reconstructed training result.
    """
    file = Path(folder) / 'tune_results.ndjson'
    if not file.is_file():
        return []
    trials = []
    with file.open('r', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    index = _int(item.get('iteration', len(trials) + 1), 'Trial', 1)
                    fitness = float(item.get('fitness', 0.))
                    if not math.isfinite(fitness):
                        continue
                    measurements = item.get('metrics') or {}
                    if not isinstance(measurements, dict):
                        measurements = {}
                    datasets = item.get('datasets') or {}
                    if isinstance(datasets, dict) and datasets:
                        measurements = next((v for v in datasets.values() if isinstance(v, dict)), measurements)
                    actual_metrics = any(str(k).startswith(('metrics/', 'val/', 'train/'))
                                         for k in measurements)
                    failed = not actual_metrics or bool(item.get('failed_datasets'))
                    trials.append({'iteration': index, 'fitness': fitness,
                                   'hyperparameters': item.get('hyperparameters') or {},
                                   'metrics': measurements, 'failed': failed})
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
    return sorted(trials, key=lambda record: record['iteration'])


def best_trial(trials):
    valid = [t for t in trials if not t['failed']]
    return max(valid, key=lambda t: t['fitness']) if valid else None


def create_run_name():
    return 'Tune_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')


def run_native_tuning(settings):
    """Heavy imports only inside worker, after Windows __main__ guard."""
    import os
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # existing app workaround, worker only
    model = load_model(settings['model'], settings.get('architecture'))
    name = settings['name'] or create_run_name()
    root = Path(settings['output_dir'])
    folder = root / name
    if folder.exists() and not settings['resume']:
        raise FileExistsError(f'Tuning folder already exists: {folder}')
    root.mkdir(parents=True, exist_ok=True)
    # Sidecar sits outside tune_dir, so an interrupted/forced-stopped run can
    # be resumed with exactly the original training/search configuration.
    (root / (name + '.studio_tuning_settings.json')).write_text(
        json.dumps(settings, indent=2), encoding='utf-8')
    # Only select existing folder with explicit resume; no overwrite of old runs.
    # Leave the destination absent: Ultralytics get_save_dir() otherwise
    # silently increments the name and the GUI would monitor the wrong folder.
    engine = settings.get('engine', 'native')
    args = tune_arguments(settings, name)
    print('STUDIO_TUNE_FOLDER ' + str(folder), flush=True)
    print(f"{'Ray Optuna TPE + ASHA' if engine == 'ray' else 'Native Ultralytics'} model.tune(): {settings['iterations']} trials, "
          f"{settings['epochs']} epochs/trial, workers={settings['workers']}, "
          f"cache={settings['cache']}", flush=True)
    # Native tuner spawns individual train processes; no parallel custom trainers.
    # No invalid device='auto'/'gpu' strings are forwarded to Ultralytics.
    import torch
    if args['device'] == 'auto':
        args['device'] = 0 if torch.cuda.is_available() else 'cpu'
    elif args['device'] == 'gpu':
        if not torch.cuda.is_available():
            raise RuntimeError('GPU selected but CUDA is unavailable.')
        args['device'] = 0
    # Protect pre-existing image caches. Native tuner runs many child trainers;
    # clean only images absent at the start, never delete other users' .npy files.
    pending_caches = set()
    manifest = None
    if settings['cache'] == 'disk':
        import yaml
        from train_and_split_tool_GUI import _disk_cache_candidates, _save_disk_cache_manifest
        dataset_cfg = yaml.safe_load(Path(settings['data']).read_text(encoding='utf-8-sig'))
        pending_caches = {p for p in _disk_cache_candidates(settings['data'], dataset_cfg)
                          if not p.exists()}
        manifest = root / (name + '_disk_cache_manifest.json')
        _save_disk_cache_manifest(manifest, pending_caches)
    try:
        if engine == 'ray':
            from ray_tune_support import ray_space, export_ray_best, dependency_report
            status = dependency_report()
            if not status['available']:
                raise RuntimeError('Ray/Optuna tuner unavailable: ' + status['reason'])
            if settings['resume']:
                # Ray's restore implementation must be present in the selected
                # environment. Do NOT create a new run if original state is gone.
                from ray import tune
                if not tune.Tuner.can_restore(str(folder)):
                    raise RuntimeError('Ray cannot restore this experiment. Original tuning state is missing or incompatible.')
            if args.get('device') == 'cpu':
                args['gpu_per_trial'] = 0
            else:
                args['gpu_per_trial'] = 1
            # Native Ray distributions are not serializable in the settings JSON.
            # Convert bounds only inside this subprocess, never in the GUI.
            if 'space' in args:
                args['space'] = ray_space(args['space'])
            elif settings['resume']:
                # Some Ultralytics Ray versions dereference space even when
                # restoring a Tune experiment. The original searcher state is
                # authoritative on restore; this only satisfies API setup.
                args['space'] = ray_space(RANGES)
            # Ultralytics Ray integration expects an unoccupied tune directory.
            result = model.tune(**args)
            search_keys = tuple(settings['space'] or RANGES)
            best = export_ray_best(folder, result, search_keys, settings['epochs'])
            if best is None:
                raise RuntimeError('Ray finished without a successful trial with supported hyperparameters.')
        else:
            model.tune(use_ray=False, **args)
    finally:
        if engine == 'ray':
            # Also release Ray when the native integration throws before shutdown.
            try:
                import ray
                if getattr(ray, "is_initialized", lambda: False)():
                    ray.shutdown()
            except (ImportError, RuntimeError):
                pass
        if pending_caches:
            from train_and_split_tool_GUI import _remove_new_disk_cache
            _remove_new_disk_cache(pending_caches, manifest)
        elif manifest is not None:
            manifest.unlink(missing_ok=True)
    (folder / 'studio_tuning_settings.json').write_text(
        json.dumps(settings, indent=2), encoding='utf-8')
    if engine == 'ray':
        from ray_tune_support import read_ray_trials
        trials = read_ray_trials(folder)
    else:
        trials = read_trials(folder)
    winner = best_trial(trials)
    if winner is None and engine != 'ray':
        raise RuntimeError('No successful tuning trial was recorded. Review the worker log.')
    print('STUDIO_TUNE_COMPLETE ' + str(folder), flush=True)
    if winner is not None:
        print(f"Best trial {winner['iteration']} · fitness {winner['fitness']:.5f}", flush=True)
    return folder
