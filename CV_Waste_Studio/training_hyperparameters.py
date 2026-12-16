"""Training hyperparameters (optimizer, learning rate, warmup, loss weights, seed).

One place for the model.train() knobs that are not augmentation. The window
shows the Ultralytics default values; only values that differ from those
defaults are passed to model.train(), so an untouched window trains exactly
like a plain Ultralytics script.
"""
import math

import ultralytics_defaults

OPTIMIZERS = ("auto", "SGD", "MuSGD", "AdamW", "Adam", "Adamax", "NAdam", "RAdam", "RMSprop")

# key: (label, minimum, maximum, spin increment, Ultralytics default, help)
FIELDS = {
    'lr0': ('Initial learning rate (lr0)', 0.0, 1.0, 0.001, 0.01,
            'Ignored while optimizer is auto (Ultralytics picks it).'),
    'lrf': ('Final LR fraction (lrf, LR decay)', 0.0, 1.0, 0.01, 0.01,
            'Final LR = lr0 × lrf. Smaller = stronger decay.'),
    'momentum': ('Momentum / Adam beta1', 0.0, 0.999, 0.01, 0.937,
                 'Ignored while optimizer is auto.'),
    'weight_decay': ('Weight decay', 0.0, 0.1, 0.0001, 0.0005, 'L2 regularisation.'),
    'warmup_epochs': ('Warmup epochs', 0.0, 100.0, 0.5, 3.0, 'Fractions allowed.'),
    'warmup_momentum': ('Warmup start momentum', 0.0, 0.999, 0.05, 0.8, ''),
    'warmup_bias_lr': ('Warmup bias learning rate', 0.0, 1.0, 0.01, 0.1, ''),
    'box': ('Box loss weight', 0.0, 100.0, 0.5, 7.5, 'Weight of box (IoU) loss.'),
    'cls': ('Classification loss weight (cls)', 0.0, 100.0, 0.1, 0.5,
            'Higher values favour classification over box accuracy.'),
    'dfl': ('DFL loss weight', 0.0, 100.0, 0.1, 1.5, 'Distribution focal loss (box edges).'),
    'cls_pw': ('Class balancing power (cls_pw)', 0.0, 1.0, 0.1, 0.0,
               'Weights rare classes up by inverse class frequency. 0 = off, 0.5 = moderate, 1 = full.'),
}
# The defaults of the installed Ultralytics (cfg/default.yaml) replace the
# built-in values above when they are found.
FIELDS = {key: spec[:4] + (ultralytics_defaults.default(key, spec[4]),) + spec[5:]
          for key, spec in FIELDS.items()}
# Random seed of the training run. Ultralytics seeds Python, NumPy and torch
# with it (weight init of new layers, data order, augmentation). Ultralytics
# passes seed + 1 + rank to NumPy, which accepts values below 2**32; this
# maximum keeps a safe margin.
SEED_MAXIMUM = 2**31 - 1
SEED_DEFAULT = ultralytics_defaults.default('seed', 0)
DETERMINISTIC_DEFAULT = ultralytics_defaults.default('deterministic', True)
GROUPS = (
    ('Optimizer and learning rate', ('optimizer', 'lr0', 'lrf', 'cos_lr', 'momentum', 'weight_decay')),
    ('Warmup', ('warmup_epochs', 'warmup_momentum', 'warmup_bias_lr')),
    ('Loss weights (YOLO only)', ('box', 'cls', 'dfl', 'cls_pw')),
    ('Repeatability (seed)', ('seed', 'deterministic')),
)
KEYS = frozenset(FIELDS) | {'optimizer', 'cos_lr', 'seed', 'deterministic'}
LOSS_KEYS = ('box', 'cls', 'dfl', 'cls_pw')


def _number(value):
    if isinstance(value, bool):
        raise ValueError
    return float(str(value).strip().replace(',', '.'))


def validate_seed(value):
    """Seed as an int (0 to SEED_MAXIMUM). Blank means the Ultralytics default."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return SEED_DEFAULT
    if isinstance(value, bool):
        raise ValueError('Seed: enter a whole number.')
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError('Seed: enter a whole number.')
        value = int(value)
    if not isinstance(value, int):
        try:
            value = int(str(value).strip())
        except ValueError:
            raise ValueError('Seed: enter a whole number.') from None
    if not 0 <= value <= SEED_MAXIMUM:
        raise ValueError(f'Seed: use a whole number from 0 to {SEED_MAXIMUM}.')
    return value


def validate_hyperparameters(values):
    """Return only values that differ from the Ultralytics defaults, as native types.

    Blank fields also mean the default.
    """
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError('Hyperparameters must be a settings object.')
    result = {}
    for key, value in values.items():
        if key not in KEYS:
            raise ValueError(f'Unknown training hyperparameter: {key}')
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if key == 'optimizer':
            match = {name.lower(): name for name in OPTIMIZERS}.get(str(value).strip().lower())
            if match is None:
                raise ValueError(f'Optimizer must be one of: {", ".join(OPTIMIZERS)}.')
            if match != 'auto':
                result[key] = match
            continue
        if key == 'cos_lr':
            if not isinstance(value, bool):
                raise ValueError('Cosine LR schedule must be on or off.')
            if value:
                result[key] = True
            continue
        if key == 'deterministic':
            if not isinstance(value, bool):
                raise ValueError('Deterministic must be on or off.')
            if value != DETERMINISTIC_DEFAULT:
                result[key] = value
            continue
        if key == 'seed':
            seed = validate_seed(value)
            if seed != SEED_DEFAULT:
                result[key] = seed
            continue
        label, low, high = FIELDS[key][:3]
        try:
            number = _number(value)
        except (TypeError, ValueError):
            raise ValueError(f'{label}: enter a number.') from None
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'{label}: use a value from {low:g} to {high:g}.')
        if key in ('lr0', 'lrf') and number <= 0:
            raise ValueError(f'{label}: must be greater than 0.')
        if math.isclose(number, FIELDS[key][4], rel_tol=1e-9, abs_tol=1e-12):
            continue  # Same as the Ultralytics default: do not pass it.
        result[key] = number
    return result


def summary(values):
    """Short text for the training form."""
    changed = {k: v for k, v in (values or {}).items()
               if not (k in FIELDS and math.isclose(float(v), FIELDS[k][4])
                       or k == 'seed' and v == SEED_DEFAULT
                       or k == 'deterministic' and v is DETERMINISTIC_DEFAULT)}
    if not changed:
        return 'Ultralytics defaults'
    return 'Custom: ' + ', '.join(f'{k}={v:g}' if isinstance(v, float) else f'{k}={v}'
                                  for k, v in changed.items())


def edit_hyperparameters(parent, current, on_apply, rtdetr=False):
    """Open the transactional editor. on_apply(validated_dict) runs on Apply."""
    import tkinter as tk
    from tkinter import ttk, messagebox
    dialog = tk.Toplevel(parent)
    dialog.title('Training hyperparameters')
    dialog.transient(parent.winfo_toplevel())
    dialog.resizable(True, True)
    frame = ttk.Frame(dialog, padding=16)
    frame.pack(fill='both', expand=True)
    frame.columnconfigure(0, weight=1)
    ttk.Label(frame, text='Training hyperparameters', font=('', 14, 'bold')).grid(row=0, column=0, sticky='w')
    ttk.Label(frame, text='Fields show the Ultralytics defaults. Only values you change are '
                          'passed to training. Changes apply only after clicking Apply.\n'
                          'Close mosaic (close_mosaic) and other augmentation settings are in '
                          'the "Augmentation / close mosaic…" window.\n'
                          'To measure the noise between runs, train again with only a different seed.',
              wraplength=560).grid(row=0 + 1, column=0, sticky='w', pady=(4, 10))
    variables = {}
    widgets = {}
    row = 2
    for title, keys in GROUPS:
        box = ttk.LabelFrame(frame, text=title, padding=10)
        box.grid(row=row, column=0, sticky='ew', pady=(0, 10))
        # Same column widths in every group, so the fields line up.
        box.columnconfigure(0, minsize=250)
        box.columnconfigure(1, minsize=150)
        box.columnconfigure(2, weight=1)
        row += 1
        for line, key in enumerate(keys):
            if key == 'optimizer':
                var = tk.StringVar(value=str(current.get(key, 'auto')))
                ttk.Label(box, text='Optimizer').grid(row=line, column=0, sticky='w', pady=4)
                widgets[key] = ttk.Combobox(box, textvariable=var, values=OPTIMIZERS,
                                            state='readonly', width=12)
                widgets[key].grid(row=line, column=1, sticky='w', padx=(12, 0), pady=4)
                ttk.Label(box, text='default auto (AdamW or MuSGD with fitted lr0)',
                          foreground='#555555').grid(row=line, column=2, sticky='w', padx=(12, 0))
            elif key == 'cos_lr':
                var = tk.BooleanVar(value=bool(current.get(key, False)))
                widgets[key] = ttk.Checkbutton(box, text='Cosine LR schedule (cos_lr)', variable=var)
                widgets[key].grid(row=line, column=0, columnspan=2, sticky='w', pady=4)
                ttk.Label(box, text='default off (linear decay)',
                          foreground='#555555').grid(row=line, column=2, sticky='w', padx=(12, 0))
            elif key == 'deterministic':
                value = current.get(key, DETERMINISTIC_DEFAULT)
                var = tk.BooleanVar(value=value if isinstance(value, bool) else DETERMINISTIC_DEFAULT)
                widgets[key] = ttk.Checkbutton(box, text='Deterministic (deterministic)', variable=var)
                widgets[key].grid(row=line, column=0, columnspan=2, sticky='w', pady=4)
                ttk.Label(box, text=f'default {"on" if DETERMINISTIC_DEFAULT else "off"} · '
                                    'Uses deterministic algorithms. Off can be faster, but runs '
                                    'with the same seed can then differ more.',
                          foreground='#555555', wraplength=330).grid(row=line, column=2, sticky='w', padx=(12, 0))
            elif key == 'seed':
                value = current.get(key, SEED_DEFAULT)
                if value is None or (isinstance(value, str) and not value.strip()):
                    value = SEED_DEFAULT
                var = tk.StringVar(value=str(value))
                ttk.Label(box, text='Random seed (seed)').grid(row=line, column=0, sticky='w', pady=4)
                widgets[key] = ttk.Spinbox(box, from_=0, to=SEED_MAXIMUM, increment=1,
                                           textvariable=var, width=12)
                widgets[key].grid(row=line, column=1, sticky='w', padx=(12, 0), pady=4)
                ttk.Label(box, text=f'default {SEED_DEFAULT} · Same seed and settings = same run '
                                    '(GPU results can still differ a little). Other seed = '
                                    'other weight init, data order and augmentation.',
                          foreground='#555555', wraplength=330).grid(row=line, column=2, sticky='w', padx=(12, 0))
            else:
                label, low, high, increment, default, hint = FIELDS[key]
                value = current.get(key, default)
                if value is None or (isinstance(value, str) and not value.strip()):
                    value = default
                var = tk.StringVar(value=ultralytics_defaults.number_text(value))
                ttk.Label(box, text=label).grid(row=line, column=0, sticky='w', pady=4)
                widgets[key] = ttk.Spinbox(box, from_=low, to=high, increment=increment,
                                           textvariable=var, width=12)
                widgets[key].grid(row=line, column=1, sticky='w', padx=(12, 0), pady=4)
                ttk.Label(box, text=f'default {ultralytics_defaults.number_text(default)}'
                          + (f' · {hint}' if hint else ''),
                          foreground='#555555', wraplength=330).grid(row=line, column=2, sticky='w', padx=(12, 0))
            variables[key] = var
        if keys == GROUPS[2][1] and rtdetr:
            ttk.Label(box, text='RT-DETR uses its own loss weights; these fields are not used.',
                      foreground='#9A5B00').grid(row=len(keys), column=0, columnspan=3, sticky='w', pady=(4, 0))
            for key in keys:
                widgets[key].configure(state='disabled')

    def optimizer_changed(*_):
        auto = variables['optimizer'].get() == 'auto'
        for key in ('lr0', 'momentum'):
            widgets[key].configure(state='disabled' if auto else 'normal')
    variables['optimizer'].trace_add('write', optimizer_changed)
    optimizer_changed()

    def reset():
        for key, var in variables.items():
            if key == 'optimizer':
                var.set('auto')
            elif key == 'cos_lr':
                var.set(False)
            elif key == 'deterministic':
                var.set(DETERMINISTIC_DEFAULT)
            elif key == 'seed':
                var.set(str(SEED_DEFAULT))
            else:
                var.set(ultralytics_defaults.number_text(FIELDS[key][4]))

    def apply():
        try:
            result = validate_hyperparameters({k: v.get() for k, v in variables.items()})
        except ValueError as exc:
            messagebox.showerror('Invalid hyperparameter', str(exc), parent=dialog)
            return
        on_apply(result)
        dialog.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(row=row, column=0, sticky='ew')
    ttk.Button(buttons, text='Reset to Ultralytics defaults', command=reset).pack(side='left')
    ttk.Button(buttons, text='Cancel', command=dialog.destroy).pack(side='right')
    ttk.Button(buttons, text='Apply', command=apply).pack(side='right', padx=8)
    dialog.bind('<Escape>', lambda _: dialog.destroy())
    dialog.variables = variables  # read by the tests
    dialog.grab_set()
    return dialog
