"""Detection augmentation overrides and a compact, transactional Tk editor."""
import math

import ultralytics_defaults

# key: (label, minimum, maximum, suggested increment)
FIELDS = {
    'mosaic': ('Mosaic probability', 0, 1, .1),
    'mixup': ('MixUp probability', 0, 1, .05),
    'degrees': ('Rotation (degrees)', 0, 180, 5),
    'translate': ('Translation fraction', 0, 1, .05),
    'scale': ('Scale variation', 0, 1, .05),
    'fliplr': ('Horizontal flip probability', 0, 1, .1),
    'flipud': ('Vertical flip probability', 0, 1, .1),
    'hsv_h': ('Hue variation', 0, 1, .005),
    'hsv_s': ('Saturation variation', 0, 1, .05),
    'hsv_v': ('Brightness variation', 0, 1, .05),
    'close_mosaic': ('Close mosaic: final epochs without mosaic (close_mosaic)', 0, 10000, 1),
}
# Ultralytics defaults. The values come from the installed
# ultralytics/cfg/default.yaml; these built-in values are used only when it is
# not found. Each field shows its value; a value equal to the default is not
# passed to training, so it stays the library default.
BUILTIN_DEFAULTS = dict(mosaic=1.0, mixup=0.0, degrees=0.0, translate=0.1, scale=0.5,
                        fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                        close_mosaic=10)
DEFAULTS = ultralytics_defaults.defaults(BUILTIN_DEFAULTS)
GENTLE = dict(mosaic=.3, mixup=0., degrees=10., translate=.1, scale=.25,
              fliplr=.5, flipud=0., hsv_h=.015, hsv_s=.3, hsv_v=.25,
              close_mosaic=10)


def validate_augmentation(values):
    """Blank/missing keys inherit the installed Ultralytics defaults."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError('Augmentation must be a settings object.')
    result = {}
    for key, value in values.items():
        if key not in FIELDS:
            raise ValueError(f'Unknown augmentation option: {key}')
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        label, low, high, _ = FIELDS[key]
        if isinstance(value, bool):
            raise ValueError(f'{label}: enter a number, not a boolean.')
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f'{label}: enter a number.') from None
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'{label}: use a value from {low} to {high}.')
        if key == 'close_mosaic':
            if not number.is_integer():
                raise ValueError('Close mosaic (close_mosaic): enter a whole number of epochs.')
            number = int(number)
        result[key] = number
    return result


def only_changed(values):
    """Validated values without the ones that are equal to the Ultralytics default."""
    return {key: value for key, value in validate_augmentation(values).items()
            if not ultralytics_defaults.same_number(value, DEFAULTS[key])}


def field_values(current):
    """Text for each field: the current value, or the default when it is not set."""
    current = current or {}
    result = {}
    for key in FIELDS:
        value = current.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            value = DEFAULTS[key]
        result[key] = ultralytics_defaults.number_text(value)
    return result


def summary(values):
    """Short text for the training form, e.g. 'Custom: mosaic=0.3, close_mosaic=5'."""
    changed = {k: v for k, v in (values or {}).items()
               if k not in DEFAULTS or not ultralytics_defaults.same_number(v, DEFAULTS[k])}
    if not changed:
        return f"Library defaults (close_mosaic {DEFAULTS['close_mosaic']})"
    return 'Custom: ' + ', '.join(f'{k}={v:g}' if isinstance(v, float) else f'{k}={v}'
                                  for k, v in changed.items())


def edit_augmentation(parent, current, on_apply):
    import tkinter as tk
    from tkinter import ttk, messagebox
    dialog = tk.Toplevel(parent)
    dialog.title('Training augmentation')
    dialog.transient(parent.winfo_toplevel())
    dialog.resizable(True, True)
    frame = ttk.Frame(dialog, padding=16)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='Augmentation', font=('', 14, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='Each field shows the value for training. Not changed = the Ultralytics default\n'
                          '(shown at the right). Only values that are different from the default go to training.\n'
                          'Close mosaic (close_mosaic) is on the "Mosaic, close mosaic, MixUp" tab.\n'
                          'Changes apply only after clicking Apply.',
              wraplength=560).pack(anchor='w', pady=(4, 12))
    preset = tk.StringVar(value='Custom' if current else 'Library defaults')
    selector = ttk.Combobox(frame, state='readonly', textvariable=preset,
                           values=['Library defaults', 'Gentle handheld', 'Custom'])
    selector.pack(fill='x', pady=(0, 10))
    book = ttk.Notebook(frame); book.pack(fill='both', expand=True)
    variables = {}
    shown = field_values(current)
    for title, keys in [('Geometry', ['degrees','translate','scale','fliplr','flipud']),
                        ('Colour', ['hsv_h','hsv_s','hsv_v']),
                        ('Mosaic, close mosaic, MixUp', ['mosaic','close_mosaic','mixup'])]:
        page = ttk.Frame(book, padding=12);book.add(page, text=title)
        page.columnconfigure(0, weight=1)
        for row, key in enumerate(keys):
            label, low, high, increment = FIELDS[key]
            ttk.Label(page, text=f'{label} ({low}–{high})').grid(row=row,column=0,sticky='w',pady=6)
            var=tk.StringVar(value=shown[key]);variables[key]=var
            ttk.Spinbox(page,from_=low,to=high,increment=increment,textvariable=var,width=10).grid(row=row,column=1,padx=(12,0),pady=6)
            ttk.Label(page, text=f'default {ultralytics_defaults.number_text(DEFAULTS[key])}',
                      foreground='#555555').grid(
                row=row, column=2, sticky='w', padx=(12, 0), pady=6)
        if 'close_mosaic' in keys:
            ttk.Label(page, text='Close mosaic: mosaic stops for the last N epochs. 0 keeps mosaic on to the end.',
                      foreground='#555555', wraplength=520).grid(row=len(keys), column=0, columnspan=3,
                                                                 sticky='w', pady=(8, 0))
    for var in variables.values():
        var.trace_add('write', lambda *_: preset.set('Custom'))
    def choose(_=None):
        name=preset.get()
        if name=='Custom':return
        values=field_values(GENTLE if name=='Gentle handheld' else {})
        for key,var in variables.items():var.set(values[key])
        preset.set(name)
    selector.bind('<<ComboboxSelected>>',choose)
    ttk.Label(frame,text='Gentle handheld is an experimental preset for single objects held in hand.\nColour controls can affect clear/coloured glass recognition.',wraplength=470).pack(anchor='w',pady=12)
    buttons=ttk.Frame(frame);buttons.pack(fill='x')
    def reset():
        preset.set('Library defaults');choose()
    ttk.Button(buttons,text='Reset to Ultralytics defaults',command=reset).pack(side='left')
    def apply():
        try: result=only_changed({k:v.get() for k,v in variables.items()})
        except ValueError as exc:
            messagebox.showerror('Invalid augmentation',str(exc),parent=dialog);return
        on_apply(result);dialog.destroy()
    ttk.Button(buttons,text='Cancel',command=dialog.destroy).pack(side='right')
    ttk.Button(buttons,text='Apply',command=apply).pack(side='right',padx=8)
    dialog.bind('<Escape>',lambda _:dialog.destroy())
    dialog.variables = variables  # read by the tests
    dialog.grab_set();selector.focus_set()
    return dialog
