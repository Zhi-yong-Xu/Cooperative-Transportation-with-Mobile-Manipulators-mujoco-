"""加载 YAML。extends 路径相对当前文件，模型/默认结果路径相对 mrct。"""
from copy import deepcopy
from math import isfinite
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def read_yaml(path, parents=()):
    path = path.resolve()
    if path in parents:
        raise ValueError(f'YAML extends cycle: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(raw, dict):
        raise ValueError(f'{path} must contain a mapping')
    bases = raw.pop('extends', None)
    if bases is None:
        return raw
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(base, str) for base in bases):
        raise ValueError(f'{path}: extends must be a path or a list of paths')
    merged = {}
    for base in bases:
        merged = merge(merged, read_yaml(path.parent / base, (*parents, path)))
    return merge(merged, raw)


def load_config(path, *, viewer=None, plots=None, duration=None, output=None):
    path = Path(path).resolve()
    cfg = read_yaml(path)
    name = cfg['name']
    if not isinstance(name, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) is None:
        raise ValueError('name 仅允许字母、数字、下划线和连字符，并以字母或数字开头')
    cfg['source_config'] = str(path)
    sim = cfg['simulation']
    sim['model'] = str((ROOT / sim['model']).resolve())
    logging = cfg['logging']
    logging['output'] = str((Path(output).resolve() if output is not None else ROOT / logging['output']).resolve())
    for target, key, value in [(sim, 'viewer', viewer), (sim, 'duration', duration), (logging, 'plots', plots)]:
        if value is not None:
            target[key] = value
    for key in ('viewer', 'realtime'):
        if not isinstance(sim[key], bool):
            raise ValueError(f'simulation.{key} must be Boolean')
    for key in ('plots', 'show_plots'):
        if not isinstance(logging[key], bool):
            raise ValueError(f'logging.{key} must be Boolean')
    for key in ('duration', 'render_hz', 'timestep'):
        val = sim.get(key)
        if key in ('duration', 'timestep') and val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0:
            raise ValueError(f'simulation.{key} must be finite and positive')
    if not isinstance(logging['sample_every'], int) or isinstance(logging['sample_every'], bool) or logging['sample_every'] < 1:
        raise ValueError('logging.sample_every must be a positive integer')
    return cfg
