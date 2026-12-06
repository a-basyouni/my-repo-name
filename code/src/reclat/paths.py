"""Where run outputs go.

results/tables/<experiment>/<name>_<timestamp>.{csv,json}
results/figures/<experiment>/<name>_<timestamp>.{png,pdf}

Files written by one run share one timestamp (YYYYMMDD_HHMMSS, local time).
"""
import re
from datetime import datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / 'results'
_STAMP = re.compile(r'_(\d{8}_\d{6})\.\w+$')


def timestamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def table_path(experiment: str, name: str, stamp: str, ext: str) -> Path:
    d = RESULTS / 'tables' / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d / f'{name}_{stamp}.{ext}'


def figure_path(experiment: str, name: str, stamp: str, ext: str) -> Path:
    d = RESULTS / 'figures' / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d / f'{name}_{stamp}.{ext}'


def latest_stamp(experiment: str, name: str = 'summary') -> str:
    """Timestamp of the most recent run of an experiment that wrote ``name``."""
    stamps = sorted(m.group(1) for f in (RESULTS / 'tables' / experiment).glob(f'{name}_*')
                    if (m := _STAMP.search(f.name)))
    if not stamps:
        raise FileNotFoundError(f'no {name} table for {experiment}')
    return stamps[-1]
