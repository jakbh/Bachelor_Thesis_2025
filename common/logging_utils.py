from __future__ import annotations
from typing import Optional
from time import perf_counter
import logging
logger = logging.getLogger(__name__)

class Timer:

    def __init__(self, label: str, *, level: int=logging.INFO, extra: Optional[dict]=None):
        self.label = label
        self.level = level
        self.extra = extra or {}
        self._t0 = None

    def __enter__(self):
        self._t0 = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        dt = perf_counter() - self._t0 if self._t0 is not None else 0.0
        ms = round(dt * 1000.0, 1)
        payload = {'phase': 'timer', 'label': self.label, 'ms': ms}
        payload.update(self.extra)
        logger.log(self.level, f'{self.label} completed in {ms} ms', extra=payload)
        return False

def setup_logging(log_file: Optional[str]=None, log_level: str='INFO') -> None:
    root = logging.getLogger()
    level = getattr(logging, str(log_level).upper(), logging.INFO)
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    formatter = logging.Formatter(fmt='%(asctime)s %(levelname)s [%(name)s] %(message)s')
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    root.addHandler(ch)
    if log_file:
        from logging.handlers import RotatingFileHandler
        fh = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=2, encoding='utf-8')
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)
