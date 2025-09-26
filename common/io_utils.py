from __future__ import annotations
from typing import Dict
import json
import os

def resolve_output_path(path: str, default_filename: str) -> str:
    out = path
    if os.path.isdir(out) or out.endswith(os.path.sep) or out.endswith('/'):
        out = os.path.join(out, default_filename)
    abspath = os.path.abspath(out)
    d = os.path.dirname(abspath)
    if d and (not os.path.exists(d)):
        os.makedirs(d, exist_ok=True)
    return abspath

def append_jsonl(obj: Dict, path: str) -> str:
    abspath = resolve_output_path(path, default_filename='results.jsonl')
    with open(abspath, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    return abspath
