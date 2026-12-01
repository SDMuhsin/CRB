"""Opt-in per-item correctness recorder for paired (McNemar) tests.

Active only when the env var CRB_PER_ITEM_OUT names a JSON file; otherwise
every call is a no-op and the eval modules behave exactly as before.
record(task, idx, value) buffers; flush(task) merges that task into the file.
"""
import json
import os

_BUF = {}


def record(task, idx, value):
    if not os.environ.get("CRB_PER_ITEM_OUT"):
        return
    _BUF.setdefault(task, {})[int(idx)] = value


def flush(task):
    path = os.environ.get("CRB_PER_ITEM_OUT")
    if not path or task not in _BUF:
        return
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[task] = {str(k): v for k, v in sorted(_BUF[task].items())}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
