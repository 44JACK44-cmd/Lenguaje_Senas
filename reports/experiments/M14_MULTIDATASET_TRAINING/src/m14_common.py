"""M14 common helpers. Reuse M1 adapters/features, M5/M6/M10 components read-only."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[4]
M1_SRC = ROOT / "reports/experiments/M1_MODEL_DEVELOPMENT/m1_src"
M12 = ROOT / "reports/experiments/M12_SEQUENTIAL_RECOVERY"
M14 = ROOT / "reports/experiments/M14_MULTIDATASET_TRAINING"
SEED = 4242


def _load(alias: str, path: Path):
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def load_datasets():
    return _load("m14_m1_datasets", M1_SRC / "datasets.py")


def load_features_eager():
    return _load("m14_m1_features", M1_SRC / "features.py")


def load_training():
    return _load("m14_m1_training", M1_SRC / "training.py")


def load_m5_tcn():
    return _load("m14_m5_tcn", ROOT / "reports/experiments/M5_EFFICIENT_LSP_MODELS/src/models/tcn.py")


def load_m6_data():
    return _load("m14_m6_dgi_data", ROOT / "reports/experiments/M6_SEQUENTIAL_LSP/src/data/dgi_data.py")


def setup_log(name: str):
    log_dir = M14 / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    stream = open(log_path, "a", encoding="utf-8")

    class Tee:
        def write(self, text):
            sys.__stdout__.write(text)
            stream.write(text)
            stream.flush()

        def flush(self):
            sys.__stdout__.flush()
            stream.flush()

    sys.stdout = Tee()
    print(f"=== M14 log {name} ===", flush=True)
    return log_path


def write_json(path: Path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv_rows(path: Path):
    import csv as _csv
    with open(path, encoding="utf-8", newline="") as f:
        return list(_csv.DictReader(f))


def write_csv(path: Path, rows, fields=None):
    import csv as _csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else ["empty"])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
