"""M16 common helpers (reuse M14/M15 caches, manifests and models read-only)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[4]
M14 = ROOT / "reports/experiments/M14_MULTIDATASET_TRAINING"
M15 = ROOT / "reports/experiments/M15_OPTIMIZATION"
M16 = ROOT / "reports/experiments/M16_SUPERVISION_QUALITY"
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


def load_m15_prep():
    sys.path.insert(0, str(M15 / "src"))
    return _load("m16_m15_prep", M15 / "src/prep_m15.py")


def load_m15_trainer():
    sys.path.insert(0, str(M15 / "training"))
    return _load("m16_m15_trainer", M15 / "training/train_m15.py")


def load_m1_models():
    return _load("m1_models_m16", ROOT / "reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/models.py")


def load_m5_tcn():
    return _load("m16_m5_tcn", ROOT / "reports/experiments/M5_EFFICIENT_LSP_MODELS/src/models/tcn.py")


def load_training_util():
    return _load("m16_m1_training", ROOT / "reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/training.py")


def load_features_eager():
    return _load("m16_m1_features", ROOT / "reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/features.py")


def setup_log(name: str):
    log_dir = M16 / "logs"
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
    print(f"=== M16 log {name} ===", flush=True)
    return log_path


def write_json(path: Path, payload):
    path = Path(path)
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
