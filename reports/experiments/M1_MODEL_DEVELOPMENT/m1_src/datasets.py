"""Reconstruido el 2026-12-23 (la limpieza borró el módulo M1 original).

Alcance reconstruido: solo SignAlphaSetAdapter, que es el adaptador que usan
las rutas ASL vigentes (split_assignments('asl_alpha') y build_cache96 de M19).
Los registros se obtienen de la caché 96px verificada
(reports/experiments/M19_MASTER_TRAINING/features/signalpha_96_u8.npz:
sample_ids 'SignAlphaSet::<clase>::<stem>'), con respaldo de escaneo de la
carpeta raw si existiera. Los adaptadores DGI/Aprendo quedan como stubs
explícitos (ya no se usan en las rutas ASL).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
CACHE96 = ROOT / "reports/experiments/M19_MASTER_TRAINING/features/signalpha_96_u8.npz"
RAW = ROOT / "data/raw/SignAlphaSet"


class SignAlphaSetAdapter:
    def records(self):
        if CACHE96.exists():
            z = np.load(CACHE96, allow_pickle=True)
            return [{"sample_id": str(s), "label_original": str(l)}
                    for s, l in zip(z["sample_ids"].astype(str), z["labels"].astype(str))]
        return [{"sample_id": f"SignAlphaSet::{p.parent.name}::{p.stem}",
                 "label_original": p.parent.name} for p in self.files()]

    def files(self):
        if RAW.exists():
            return sorted(RAW.rglob("*.jpg")) + sorted(RAW.rglob("*.png"))
        raise FileNotFoundError(
            f"SignAlphaSet raw no está en {RAW} y no existe la caché {CACHE96}")


class DGI156Adapter:
    def records(self):
        raise NotImplementedError("Adaptador DGI156 no reconstruido (fuera de las rutas ASL vigentes).")


class AprendoEnCasaAdapter:
    def records(self):
        raise NotImplementedError("Adaptador Aprendo no reconstruido (fuera de las rutas ASL vigentes).")

    def instance_map(self):
        raise NotImplementedError("Adaptador Aprendo no reconstruido (fuera de las rutas ASL vigentes).")
