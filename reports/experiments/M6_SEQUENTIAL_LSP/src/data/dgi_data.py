"""Reconstruido el 2026-12-23 (la limpieza borró el módulo M6 original).

derive_bodyrel: port fiel de la lógica embarcada en Android
(ml/Preprocessing.kt, frameToBodyrel90): muñecas relativas al centro de
hombros (pose MediaPipe 11/12) divididas por el ancho de hombros; si la pose
no es válida, muñecas a cero. Entrada: (..., T, 156) = [manos90 | pose66]
ya remuestreada; salida: (..., T, 90) y fracción de frames válidos.
"""
from __future__ import annotations

import numpy as np

POSE_OFF = 90          # pose empieza tras las 90 dims de manos en el layout 156
SLICE_L = (POSE_OFF + 22, POSE_OFF + 23)   # hombro izquierdo pose 11 (x, y)
SLICE_R = (POSE_OFF + 24, POSE_OFF + 25)   # hombro derecho pose 12 (x, y)


def derive_bodyrel(X):
    X = np.asarray(X, dtype=np.float32)
    out = X[..., :90].copy()
    slx = X[..., SLICE_L[0]]; sly = X[..., SLICE_L[1]]
    srx = X[..., SLICE_R[0]]; sry = X[..., SLICE_R[1]]
    cx = (slx + srx) / 2.0
    cy = (sly + sry) / 2.0
    width = np.hypot(slx - srx, sly - sry)
    valid = (width > 1e-4) & ((slx != 0) | (sly != 0))
    safe = np.where(width > 1e-6, width, 1.0)
    lw = out[..., 42:44].copy()
    rw = out[..., 87:89].copy()
    out[..., 42] = np.where(valid, (lw[..., 0] - cx) / safe, 0.0)
    out[..., 43] = np.where(valid, (lw[..., 1] - cy) / safe, 0.0)
    out[..., 87] = np.where(valid, (rw[..., 0] - cx) / safe, 0.0)
    out[..., 88] = np.where(valid, (rw[..., 1] - cy) / safe, 0.0)
    valid_frac = valid.mean(axis=-1) if valid.ndim else valid
    return out.astype(np.float32), valid_frac
