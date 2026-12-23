"""Reconstruido el 2026-12-23 (la limpieza borró src/preprocessing.py).

Fuentes de reconstrucción: notebook raíz Proyecto_Lenguaje_Senas.ipynb
(normalize_hands/resample) y el port Android ml/Preprocessing.kt, que a su vez
declara ser un port fiel del preprocesamiento de entrenamiento M1/M5/M6.
"""
from __future__ import annotations

import numpy as np

SEQ_LEN = 32


def normalize_hands(left, right, lm, rm):
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    T = left.shape[0]
    sl, sr = np.zeros_like(left), np.zeros_like(right)
    pl = np.zeros((T, 2), np.float32)
    pr = np.zeros((T, 2), np.float32)
    for t in range(T):
        if lm[t]:
            scale = max(float(np.linalg.norm(left[t, 9] - left[t, 0])), 1e-3)
            sl[t] = (left[t] - left[t, 0]) / scale
            pl[t] = left[t, 0]
        if rm[t]:
            scale = max(float(np.linalg.norm(right[t, 9] - right[t, 0])), 1e-3)
            sr[t] = (right[t] - right[t, 0]) / scale
            pr[t] = right[t, 0]
    return sl, pl, sr, pr


def resample(a, length=SEQ_LEN):
    a = np.asarray(a, dtype=np.float32)
    T = a.shape[0]
    if T == length:
        return a.astype(np.float32)
    if T == 0:
        return np.zeros((length,) + a.shape[1:], dtype=np.float32)
    src = np.linspace(0, 1, T, np.float32)
    dst = np.linspace(0, 1, length, np.float32)
    flat = a.reshape(T, -1).astype(np.float32)
    out = np.stack([np.interp(dst, src, flat[:, i]) for i in range(flat.shape[1])], 1)
    return out.reshape((length,) + a.shape[1:]).astype(np.float32)


def to_features(sl, pl, sr, pr, lm, rm):
    T = sl.shape[0]
    return np.concatenate(
        [sl.reshape(T, -1), pl, lm.reshape(T, 1),
         sr.reshape(T, -1), pr, rm.reshape(T, 1)], 1).astype(np.float32)
