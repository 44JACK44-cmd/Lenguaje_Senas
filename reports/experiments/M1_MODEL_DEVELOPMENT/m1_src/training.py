"""Reconstruido el 2026-12-23 (la limpieza borró el módulo M1 original).

Solo se reconstruye `metric_bundle`, la única función de este módulo que los
entrenadores vigentes invocan (M14/M16/M18/M19). Columnas por clase iguales
a los CSV históricos (per_class_metrics_val.csv).
"""
from __future__ import annotations

import numpy as np


def metric_bundle(y_true, y_pred, vocab):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = len(vocab)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n and 0 <= p < n:
            cm[t, p] += 1
    correct = float(np.trace(cm))
    total = max(1, int(cm.sum()))
    accuracy = correct / total
    precisions, recalls, f1s, per = [], [], [], []
    for i in range(n):
        tp = int(cm[i, i])
        n_pred = int(cm[:, i].sum())
        n_true = int(cm[i, :].sum())
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_true if n_true else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
        per.append({
            "label_original": vocab[i], "n_true": n_true, "n_pred": n_pred,
            "n_correct": tp, "n_confusion": n_true - tp,
            "n_false_positive": n_pred - tp, "n_false_negative": n_true - tp,
            "precision": precision, "recall": recall, "f1": f1, "n_support": n_true,
        })
    metrics = {
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precisions)) if precisions else 0.0,
        "recall_macro": float(np.mean(recalls)) if recalls else 0.0,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
    }
    return metrics, cm, per
