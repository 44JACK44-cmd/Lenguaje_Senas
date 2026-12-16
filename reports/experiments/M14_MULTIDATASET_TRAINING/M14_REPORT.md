# M14 MULTIDATASET TRAINING REPORT

**Product:** LSP CONECTA  
**Phase:** M14 — entrenamiento integral multidataset, optimización de modelos y monitorización en tiempo real  
**Rendered:** 2026-12-15  
**Status:** `MULTIDATASET_TRAINING_EXECUTED` — sistemas de entrenamiento/dashboard operativos y entrenamientos reales ejecutados en las ramas LSP (DGI156, Aprendo) y ASL (SignAlphaSet); **sin** reentrenamiento CTC (no hay supervisión continua nueva: ver §5). Sin APK, sin traducción.

> Nota de alcance: el prompt maestro llegó truncado a mitad de §10; se implementó todo lo especificado hasta ese punto (inventario, aprovechamiento, ramas separadas, trainer por épocas con estado en vivo, dashboard con controles, splits agrupados y evaluación de ganadores).

## 1. Inventario completo y aprovechamiento (§2–§3)

| dataset | rama | total | válidos | clases | utilizable supervisado (aislado) | % aprovechamiento |
|---|---|---|---|---|---|---|
| DGI156 (LSP-PUCP) | LSP | 3684 | 3684 | 1082 | 1888 muestras en vocabulario ≥5-train (99 clases) | 0.5125 |
| Aprendo en Casa | LSP | 2281 | 2281 | 498 | 1232 muestras en vocabulario ≥5-train (71 clases) | 0.5401 |
| PUCP305 | LSP | 1190148996 | False | UNKNOWN (no extraído) | 0 — ZIP inválido recomputado: tamaño/MD5 no coinciden, no es ZIP; sin extracción ni invención | 0.0 |
| LSP Sesiones | LSP | 4 | videos sin etiquetas verificadas | 0 etiquetas | 0 — sin segmentación/etiquetas/alineación verificables | 0.0 |
| FAHXZY | LSP | 38 | derivados de PUCP305 (CC BY-NC) | 0 verificadas | 0 — derivado, sin correspondencia verificada; no independiente | 0.0 |
| SignAlphaSet | ASL | 26000 | 26000 | 26 | 26000 imágenes | 1 |
| ASL_dynamic | ASL | 300 | vídeos + frames (orden por clip no verificado en adaptador M1) | 31 | no entrenado en M14: el adaptador M1 no construye secuencias verificadas sin inventar orden; queda rama ASL separada sin mezclar | — |

El % de aprovechamiento LSP <100% no es descarte arbitrario: es la fracción que entra en pools supervisados con vocabulario ≥5 en train y splits por fuente (el resto queda registrado en `manifests/*_splits.csv` con su bandera `in_vocab=false`, trazable hasta su PKL). Detalle completo y recomputado en `results/inventory.json` y `results/data_prep_report.json`.

## 2. Arquitectura multidataset (§4–§5)

Ramas separadas sin mezcla de etiquetas: **LSP** (adaptadores DGI156 y Aprendo con vocabularios propios; PUCP305/Sesiones/FAHXZY documentados como no utilizables arriba) y **ASL** (SignAlphaSet con CNN propia). Sin transferencias entre lenguas; la transferencia ya medida en M12/M13 (M10→CTC) no se repitió. Características reales por fuente: DGI/Aprendo keypoints x/y (manos+pose+rostro en PKL; representación usada body-relative 90 derivada de hands_pose 156, sin z/confianza/máscaras inventadas; paridad train↔inferencia por construcción con los mismos helpers M1/M6), SignAlphaSet imágenes 32×32. Cachés en `features/` con manifiestos por muestra en `manifests/`.

## 3. Entrenamientos ejecutados (§6–§7)

| experimento | dataset | arch | clases | train/val | épocas (best) | val accuracy | val macro-F1 | params | segundos |
|---|---|---|---|---|---|---|---|---|---|
| m14_aprendo_bilstm_standard | aprendo | bilstm | 71 | 1019/156 | 23 (9) | 0.121795 | 0.089184 | 180871 | 29.8 |
| m14_aprendo_tcn_standard | aprendo | tcn | 71 | 1019/156 | 26 (12) | 0.166667 | 0.107518 | 93192 | 26.3 |
| m14_asl_alpha_cnn_fast | asl_alpha | cnn | 26 | 18200/3900 | 16 (8) | 1 | 1 | 623898 | 713.2 |
| m14_dgi_bilstm_standard | dgi | bilstm | 99 | 1215/312 | 38 (24) | 0.134615 | 0.065826 | 184483 | 66.7 |
| m14_dgi_mlp_standard | dgi | mlp | 99 | 1215/312 | 48 (34) | 0.189103 | 0.084125 | 92003 | 15.6 |
| m14_dgi_tcn_fast | dgi | tcn | 99 | 1215/312 | 30 (23) | 0.233974 | 0.117816 | 95012 | 29.2 |
| m14_dgi_tcn_standard | dgi | tcn | 99 | 1215/312 | 27 (13) | 0.211538 | 0.121364 | 95012 | 30.6 |

Perfiles: fast (30 ep, bs64, lr2e-3), standard (60, 32, 1e-3) con early stopping por macro-F1 de validación, scaler solo-train (recomputado en tests), semillas 4242. El run `m14_dgi_tcn_fast` se lanzó desde el dashboard (control de inicio real), el resto por CLI con el mismo sistema de estado.

## 4. Evaluación de ganadores (test una vez por dataset ganador, §9)

| dataset | ganador (por val) | n_test | test accuracy | test macro-F1 | val F1 del ganador | ms/muestra | clases recall 0 |
|---|---|---|---|---|---|---|---|
| aprendo | m14_aprendo_tcn_standard | 57 | 0.070175 | 0.063889 | 0.107518 | 0.2259 | 68 |
| asl_alpha | m14_asl_alpha_cnn_fast | 3900 | 1 | 1 | 1 | 0.4262 | 0 |
| dgi | m14_dgi_tcn_standard | 361 | 0.138504 | 0.067657 | 0.121364 | 0.358 | 77 |

Los tests son independientes por construcción agrupada: DGI por historias completas retenidas; Aprendo con train en `proteinas_porcentajes` y val/test en clips disjuntos de `ira_alegria` (solape de fuente val/test declarado: ambos fuera de train); SignAlphaSet por partición estratificada aleatoria por clase (sin metadatos de fuente/signante disponibles; declarado). No se afirma generalización por signante en ninguna rama (sin signer_id verificado). Las métricas históricas M10/M13 no se presentan como resultados nuevos; la comparación justa intra-M14 es entre candidatos del mismo dataset (§3).

## 5. Decisión sobre reconocimiento continuo (§7: no repetir CTC sin supervisión nueva)

No se reentrenó CTC: la supervisión continua nueva verificable es **cero** más allá de las 1,341 secuencias SRT de M12/M13 (PUCP305 inválido recomputado, Sesiones sin etiquetas, FAHXZY derivado no verificado). Reentrenar sobre las mismas 252 referencias completas de M13 sin cambios de datos repetiría el resultado negativo ya demostrado; queda registrado como decisión, no como omisión. El corpus continuo y el pipeline M13 permanecen intactos y reutilizables.

## 6. Dashboard de monitorización en tiempo real (§10 — implementado y verificado)

- **URL:** `http://127.0.0.1:8770/` (`dashboard/dashboard_server.py`, solo stdlib). Muestra por ejecución: dataset/rama/arquitectura/estado, época actual/total, transcurrido y ETA, dispositivo (CPU), mejor época y checkpoint, parámetros, y gráficos en vivo (train/val loss, accuracy y macro-F1 de validación, learning rate) desde `runs/<exp>/history.jsonl` (el trainer escribe `state.json` atómicamente cada época).
- **Controles (verificados):** iniciar entrenamiento (subproceso con whitelist de dataset/arch/perfil, sin shell; rechaza nombres de experimento ya completados para no sobrescribir), pausar entre épocas (confirmado en vivo sobre la CNN ASL en época 7), reanudar (retira la bandera PAUSE) y detener ordenadamente (bandera STOP; el trainer conserva el mejor checkpoint). Reanudación desde `runs/<exp>/last.pt` implementada en el trainer (`--resume`).
- **Limitaciones honestas:** CPU-only (sin GPU en este entorno); memoria por proceso no expuesta por el sistema (no se inventa); el dashboard no modifica datasets ni resultados históricos.

## 7. Verificación

- Suite M14: **19/19 OK** — inventario y PUCP305 recomputados, aprovechamiento contabilizado, splits disjuntos y agrupados por dataset con vocabulario recomputado, carga e inferencia de todos los checkpoints (incl. CNN ASL), scalers LSP recomputados (diff 0.0), API del dashboard (página, runs, inventory, rechazo whitelist, banderas pause/resume) y ledger humano en 0 bytes. Detalle en `results/m14_check_results.json`.
- Originales vs snapshot: `3830/3830` sin cambios; parciales M14 `0`; checkpoints+scalers `7/6`.
- Reproducción: `src/inventory_m14.py` → `src/data_prep.py` → `training/train_isolated_m14.py --dataset {dgi|aprendo} --arch {tcn|bilstm|mlp} --profile standard` (ASL: `--dataset asl_alpha --arch cnn --profile fast`) → `evaluation/evaluate_winners_m14.py` → `tests/run_m14_checks.py`. Dashboard: `python dashboard/dashboard_server.py --port 8770`.

## Appendix — campos requeridos por experimento

```json
[
  {
    "n_experiment": "m14_aprendo_bilstm_standard",
    "n_dataset": "aprendo",
    "n_classes": 71,
    "n_samples": 1175,
    "n_train": 1019,
    "n_val": 156,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 23,
    "n_best_epoch": 9,
    "n_duration": 29.82184886932373,
    "n_duration_seconds": 29.82184886932373,
    "n_parameters": 180871,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "aprendo",
      "branch": "LSP",
      "arch": "bilstm",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "n_vocab": 71,
      "n_parameters": 180871,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_aprendo_bilstm_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_aprendo_bilstm_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.0891837879933118,
      "accuracy": 0.12179487179487179,
      "precision_macro": 0.06558685446009391,
      "recall_macro": 0.05323575439565498,
      "f1_macro": 0.0891837879933118
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m14_aprendo_tcn_standard",
    "n_dataset": "aprendo",
    "n_classes": 71,
    "n_samples": 1175,
    "n_train": 1019,
    "n_val": 156,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 26,
    "n_best_epoch": 12,
    "n_duration": 26.304933786392212,
    "n_duration_seconds": 26.304933786392212,
    "n_parameters": 93192,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "aprendo",
      "branch": "LSP",
      "arch": "tcn",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "n_vocab": 71,
      "n_parameters": 93192,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_aprendo_tcn_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_aprendo_tcn_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.10751762427459022,
      "accuracy": 0.16666666666666666,
      "precision_macro": 0.11307622921127478,
      "recall_macro": 0.06301666206388659,
      "f1_macro": 0.10751762427459022
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "aprendo",
      "branch": "LSP",
      "winner_experiment": "m14_aprendo_tcn_standard",
      "arch": "tcn",
      "selection_rule": "best validation macro-F1 among M14 candidates of this dataset (test not used)",
      "n_test_evaluated_once": true,
      "n_test": 57,
      "n_test_accuracy": 0.07017543859649122,
      "n_test_precision_macro": 0.04225352112676056,
      "n_test_recall_macro": 0.028169014084507043,
      "n_test_f1_macro": 0.06388888888888888,
      "n_test_correct": 4,
      "n_winner_val_macro_f1": 0.10751762427459022,
      "n_winner_val_accuracy": 0.16666666666666666,
      "n_parameters": 93192,
      "n_model_size": null,
      "n_inference_seconds_test": 0.012879000001703389,
      "n_inference_ms_per_sample_test": 0.22594736845093663,
      "n_mean_top1_confidence_uncalibrated": 0.2923424243927002,
      "n_classes_recall_zero_test": 68,
      "n_ranked_candidates": [
        {
          "experiment": "m14_aprendo_tcn_standard",
          "val_f1": 0.10751762427459022,
          "val_accuracy": 0.16666666666666666
        },
        {
          "experiment": "m14_aprendo_bilstm_standard",
          "val_f1": 0.0891837879933118,
          "val_accuracy": 0.12179487179487179
        }
      ],
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m14_asl_alpha_cnn_fast",
    "n_dataset": "asl_alpha",
    "n_classes": 26,
    "n_samples": 22100,
    "n_train": 18200,
    "n_val": 3900,
    "n_test": 0,
    "n_epochs": 30,
    "n_epochs_run": 16,
    "n_best_epoch": 8,
    "n_duration": 713.2470064163208,
    "n_duration_seconds": 713.2470064163208,
    "n_parameters": 623898,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "asl_alpha",
      "branch": "ASL",
      "arch": "cnn",
      "profile": {
        "epochs": 30,
        "batch": 64,
        "lr": 0.002,
        "patience": 8
      },
      "seed": 4242,
      "n_vocab": 26,
      "n_parameters": 623898,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_asl_alpha_cnn_fast/checkpoint_best.pt",
    "n_scaler": "fixed_/255",
    "n_metric": {
      "n_best_val_macro_f1": 1.0,
      "accuracy": 1.0,
      "precision_macro": 1.0,
      "recall_macro": 1.0,
      "f1_macro": 1.0
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "asl_alpha",
      "branch": "ASL",
      "winner_experiment": "m14_asl_alpha_cnn_fast",
      "arch": "cnn",
      "selection_rule": "best validation macro-F1 among M14 candidates of this dataset (test not used)",
      "n_test_evaluated_once": true,
      "n_test": 3900,
      "n_test_accuracy": 1.0,
      "n_test_precision_macro": 1.0,
      "n_test_recall_macro": 1.0,
      "n_test_f1_macro": 1.0,
      "n_test_correct": 3900,
      "n_winner_val_macro_f1": 1.0,
      "n_winner_val_accuracy": 1.0,
      "n_parameters": 623898,
      "n_model_size": null,
      "n_inference_seconds_test": 1.6620047999967937,
      "n_inference_ms_per_sample_test": 0.4261550769222548,
      "n_mean_top1_confidence_uncalibrated": 0.9540377259254456,
      "n_classes_recall_zero_test": 0,
      "n_ranked_candidates": [
        {
          "experiment": "m14_asl_alpha_cnn_fast",
          "val_f1": 1.0,
          "val_accuracy": 1.0
        }
      ],
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m14_dgi_bilstm_standard",
    "n_dataset": "dgi",
    "n_classes": 99,
    "n_samples": 1527,
    "n_train": 1215,
    "n_val": 312,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 38,
    "n_best_epoch": 24,
    "n_duration": 66.6632924079895,
    "n_duration_seconds": 66.6632924079895,
    "n_parameters": 184483,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "bilstm",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "n_vocab": 99,
      "n_parameters": 184483,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_dgi_bilstm_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_dgi_bilstm_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06582611387043849,
      "accuracy": 0.1346153846153846,
      "precision_macro": 0.06588637699748812,
      "recall_macro": 0.05866200740602655,
      "f1_macro": 0.06582611387043849
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m14_dgi_mlp_standard",
    "n_dataset": "dgi",
    "n_classes": 99,
    "n_samples": 1527,
    "n_train": 1215,
    "n_val": 312,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 48,
    "n_best_epoch": 34,
    "n_duration": 15.590347290039062,
    "n_duration_seconds": 15.590347290039062,
    "n_parameters": 92003,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "mlp",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "n_vocab": 99,
      "n_parameters": 92003,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_dgi_mlp_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_dgi_mlp_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.08412524501858508,
      "accuracy": 0.1891025641025641,
      "precision_macro": 0.09063363383105426,
      "recall_macro": 0.08450576241644821,
      "f1_macro": 0.08412524501858508
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m14_dgi_tcn_fast",
    "n_dataset": "dgi",
    "n_classes": 99,
    "n_samples": 1527,
    "n_train": 1215,
    "n_val": 312,
    "n_test": 0,
    "n_epochs": 30,
    "n_epochs_run": 30,
    "n_best_epoch": 23,
    "n_duration": 29.208994388580322,
    "n_duration_seconds": 29.208994388580322,
    "n_parameters": 95012,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "profile": {
        "epochs": 30,
        "batch": 64,
        "lr": 0.002,
        "patience": 8
      },
      "seed": 4242,
      "n_vocab": 99,
      "n_parameters": 95012,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_dgi_tcn_fast/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_dgi_tcn_fast/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.1178159057376331,
      "accuracy": 0.23397435897435898,
      "precision_macro": 0.11301825583775518,
      "recall_macro": 0.10373929632302838,
      "f1_macro": 0.1178159057376331
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m14_dgi_tcn_standard",
    "n_dataset": "dgi",
    "n_classes": 99,
    "n_samples": 1527,
    "n_train": 1215,
    "n_val": 312,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 27,
    "n_best_epoch": 13,
    "n_duration": 30.628679513931274,
    "n_duration_seconds": 30.628679513931274,
    "n_parameters": 95012,
    "n_version": "M14",
    "n_model_version": "M14",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "n_vocab": 99,
      "n_parameters": 95012,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m14_dgi_tcn_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m14_dgi_tcn_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.12136384670943219,
      "accuracy": 0.21153846153846154,
      "precision_macro": 0.10832657417624737,
      "recall_macro": 0.11410454983022764,
      "f1_macro": 0.12136384670943219
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "dgi",
      "branch": "LSP",
      "winner_experiment": "m14_dgi_tcn_standard",
      "arch": "tcn",
      "selection_rule": "best validation macro-F1 among M14 candidates of this dataset (test not used)",
      "n_test_evaluated_once": true,
      "n_test": 361,
      "n_test_accuracy": 0.13850415512465375,
      "n_test_precision_macro": 0.06628715280230432,
      "n_test_recall_macro": 0.08487611242794656,
      "n_test_f1_macro": 0.0676574025230996,
      "n_test_correct": 50,
      "n_winner_val_macro_f1": 0.12136384670943219,
      "n_winner_val_accuracy": 0.21153846153846154,
      "n_parameters": 95012,
      "n_model_size": null,
      "n_inference_seconds_test": 0.12925280000490602,
      "n_inference_ms_per_sample_test": 0.35804099724350696,
      "n_mean_top1_confidence_uncalibrated": 0.23663881421089172,
      "n_classes_recall_zero_test": 77,
      "n_ranked_candidates": [
        {
          "experiment": "m14_dgi_tcn_standard",
          "val_f1": 0.12136384670943219,
          "val_accuracy": 0.21153846153846154
        },
        {
          "experiment": "m14_dgi_tcn_fast",
          "val_f1": 0.1178159057376331,
          "val_accuracy": 0.23397435897435898
        },
        {
          "experiment": "m14_dgi_mlp_standard",
          "val_f1": 0.08412524501858508,
          "val_accuracy": 0.1891025641025641
        },
        {
          "experiment": "m14_dgi_bilstm_standard",
          "val_f1": 0.06582611387043849,
          "val_accuracy": 0.1346153846153846
        }
      ],
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  }
]
```

**Stop:** M14 deja inventario completo con aprovechamiento contabilizado, cachés/manifiestos por dataset, 7 entrenamientos reales con monitorización en vivo verificada y ganadores evaluados una vez por dataset. Sin APK ni traducción. No se inicia la siguiente fase.

