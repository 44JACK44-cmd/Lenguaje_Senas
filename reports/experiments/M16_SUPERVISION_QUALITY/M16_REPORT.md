# M16 SUPERVISION QUALITY REPORT (breve)

**Status:** `SUPERVISION_IMPROVED_NO_BREAKTHROUGH` — análisis de supervisión con priorización A/B/C, recuperación medida, ablación facial, pérdidas focal/ponderada, fine-tuning, CV agrupado y multitarea de 30 glosas ejecutados; mejoras marginales, sin breakthrough de generalización. Sin APK ni artículo.

## 1. Análisis de supervisión (§2/§4)

- **dgi:** grupos train+val {'A': 972, 'C': 1141, 'B': 793} (A fiables / B revisión / C posible inconsistencia —solo candidatas, sin cambio de etiqueta—); clases nunca predichas por el ganador M15 en validación: 26; top errores val: MAMÁ(20/20), OTRA-VEZ(18/19), SE-FUE(16/16), CAMINAR(14/20), YO(14/21).
- **aprendo:** grupos train+val {'B': 739, 'A': 724, 'C': 574} (A fiables / B revisión / C posible inconsistencia —solo candidatas, sin cambio de etiqueta—); clases nunca predichas por el ganador M15 en validación: 23; top errores val: sí(14/18), NNN(13/13), yo(13/17), cómo(9/9), no(9/9).
- Método: predicciones de los candidatos M15 sobre validación retenida (test no usado), distancia a centroides de clase (train), presencia de manos y entropía/desacuerdo. Las predicciones sobre train se marcan `in_sample_diagnostic_only` (memorización). Consenso de modelos ≠ validación humana; ledger sigue en 0 bytes.

## 2. Recuperación (§3)

- Clases DGI con 1–2 muestras en train (bajo el umbral ≥3): **564 clases / 654 muestras** (detalle en `results/supervision_analysis.json`); Aprendo: 233 clases / 293 muestras.
- Experimento de recuperación **vocab≥2 en DGI**: 274 clases, 1,686 train — val F1 0.0630 sobre su validación ampliada (no comparable directamente con 184 clases; no elegible como ganador, reportado aparte). Sin pseudoetiquetas; etiquetas vacías (5 DGI) irrecuperables sin inventar.

## 3. Entrenamientos M16 (selección solo por validación)

| experimento | config | val F1 | best ep |
|---|---|---|---|
| m16_aprendo_tcn_fromdgi_focal | tcn/bodyrel90/focal | 0.066962 | 23 |
| m16_dgi_tcn_cv0 | tcn/bodyrel90/ce | 0.058299 | 18 |
| m16_dgi_tcn_cv1 | tcn/bodyrel90/ce | 0.072819 | 32 |
| m16_dgi_tcn_cv2 | tcn/bodyrel90/ce | 0.087341 | 23 |
| m16_dgi_tcn_face1092 | tcn/face1092/ce | 0.04011 | 45 |
| m16_dgi_tcn_finetune_m15 | tcn/bodyrel90/ce | 0.078257 | 33 |
| m16_dgi_tcn_focal | tcn/bodyrel90/focal | 0.07186 | 27 |
| m16_dgi_tcn_vocab2 | tcn/bodyrel90/ce | 0.063013 | 23 |
| m16_dgi_tcn_weighted | tcn/bodyrel90/weighted | 0.064034 | 22 |
| m16_shared30_multitask | shared_tcn_2heads/None/None | 0.194902 | None |

- **CV agrupado DGI (3 folds por historias, TCN CE):** m16_dgi_tcn_cv0=0.0583, m16_dgi_tcn_cv1=0.0728, m16_dgi_tcn_cv2=0.0873 — media 0.0728 con varianza alta entre folds (dificultad por historia).
- **Rostro (§5):** TCN hands+pose+face 1092d val F1 0.0401 ≪ bodyrel90 0.0774 (M15): el rostro **empeora** con historias retenidas (probable información de identidad/encuadre). No se adopta.
- **Pérdidas (§6):** focal 0.0719 y ponderada 0.0640 (DGI) no superan a CE del ganador; en Aprendo focal-fromDGI 0.0670 ≈ ganador M15 0.0664.
- **Fine-tuning DGI desde ganador M15** (encoder, lr 3e-4): val 0.0783 vs 0.0774 — mejora marginal (+0.0009), no un avance.
- **Multitarea 30 glosas (§7):** val accuracy en subconjunto compartido DGI 0.377 / Aprendo 0.2519 vs ganadores M15 restringidos 0.2787 / 0.1481. Comparación **sesgada a favor** del multitarea (nunca ve las demás clases); evidencia de que el encoder compartido ayuda en el subconjunto, no de superioridad en vocabulario completo.

## 4. Ganadores y test único

| dataset | ganador | test n | test acc | test F1 | val F1 ganador | cobertura |
|---|---|---|---|---|---|---|
| aprendo | m16_aprendo_tcn_fromdgi_focal | 82 | 0.060976 | 0.031447 | 0.066962 | 0.402 |
| dgi | m16_dgi_tcn_finetune_m15 | 432 | 0.141204 | 0.053583 | 0.078257 | 0.521 |

Frente a M15 (mismo protocolo/vocabulario): DGI test F1 0.0536 vs 0.0436 (+0.010) con val +0.0009 — mejora pequeña, no breakthrough (§10: no se aceptan incrementos marginales como grandes mejoras). Aprendo test 0.0314 vs 0.0301 (+0.0013, despreciable). Calibración por temperatura y umbral de abstención ajustados solo en validación.

## 5. Verificación y dashboard

- Suite M16: **20/20 OK** (priorización, recuperación cuantificada, splits, 10 checkpoints incl. multitarea con cabezales verificados, scalers, API dashboard M16).
- Originales: `3830/3830` sin cambios; parciales M16 `0`; checkpoints+scalers `10/9` (multitarea: scalers por corpus en el reporte del experimento).
- Dashboard M16 en `http://127.0.0.1:8770/` (hereda controles M14/M15; runs en `runs/`). Reproducir: `src/analysis_m16.py` → `src/build_face_cache.py` → `training/train_m16.py ...` → `training/train_shared30_m16.py` → `evaluation/evaluate_winners_m16.py` → `tests/run_m16_checks.py`.

## Appendix — campos por experimento

```json
[
  {
    "n_experiment": "m16_aprendo_tcn_fromdgi_focal",
    "n_dataset": "aprendo",
    "n_classes": 117,
    "n_samples": 1396,
    "n_train": 1174,
    "n_val": 222,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 37,
    "n_best_epoch": 23,
    "n_duration_seconds": 84.39128828048706,
    "n_parameters": 96182,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "aprendo",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": true,
      "balanced": true,
      "scheduler": "cosine",
      "init_from": "m15_dgi_tcn_bodyrel90_standard",
      "m15_transfer": {
        "source_experiment": "m15_dgi_tcn_bodyrel90_standard",
        "n_copied_tensors": 18,
        "n_skipped_tensors": 0,
        "note": "TCN encoder (input_proj+blocks) only; classifier head discarded (different vocab); fine-tune all layers (no freeze in M15)"
      },
      "loss": "focal",
      "cv_fold": -1,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 96182,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_aprendo_tcn_fromdgi_focal/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_aprendo_tcn_fromdgi_focal/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06696200739679001,
      "accuracy": 0.15765765765765766,
      "precision_macro": 0.050490037028498566,
      "recall_macro": 0.059446399642478075,
      "f1_macro": 0.06696200739679001
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "aprendo",
      "winner_experiment": "m16_aprendo_tcn_fromdgi_focal",
      "arch": "tcn",
      "representation": "bodyrel90",
      "loss": "focal",
      "selection_rule": "best validation macro-F1 among eligible M16 runs (vocab>=3, non-CV); test not used",
      "n_test_evaluated_once": true,
      "n_test": 82,
      "n_test_accuracy": 0.06097560975609756,
      "n_test_precision_macro": 0.01566951566951567,
      "n_test_recall_macro": 0.01994301994301994,
      "n_test_f1_macro": 0.031446540880503145,
      "n_test_correct": 5,
      "n_winner_val_macro_f1": 0.06696200739679001,
      "n_temperature_fitted_on_validation": 3.0,
      "n_abstention_threshold_calibrated_median_val_confidence": 0.0673113465309143,
      "n_test_coverage_at_threshold": 0.4024390243902439,
      "n_test_accuracy_when_covered": 0.15151515151515152,
      "n_inference_ms_per_sample_test": 0.2980975610049294,
      "n_classes_recall_zero_test": 114,
      "n_ranked_candidates": [
        {
          "experiment": "m16_aprendo_tcn_fromdgi_focal",
          "val_f1": 0.06696200739679001
        }
      ],
      "n_parameters": 96182,
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m16_dgi_tcn_cv0",
    "n_dataset": "dgi",
    "n_classes": 193,
    "n_samples": 2364,
    "n_train": 1798,
    "n_val": 566,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 32,
    "n_best_epoch": 18,
    "n_duration_seconds": 105.9438316822052,
    "n_parameters": 101122,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "ce",
      "cv_fold": 0,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 101122,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_cv0/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_cv0/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.05829912068662061,
      "accuracy": 0.13780918727915195,
      "precision_macro": 0.058577820049053535,
      "recall_macro": 0.054923804028497725,
      "f1_macro": 0.05829912068662061
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_cv1",
    "n_dataset": "dgi",
    "n_classes": 181,
    "n_samples": 2321,
    "n_train": 1510,
    "n_val": 811,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 46,
    "n_best_epoch": 32,
    "n_duration_seconds": 132.44418859481812,
    "n_parameters": 100342,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "ce",
      "cv_fold": 1,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 100342,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_cv1/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_cv1/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.07281898781847429,
      "accuracy": 0.17262638717632553,
      "precision_macro": 0.0803846817957659,
      "recall_macro": 0.06458518359070844,
      "f1_macro": 0.07281898781847429
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_cv2",
    "n_dataset": "dgi",
    "n_classes": 203,
    "n_samples": 2464,
    "n_train": 1814,
    "n_val": 650,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 37,
    "n_best_epoch": 23,
    "n_duration_seconds": 178.6081941127777,
    "n_parameters": 101772,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "ce",
      "cv_fold": 2,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 101772,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_cv2/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_cv2/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.08734130723376636,
      "accuracy": 0.17076923076923076,
      "precision_macro": 0.07971941513806667,
      "recall_macro": 0.07555671043971536,
      "f1_macro": 0.08734130723376636
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_face1092",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 59,
    "n_best_epoch": 45,
    "n_duration_seconds": 234.40120244026184,
    "n_parameters": 164665,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "face1092",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "ce",
      "cv_fold": -1,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 164665,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_face1092/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_face1092/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.04011006984912215,
      "accuracy": 0.12953367875647667,
      "precision_macro": 0.0329374881844511,
      "recall_macro": 0.03417547285539276,
      "f1_macro": 0.04011006984912215
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_finetune_m15",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 47,
    "n_best_epoch": 33,
    "n_duration_seconds": 126.17554497718811,
    "n_parameters": 100537,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": "m15_dgi_tcn_standard",
      "m15_transfer": {
        "source_experiment": "m15_dgi_tcn_standard",
        "n_copied_tensors": 18,
        "n_skipped_tensors": 0,
        "note": "TCN encoder (input_proj+blocks) only; classifier head discarded (different vocab); fine-tune all layers (no freeze in M15)"
      },
      "loss": "ce",
      "cv_fold": -1,
      "lr_override": 0.0003,
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_finetune_m15/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_finetune_m15/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.0782566588306626,
      "accuracy": 0.17357512953367876,
      "precision_macro": 0.060437298209037336,
      "recall_macro": 0.06368231588840856,
      "f1_macro": 0.0782566588306626
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "dgi",
      "winner_experiment": "m16_dgi_tcn_finetune_m15",
      "arch": "tcn",
      "representation": "bodyrel90",
      "loss": "ce",
      "selection_rule": "best validation macro-F1 among eligible M16 runs (vocab>=3, non-CV); test not used",
      "n_test_evaluated_once": true,
      "n_test": 432,
      "n_test_accuracy": 0.1412037037037037,
      "n_test_precision_macro": 0.04108925247327118,
      "n_test_recall_macro": 0.04251681408789532,
      "n_test_f1_macro": 0.05358280468883062,
      "n_test_correct": 61,
      "n_winner_val_macro_f1": 0.0782566588306626,
      "n_temperature_fitted_on_validation": 1.5,
      "n_abstention_threshold_calibrated_median_val_confidence": 0.10424699634313583,
      "n_test_coverage_at_threshold": 0.5208333333333334,
      "n_test_accuracy_when_covered": 0.2,
      "n_inference_ms_per_sample_test": 0.20347430555139673,
      "n_classes_recall_zero_test": 163,
      "n_ranked_candidates": [
        {
          "experiment": "m16_dgi_tcn_finetune_m15",
          "val_f1": 0.0782566588306626
        },
        {
          "experiment": "m16_dgi_tcn_focal",
          "val_f1": 0.07186023552974197
        },
        {
          "experiment": "m16_dgi_tcn_weighted",
          "val_f1": 0.06403354290859659
        },
        {
          "experiment": "m16_dgi_tcn_face1092",
          "val_f1": 0.04011006984912215
        }
      ],
      "n_parameters": 100537,
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m16_dgi_tcn_focal",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 41,
    "n_best_epoch": 27,
    "n_duration_seconds": 113.82379484176636,
    "n_parameters": 100537,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "focal",
      "cv_fold": -1,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_focal/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_focal/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.07186023552974197,
      "accuracy": 0.16580310880829016,
      "precision_macro": 0.06743140112705329,
      "recall_macro": 0.057653481863293075,
      "f1_macro": 0.07186023552974197
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_vocab2",
    "n_dataset": "dgi",
    "n_classes": 274,
    "n_samples": 2109,
    "n_train": 1686,
    "n_val": 423,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 37,
    "n_best_epoch": 23,
    "n_duration_seconds": 113.98442125320435,
    "n_parameters": 106387,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "ce",
      "cv_fold": -1,
      "lr_override": null,
      "vocab_min_train": 2,
      "n_parameters": 106387,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_vocab2/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_vocab2/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06301344072184206,
      "accuracy": 0.14893617021276595,
      "precision_macro": 0.055349190490345486,
      "recall_macro": 0.04281884238184661,
      "f1_macro": 0.06301344072184206
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_dgi_tcn_weighted",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 36,
    "n_best_epoch": 22,
    "n_duration_seconds": 99.39282274246216,
    "n_parameters": 100537,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "bodyrel90",
      "profile": {
        "epochs": 60,
        "batch": 32,
        "lr": 0.001,
        "patience": 14
      },
      "seed": 4242,
      "augment": false,
      "balanced": false,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "loss": "weighted",
      "cv_fold": -1,
      "lr_override": null,
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m16_dgi_tcn_weighted/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_dgi_tcn_weighted/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06403354290859659,
      "accuracy": 0.12435233160621761,
      "precision_macro": 0.06988250276293755,
      "recall_macro": 0.05297766965744654,
      "f1_macro": 0.06403354290859659
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m16_shared30_multitask",
    "n_dataset": "dgi+aprendo_shared30",
    "n_classes": 30,
    "n_samples": 1079,
    "n_train": 822,
    "n_val": 257,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 60,
    "n_best_epoch": null,
    "n_duration_seconds": 90.29570889472961,
    "n_parameters": 92607,
    "n_version": "M16",
    "n_model_version": "M16",
    "n_seed": 4242,
    "n_config": {
      "shared30_multitask": true
    },
    "n_checkpoint": "checkpoints/m16_shared30_multitask/checkpoint_best.pt",
    "n_scaler": "checkpoints/m16_shared30_multitask/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.19490192661721595,
      "accuracy": 0.3144505160898603,
      "precision_macro": 0.0,
      "recall_macro": 0.0,
      "f1_macro": 0.19490192661721595
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  }
]
```

**Stop:** M16 cerrado con limitación identificada (varianza entre historias + supervisión por token insuficiente; rostro y pérdidas no rescatan). Sin APK ni artículo; sin inicio automático de la siguiente fase.
