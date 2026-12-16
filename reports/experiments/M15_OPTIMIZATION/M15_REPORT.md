# M15 OPTIMIZATION REPORT (breve)

**Status:** `OPTIMIZATION_EXECUTED_NO_GENERALIZATION_BREAKTHROUGH` — 11 entrenamientos LSP reales con ablación de representación, arquitecturas nuevas, aumento/balanceo/scheduler y transferencia medida; ganadores evaluados una vez en test. Sin APK ni artículo.

## Datos (reprocesado, §2)

- Vocabulario ≥3 en train (vs ≥5 en M14): DGI 184 clases / 2324 utilizables (0.631 de 3,684); Aprendo 117 clases / 1478 (0.648 de 2,281).
- Duplicados exactos entre splits: **0 grupos** en ambos corpora (hash de features; sin exclusiones necesarias).
- Compatibilidad DGI↔Aprendo (intersección exacta plegada a mayúsculas): 30 glosas; sin fusionar etiquetas por similitud para entrenar (solo las transferencias de encoder medidas abajo).
- PUCP305 sigue inválido (recomputado en M14: tamaño/MD5/ZIP), Sesiones sin etiquetas, FAHXZY derivado: 0 utilizables nuevos. ASL_dynamic sin secuencias verificadas (adaptador M1); SignAlphaSet no reentrenada (ya 1.0 en M14) y nunca mezclada con LSP.

## Entrenamientos (val = historias/fuente retenidas; selección solo por val)

| experimento | arch/repr | aug+bal | val F1 | best ep |
|---|---|---|---|---|
| m15_aprendo_cnnbilstm_bodyrel90_standard | cnnbilstm/bodyrel90 | sí | 0.043938 | 23 |
| m15_aprendo_tcn_bodyrel90_standard | tcn/bodyrel90 | sí | 0.062153 | 18 |
| m15_aprendo_tcn_fromdgi | tcn/bodyrel90 | sí | 0.066384 | 28 |
| m15_dgi_cnnbilstm_bodyrel90_standard | cnnbilstm/bodyrel90 | sí | 0.039453 | 36 |
| m15_dgi_tcn_bodyrel90_extended | tcn/bodyrel90 | sí | 0.063346 | 33 |
| m15_dgi_tcn_bodyrel90_standard | tcn/bodyrel90 | sí | 0.061901 | 37 |
| m15_dgi_tcn_fromaprendo | tcn/bodyrel90 | sí | 0.058554 | 22 |
| m15_dgi_tcn_hands156_standard | tcn/hands156 | sí | 0.035723 | 42 |
| m15_dgi_tcn_standard | tcn/bodyrel90 | no | 0.077358 | 18 |
| m15_dgi_tcn_velocity180_standard | tcn/velocity180 | sí | 0.045121 | 24 |
| m15_dgi_transformer_bodyrel90_standard | transformer/bodyrel90 | sí | 0.042478 | 15 |

Hallazgos: (1) **bodyrel90 > hands156 (0.036) > velocity180 (0.045)** en DGI — la pose absoluta y la velocidad empeoran con historias nuevas; (2) CNN+BiLSTM (0.040) y Transformer ligero (0.042) no superan al TCN; (3) **aumento+balanceo empeoró** validación DGI (0.062 con ellos vs 0.077 sin ellos, run lanzado desde el dashboard); (4) transferencia DGI→Aprendo +0.004 val F1 (marginal), Aprendo→DGI −0.003 (perjudicial); (5) extendido 100 ep ≈ standard (0.0633 vs 0.0619 con aumento).

## Ganadores: test único + calibración (temperatura y umbral solo de validación)

| dataset | ganador | test n | test acc | test F1 | val F1 | T | cobertura@thr | acc cubierto |
|---|---|---|---|---|---|---|---|---|
| aprendo | m15_aprendo_tcn_fromdgi | 82 | 0.04878 | 0.030128 | 0.066384 | 3 | 0.463 | 0.1053 |
| dgi | m15_dgi_tcn_standard | 432 | 0.111111 | 0.043645 | 0.077358 | 1.5 | 0.509 | 0.1864 |

Comparación honesta: M15 usa 184/117 clases (vs 99/71 en M14), por lo que los F1 no son directamente comparables con M14/M10; dentro de M15 la comparación es válida (mismos splits/vocabulario). No hay generalización por signante (sin signer_id). Confianzas calibradas por temperatura en validación; la cobertura al umbral predefinido se reporta sin maquillar el F1 global.

## Continuo (§7)

Sin supervisión temporal nueva y válida más allá de M12/M13 → **no** se repitió CTC. Módulo continuo M13 intacto.

## Dashboard

M15 dashboard en `http://127.0.0.1:8770/` (adaptado de M14 sin modificar M14): estado por época, curvas, controles iniciar/pausar/reanudar/detener verificados (el ganador DGI se lanzó desde el dashboard).

## Verificación

- Suite M15: **20/20 OK** (prep, duplicados, vocabulario, 11 checkpoints con inferencia a 16/32/48 frames, scalers recomputados diff 0.0, API dashboard).
- Originales vs snapshot: `3830/3830` sin cambios; parciales M15 `0`; checkpoints+scalers `11/11`.
- Reproducir: `src/prep_m15.py` → `training/train_m15.py --dataset {dgi|aprendo} --arch {tcn|bilstm|cnnbilstm|transformer} --representation {bodyrel90|hands156|velocity180} [--augment --balanced --init-from EXP]` → `evaluation/evaluate_winners_m15.py` → `tests/run_m15_checks.py`.

## Appendix — campos por experimento

```json
[
  {
    "n_experiment": "m15_aprendo_cnnbilstm_bodyrel90_standard",
    "n_dataset": "aprendo",
    "n_classes": 117,
    "n_samples": 1396,
    "n_train": 1174,
    "n_val": 222,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 37,
    "n_best_epoch": 23,
    "n_duration_s": 37.58582282066345,
    "n_duration_seconds": 37.58582282066345,
    "n_parameters": 110517,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "aprendo",
      "branch": "LSP",
      "arch": "cnnbilstm",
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 110517,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_aprendo_cnnbilstm_bodyrel90_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_aprendo_cnnbilstm_bodyrel90_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.043938149972632734,
      "accuracy": 0.07207207207207207,
      "precision_macro": 0.05982905982905983,
      "recall_macro": 0.027675505880634083,
      "f1_macro": 0.043938149972632734
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_aprendo_tcn_bodyrel90_standard",
    "n_dataset": "aprendo",
    "n_classes": 117,
    "n_samples": 1396,
    "n_train": 1174,
    "n_val": 222,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 32,
    "n_best_epoch": 18,
    "n_duration_s": 37.23164176940918,
    "n_duration_seconds": 37.23164176940918,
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 96182,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_aprendo_tcn_bodyrel90_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_aprendo_tcn_bodyrel90_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06215267290848687,
      "accuracy": 0.08558558558558559,
      "precision_macro": 0.05598290598290598,
      "recall_macro": 0.047673314339980996,
      "f1_macro": 0.06215267290848687
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_aprendo_tcn_fromdgi",
    "n_dataset": "aprendo",
    "n_classes": 117,
    "n_samples": 1396,
    "n_train": 1174,
    "n_val": 222,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 42,
    "n_best_epoch": 28,
    "n_duration_s": 52.13891863822937,
    "n_duration_seconds": 52.13891863822937,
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
      "vocab_min_train": 3,
      "n_parameters": 96182,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_aprendo_tcn_fromdgi/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_aprendo_tcn_fromdgi/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06638449147616252,
      "accuracy": 0.14414414414414414,
      "precision_macro": 0.053690137023470356,
      "recall_macro": 0.05799396681749622,
      "f1_macro": 0.06638449147616252
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "aprendo",
      "winner_experiment": "m15_aprendo_tcn_fromdgi",
      "arch": "tcn",
      "representation": "bodyrel90",
      "selection_rule": "best validation macro-F1 among M15 candidates of this dataset (test not used)",
      "n_test_evaluated_once": true,
      "n_test": 82,
      "n_test_accuracy": 0.04878048780487805,
      "n_test_precision_macro": 0.015262515262515262,
      "n_test_recall_macro": 0.017094017094017096,
      "n_test_f1_macro": 0.03012820512820513,
      "n_test_correct": 4,
      "n_winner_val_macro_f1": 0.06638449147616252,
      "n_temperature_fitted_on_validation": 3.0,
      "n_val_nll_at_temperature": 4.363740921020508,
      "n_abstention_threshold_calibrated_median_val_confidence": 0.05337142199277878,
      "n_test_coverage_at_threshold": 0.4634146341463415,
      "n_test_accuracy_when_covered": 0.10526315789473684,
      "n_inference_ms_per_sample_test": 0.2996487805276269,
      "n_classes_recall_zero_test": 114,
      "n_ranked_candidates": [
        {
          "experiment": "m15_aprendo_tcn_fromdgi",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.06638449147616252,
          "n_best_epoch": 28
        },
        {
          "experiment": "m15_aprendo_tcn_bodyrel90_standard",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.06215267290848687,
          "n_best_epoch": 18
        },
        {
          "experiment": "m15_aprendo_cnnbilstm_bodyrel90_standard",
          "arch": "cnnbilstm",
          "representation": "bodyrel90",
          "val_f1": 0.043938149972632734,
          "n_best_epoch": 23
        }
      ],
      "n_parameters": 96182,
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m15_dgi_cnnbilstm_bodyrel90_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 50,
    "n_best_epoch": 36,
    "n_duration_s": 69.78634905815125,
    "n_duration_seconds": 69.78634905815125,
    "n_parameters": 119160,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "cnnbilstm",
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 119160,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_cnnbilstm_bodyrel90_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_cnnbilstm_bodyrel90_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.03945332184047222,
      "accuracy": 0.06476683937823834,
      "precision_macro": 0.053856107660455475,
      "recall_macro": 0.0385561647861419,
      "f1_macro": 0.03945332184047222
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_tcn_bodyrel90_extended",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 100,
    "n_epochs_run": 53,
    "n_best_epoch": 33,
    "n_duration_s": 154.2042315006256,
    "n_duration_seconds": 154.2042315006256,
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
        "epochs": 100,
        "batch": 32,
        "lr": 0.001,
        "patience": 20
      },
      "seed": 4242,
      "augment": true,
      "balanced": true,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_bodyrel90_extended/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_bodyrel90_extended/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06334603236701139,
      "accuracy": 0.10880829015544041,
      "precision_macro": 0.07169981286829112,
      "recall_macro": 0.04808508060081287,
      "f1_macro": 0.06334603236701139
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_tcn_bodyrel90_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 51,
    "n_best_epoch": 37,
    "n_duration_s": 86.60974764823914,
    "n_duration_seconds": 86.60974764823914,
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
      "augment": true,
      "balanced": true,
      "scheduler": "cosine",
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_bodyrel90_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_bodyrel90_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.06190139833470405,
      "accuracy": 0.10362694300518134,
      "precision_macro": 0.05826000690131125,
      "recall_macro": 0.05230668533729174,
      "f1_macro": 0.06190139833470405
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_tcn_fromaprendo",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 36,
    "n_best_epoch": 22,
    "n_duration_s": 93.63133955001831,
    "n_duration_seconds": 93.63133955001831,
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
      "augment": true,
      "balanced": true,
      "scheduler": "cosine",
      "init_from": "m15_aprendo_tcn_bodyrel90_standard",
      "m15_transfer": {
        "source_experiment": "m15_aprendo_tcn_bodyrel90_standard",
        "n_copied_tensors": 18,
        "n_skipped_tensors": 0,
        "note": "TCN encoder (input_proj+blocks) only; classifier head discarded (different vocab); fine-tune all layers (no freeze in M15)"
      },
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_fromaprendo/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_fromaprendo/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.05855378872011495,
      "accuracy": 0.08808290155440414,
      "precision_macro": 0.06959109730848861,
      "recall_macro": 0.051512446363704945,
      "f1_macro": 0.05855378872011495
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_tcn_hands156_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 56,
    "n_best_epoch": 42,
    "n_duration_s": 98.00618147850037,
    "n_duration_seconds": 98.00618147850037,
    "n_parameters": 104761,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "hands156",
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 104761,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_hands156_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_hands156_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.03572284116992797,
      "accuracy": 0.06735751295336788,
      "precision_macro": 0.03217636831767266,
      "recall_macro": 0.03348458328792997,
      "f1_macro": 0.03572284116992797
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_tcn_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 32,
    "n_best_epoch": 18,
    "n_duration_s": 62.78537464141846,
    "n_duration_seconds": 62.78537464141846,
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
      "vocab_min_train": 3,
      "n_parameters": 100537,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.07735758889061868,
      "accuracy": 0.18393782383419688,
      "precision_macro": 0.0625683352145066,
      "recall_macro": 0.06660469821940074,
      "f1_macro": 0.07735758889061868
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": {
      "dataset": "dgi",
      "winner_experiment": "m15_dgi_tcn_standard",
      "arch": "tcn",
      "representation": "bodyrel90",
      "selection_rule": "best validation macro-F1 among M15 candidates of this dataset (test not used)",
      "n_test_evaluated_once": true,
      "n_test": 432,
      "n_test_accuracy": 0.1111111111111111,
      "n_test_precision_macro": 0.036092161603670556,
      "n_test_recall_macro": 0.03862647491079985,
      "n_test_f1_macro": 0.0436453146458742,
      "n_test_correct": 48,
      "n_winner_val_macro_f1": 0.07735758889061868,
      "n_temperature_fitted_on_validation": 1.5,
      "n_val_nll_at_temperature": 4.258260726928711,
      "n_abstention_threshold_calibrated_median_val_confidence": 0.09618809819221497,
      "n_test_coverage_at_threshold": 0.5092592592592593,
      "n_test_accuracy_when_covered": 0.18636363636363637,
      "n_inference_ms_per_sample_test": 0.19609837963125082,
      "n_classes_recall_zero_test": 164,
      "n_ranked_candidates": [
        {
          "experiment": "m15_dgi_tcn_standard",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.07735758889061868,
          "n_best_epoch": 18
        },
        {
          "experiment": "m15_dgi_tcn_bodyrel90_extended",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.06334603236701139,
          "n_best_epoch": 33
        },
        {
          "experiment": "m15_dgi_tcn_bodyrel90_standard",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.06190139833470405,
          "n_best_epoch": 37
        },
        {
          "experiment": "m15_dgi_tcn_fromaprendo",
          "arch": "tcn",
          "representation": "bodyrel90",
          "val_f1": 0.05855378872011495,
          "n_best_epoch": 22
        },
        {
          "experiment": "m15_dgi_tcn_velocity180_standard",
          "arch": "tcn",
          "representation": "velocity180",
          "val_f1": 0.04512077380668086,
          "n_best_epoch": 24
        },
        {
          "experiment": "m15_dgi_transformer_bodyrel90_standard",
          "arch": "transformer",
          "representation": "bodyrel90",
          "val_f1": 0.042478189004047665,
          "n_best_epoch": 15
        },
        {
          "experiment": "m15_dgi_cnnbilstm_bodyrel90_standard",
          "arch": "cnnbilstm",
          "representation": "bodyrel90",
          "val_f1": 0.03945332184047222,
          "n_best_epoch": 36
        },
        {
          "experiment": "m15_dgi_tcn_hands156_standard",
          "arch": "tcn",
          "representation": "hands156",
          "val_f1": 0.03572284116992797,
          "n_best_epoch": 42
        }
      ],
      "n_parameters": 100537,
      "n_label_status": "PROVISIONAL_UNVERIFIED",
      "n_discard_original": 0
    }
  },
  {
    "n_experiment": "m15_dgi_tcn_velocity180_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 38,
    "n_best_epoch": 24,
    "n_duration_s": 69.46317219734192,
    "n_duration_seconds": 69.46317219734192,
    "n_parameters": 106297,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "tcn",
      "representation": "velocity180",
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 106297,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_tcn_velocity180_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_tcn_velocity180_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.04512077380668086,
      "accuracy": 0.08290155440414508,
      "precision_macro": 0.04883109040717736,
      "recall_macro": 0.04374811679231016,
      "f1_macro": 0.04512077380668086
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  },
  {
    "n_experiment": "m15_dgi_transformer_bodyrel90_standard",
    "n_dataset": "dgi",
    "n_classes": 184,
    "n_samples": 1892,
    "n_train": 1506,
    "n_val": 386,
    "n_test": 0,
    "n_epochs": 60,
    "n_epochs_run": 29,
    "n_best_epoch": 15,
    "n_duration_s": 63.43441081047058,
    "n_duration_seconds": 63.43441081047058,
    "n_parameters": 54472,
    "n_version": "M15",
    "n_model_version": "M15",
    "n_seed": 4242,
    "n_config": {
      "dataset": "dgi",
      "branch": "LSP",
      "arch": "transformer",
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
      "init_from": null,
      "m15_transfer": null,
      "vocab_min_train": 3,
      "n_parameters": 54472,
      "device": "cpu"
    },
    "n_checkpoint": "checkpoints/m15_dgi_transformer_bodyrel90_standard/checkpoint_best.pt",
    "n_scaler": "checkpoints/m15_dgi_transformer_bodyrel90_standard/scaler_train_only.npz",
    "n_metric": {
      "n_best_val_macro_f1": 0.042478189004047665,
      "accuracy": 0.05958549222797927,
      "precision_macro": 0.04511967501097936,
      "recall_macro": 0.040804002760524496,
      "f1_macro": 0.042478189004047665
    },
    "n_result": "VALIDATED_CANDIDATE",
    "n_discard_original": 0,
    "n_winner_test": null
  }
]
```

**Stop:** M15 ejecutado sin APK ni artículo; sin inicio automático de la siguiente fase.
