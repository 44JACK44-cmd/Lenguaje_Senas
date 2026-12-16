# M19 MASTER TRAINING REPORT

**Status:** `INTEGRAL_PROGRAM_EXECUTED_DATA_LIMITED` — matriz ejecutada por bloques con modelos reales en todas las tareas compatibles; continuo/traducción/generación entrenados pero sin capacidad utilizable demostrada (límites de datos cuantificados). Sin APK.

## A–E. Datasets, utilización y matriz

Matriz completa en `manifests/utilization_matrix.csv`. Resumen: DGI 3,684 PKL (aislado 2,324 / continuo 821 / SSL 2,161train), Aprendo 2,281 PKL (1,478 / 520 / 1,470), PUCP305 **excluido definitivamente** (corrupto recomputado), Sesiones 3 MP4 → 60 ventanas SSL (FLV duplicado excluido), FAHXZY 38/38 íntegros únicos → 38 secuencias SSL (etiqueta de filename solo candidata provisional: prefijo≠stem en 21/38; **no** supervisado), SignAlphaSet 26,000 (congelado M17 + ResNet M19), ASL_dynamic 297 únicos (3 duplicados SHA256 excluidos). Cada archivo contribuye a ≥1 tarea compatible o queda con motivo registrado.

## F–H. Arquitecturas ejecutadas (con épocas)

| Bloque | Experimento | Épocas (best) | Val | Test (una vez) |
|---|---|---:|---|---|
| SSL masked (M18, baseline) | TCN-MAE | 40 | MSE 0.1721 | — (sin test) |
| SSL contrastivo | TCN InfoNCE + Sesiones/FAHXZY | 30 (28) | loss 1.774 | — |
| Aislado DGI | TemporalCNN | 60 (56) | F1 0.0673 | no (no supera incumbente) |
| Aislado DGI | Conformer | 37 (23) | F1 0.0575 | no |
| Aislado DGI | TCN contrastive-init | 42 (28) | F1 0.0635 | no |
| Aislado Aprendo | TemporalCNN | 30 (16) | F1 0.0459 | no |
| Aislado Aprendo | TCN contrastive-init | 46 (32) | F1 0.0607 | no |
| Cont. LSP | Conformer-CTC | 31 (1) | CER 1.0000 | no (no ganador) |
| Cont. LSP | CNN+BiLSTM-CTC | 31 (1) | CER 1.0000 | no |
| Cont. LSP | Seq2Seq atención | 33 (3) | CER 0.9355 | **CER 1.1875** (n=11) |
| Trad. LSP→ES | Transformer (M18) | — | BLEU 0.1445 | BLEU 0.1558 |
| Trad. LSP→ES | BiLSTM-atención | ~68 (43) | BLEU 0.1440 | BLEU 0.1433 |
| Trad. LSP→ES | Transformer +30 pares voz | ~77 (52) | BLEU 0.1629 | BLEU 0.1509 |
| Trad. ES→LSP | Transformer (M18) | — | BLEU 0.2519 | BLEU 0.2196 |
| Trad. ES→LSP | BiLSTM-atención | 31 (6) | BLEU 0.2329 | BLEU 0.2056 |
| Generación | GRU pose condicional | 30 (29) | MSE 0.1160 (baseline media 0.8760) | no test (recon. teacher-forced) |
| ASL aislado | ResNet SignAlphaSet | 8 (2) | F1 1.0000 | **F1 0.9997** |
| ASL dinámico | TCN (M18, sin repetir) | 26 (12) | F1 0.8736 | F1 0.9667 (M18) |

## I–P. Resultados por tarea

- **Aislado LSP:** ningún candidato M19 supera a los congelados M17 (DGI val 0.0783/test 0.0536; Aprendo 0.0670/0.0314). SSL (masked M18 y contrastivo M19) no transfiere mejora.
- **Continuo LSP:** las 3 arquitecturas nuevas no emiten referencias correctas en validación retenida (mejor Seq2Seq: 2/31 tokens); test CER 1.1875. Latencia despreciable pero sin reconocimiento útil.
- **SSL:** masked y contrastivo entrenan (loss decreciente) sin mejora downstream medible.
- **Lingüística:** módulo estructurado M18 reutilizado/exportado; sin gramática inventada ni validación competente.
- **Traducción:** corpus paralelo real de 222 pares (+30 voz solo-train para el Transformer expandido, sin mejorar test). BLEU/chrF pobres en ambas direcciones; sin evaluación humana (§12 no cumplido para declarar capacidad).
- **Generación:** modelo GRU de reconstrucción de poses (MSE val 0.116 vs 0.876 baseline de media) + planner de recuperación M18. No es generación validada de LSP.
- **ASL:** ResNet 0.9997 test (split aleatorio por clase); ASL_dynamic 0.9667 (M18). Rama independiente siempre.

## Q. Comparación M17/M18/M19

Ninguna tarea cambia de conclusión entre fases: aislado LSP incumbentes M16/M17 siguen ganando; continuo sigue sin generalizar (ahora también con Conformer/CNN-BiLSTM/Seq2Seq-atención y SSL); traducción sigue experimental con corpus diminuto; ASL sigue en techo por su split. M19 aporta: contraste SSL nuevo, FAHXZY/Sesiones incorporados a SSL, ASL_dynamic extraído y entrenado, ResNet ASL, generación condicional y corpus paralelo ampliado +30.

## R–S. Checkpoints, exportaciones y dashboard

- `models/final/m19/lsp/{isolated,continuous,linguistic,translation_to_spanish,translation_to_lsp,sign_generation}` y `asl/isolated/signalpha_resnet/` con config/vocab/metrics/metadata/dataset_manifest + SHA256 (manifiesto global 177 entradas; dirs M17 intactos).
- Dashboard M19 en `http://127.0.0.1:8770/` con estados de los 14 runs M19 y controles verificados.

## T. Pruebas de inferencia

Suite **20/20 OK**: cargas de checkpoints de todas las familias (aislado/continuo/traducción/ResNet/generación) con decodificación greedy real, hashes de exportaciones, API dashboard.

## U–V. Limitaciones y modelos por estado

**Listos (congelados/experimentales utilizables como baseline):** DGI/Aprendo aislados M17, SignAlphaSet M17, ASL_dynamic M18, ResNet M19 (ASL).
**Experimentales (entrenados, sin capacidad demostrada):** continuo Seq2Seq M19, traducciones M18/M19, generación GRU M19, SSL masked/contrastivo, aislados SSL-init/contrastive M18/M19.
**Bloqueados por datos:** PUCP305 (corrupto, exclusión definitiva), Sesiones supervisado (sin etiquetas), FAHXZY supervisado (etiqueta no defendible), traducción utilizable (faltan pares: hacen falta órdenes de magnitud más de pares verificados + evaluación humana), generación validada (sin supervisión de transiciones ni validación LSP), cualquier afirmación de generalización por signante (sin signer_id).

## Verificación

- Originales vs snapshot: **3,830/3,830 sin cambios** (`results/M19_ORIGINAL_ARTIFACT_INTEGRITY_CHECK.json`); 13 checkpoints verificados (SSL/contraste guardan `encoder_best.pt`, traducción sin scaler por diseño).
- Reproducir: `src/prep_m19.py` → `training/train_contrastive_m19.py` → `training/train_isolated_m19.py ...` → `training/train_continuous_m19.py` → `training/train_translate_m19.py` → ASL/generación (`train_asl_resnet_m19.py`, `train_generation_m19.py`) → `evaluation/evaluate_continuous_m19.py` → `src/export_m19.py` → `tests/run_m19_checks.py`.

**Stop:** programa integral ejecutado hasta el límite real de los datos. No se inicia la siguiente fase ni el APK.
