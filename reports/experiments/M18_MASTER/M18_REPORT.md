# M18 MASTER REPORT

**Status:** `INTEGRAL_TRAINING_EXECUTED_DATA_LIMITED` — todos los bloques ejecutables entrenados y evaluados con rigor; continuo y traducción con resultados pobres por límites de datos demostrados, sin invenciones. Sin APK.

## 1. Inventario y utilización (§3–§4)

Ver `manifests/utilization_manifest.csv` + `results/inventory.json` (M14, recomputado). **PUCP305 excluido definitivamente** (corrupto: tamaño/MD5/ZIP no coinciden; sin uso indirecto). Sesiones (4 vídeos sin etiquetas): pool SSL sin etiquetas, no supervisado. FAHXZY: derivado, no independiente, no entrenado. ASL_dynamic: 300 AVI → **297 únicos** por SHA256 (3 duplicados excluidos) extraídos a keypoints; SignAlphaSet 26,000 (congelado M17, sin reentrenar).

## 2. Preentrenamiento SSL (Bloque B)

Masked keypoint modeling (TCN + decoder lineal, máscara 40% de frames) sobre 2,680 secuencias train LSP: **MSE val 0.1721** (época 40). Fine-tuning posterior **no mejoró** lo aislado (DGI val 0.0720 vs 0.0774 scratch-M15; Aprendo 0.0330 vs 0.0664) ni lo continuo (CER val 1.0): resultado negativo medido del SSL con este protocolo.

## 3. Reconocimiento aislado LSP (Bloque C)

| Modelo | Val F1 | Test (una vez) |
|---|---:|---|
| DGI TCN SSL-init (184 clases) | 0.0720 | acc 0.1111 · F1 0.0419 |
| DGI TCN ganador M15/M16 (congelado M17) | 0.0774/0.0783 | F1 0.0536 (M16) |
| Aprendo TCN SSL-init (117 clases) | 0.0330 | acc 0.0488 · F1 0.0254 |
| Aprendo ganador M16 (congelado M17) | 0.0670 | F1 0.0314 |

El SSL-init **no** reemplaza a los congelados M17.

## 4. Reconocimiento continuo (Bloque D)

Transformer-CTC y TCN-CTC-SSLinit sobre referencias completas M13 (252 train): val CER completo **1.0000** en ambos (sin emergencia en 31 épocas efectivas); ganador por desempate filtrado (TCN-SSL, CER filtrado val 1.0259): **test CER completo 1.0000** (n=11, exactitud 0). Sin reconocimiento continuo generalizable: la limitación (supervisión por token/fuente) persiste tras SSL y nueva arquitectura.

## 5. Representación lingüística (Bloque E)

`src/linguistic_representation.py`: estructura observable (orden, repeticiones, deletreos, compuestos, OOV) sin reglas inventadas; 222 representaciones en `corpus/linguistic_representations.jsonl`. Decisiones gramaticales marcadas `REQUIRES_LSP_VALIDATION`.

## 6. Traducción bidireccional (Bloques F/G)

Corpus paralelo verificado: 222 pares (SRT_SENTENCE español × glosas SRT_SIGN dentro del intervalo; train 155/val 32/test 35). Transformer seq2seq por dirección:

| Dirección | Val BLEU (best) | Test BLEU | Test chrF |
|---|---:|---:|---:|
| LSP→ES | 0.1445 | **0.1558** | 0.1260 |
| ES→LSP | 0.2519 | **0.2196** | 0.1230 |

BLEU con suavizado por oración. Modelo entrenado y evaluable, pero con corpus útil diminuto: **no** es traducción utilizable ni está validado por personas (§12).

## 7. Generación visual (Bloque H)

Planner por recuperación sobre biblioteca de clips existentes (índice: 1,420 glosas / 5,965 clips DGI+Aprendo): planifica secuencias con cortes duros y estado FOUND/MISSING por glosa (`src/sign_planner.py`, demo en `results/sign_generation_plan_demo.json`). **Sin modelo de generación entrenado** (sin supervisión de transiciones) y sin validación LSP: no se presenta como LSP correcto.

## 8. Rama ASL (Bloque I)

- ASL_dynamic TCN (nuevo): val F1 0.8736, **test acc 0.9677 · F1 0.9667** (n=62, split estratificado aleatorio sin metadatos de fuente).
- SignAlphaSet congelado M17 (sin reentrenar). Rama ASL separada en todo momento.

## 9. Exportación (§11, sin reemplazar M17)

`models/final/lsp/isolated/{dgi156,aprendo}_sslinit/`, `lsp/continuous/tcn_ctc_sslinit/`, `lsp/linguistic/`, `lsp/translation_to_spanish/`, `lsp/translation_to_lsp/`, `lsp/sign_generation/`, `asl/continuous/asl_dynamic_tcn/` — cada uno con model/config/vocab/metrics/metadata/dataset_manifest y SHA256 en el `MANIFEST.sha256` global regenerado (84 entradas; directorios M17 intactos).

## 10. Dashboard (§8)

`http://127.0.0.1:8770/` (adaptado de M14–M16 sin modificarlos): estado por época, curvas loss/F1 (y CER/BLEU en history de runs continuos/traducción), ETA, mejor checkpoint y controles iniciar/pausar/reanudar/detener verificados. CPU real (sin GPU en este entorno).

## 11. Verificación

- Suite M18: **17/17 OK** (cachés, corpus paralelo, planner, checkpoints de todo tipo incl. greedy de traducción, hashes de exports, API dashboard).
- Originales vs snapshot: **3,830/3,830 sin cambios** (`results/M18_ORIGINAL_ARTIFACT_INTEGRITY_CHECK.json`).
- Reproducir: `src/prep_m18.py` → `training/train_ssl_m18.py` → `training/train_isolated_m18.py ...` → `training/train_continuous_m18.py` → `training/train_translate_m18.py` → `src/linguistic_representation.py` → `src/sign_planner.py` → `evaluation/evaluate_m18.py` → `src/export_m18.py` → `tests/run_m18_checks.py`.

## 12. Limitaciones reales y bloqueos

1. **Continuo**: sin generalización a historias retenidas en 3 protocolos (M11/M12/M13) + 2 arquitecturas nuevas e init SSL en M18. Bloqueo: supervisión temporal por token insuficiente y sin verificación humana de fronteras.
2. **Traducción**: corpus paralelo útil de 155 pares train; BLEU pobre y sin evaluación humana (exigible en §12 para declarar capacidad).
3. **Generación**: solo recuperación de clips con cortes; sin modelo de movimiento ni validación.
4. **Datos**: PUCP305 excluido definitivamente; Sesiones sin etiquetas (solo SSL futuro); FAHXZY derivado no independiente; ASL_dynamic sin orden verificable más allá del decode secuencial del AVI.
5. Sin signer_id verificado en ninguna fuente LSP: ninguna generalización por signante puede afirmarse.

**Stop:** programa integral ejecutado hasta donde los datos permiten; componentes entrenados vs bloqueados quedan demostrados arriba, sin invención. No se inicia la siguiente fase.
