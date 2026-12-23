# Revisión mayor — trabajo nuevo ejecutado (2026-12-23)

## 1. Módulos reconstruidos (la limpieza los había borrado)

| Archivo | Reconstruido desde | Verificación |
|---|---|---|
| `src/preprocessing.py` | Notebook raíz + port Android | — |
| `reports/experiments/M5_EFFICIENT_LSP_MODELS/src/models/tcn.py` | Grafo ONNX embarcado + checkpoint final | Logits vs ONNX: dif. máx. 8,3×10⁻⁷; 90.592 parámetros |
| `reports/experiments/M6_SEQUENTIAL_LSP/src/data/dgi_data.py` | `Preprocessing.kt` (Android) | Formas correctas; semilla 4242 recomputa F1 test 0,9667 exacto |
| `reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/training.py` (`metric_bundle`) | CSVs históricos | Idéntico a sklearn en prueba aleatoria |
| `reports/experiments/M1_MODEL_DEVELOPMENT/m1_src/datasets.py` (`SignAlphaSetAdapter`) | Caché 96px verificada | Splits 18.200/3.900/3.900 |

## 2. Entrenamientos multi-semilla (configuración congelada; sin reselección por test)

Semillas: 4242 (original), 42, 123, 2024, 7. El modelo embarcado sigue siendo el seleccionado por validación (4242).

### CNN robusta M19 (Dataset A, test n=3.900)

| Semilla | Mejor época | Val F1 | Test ajustado | Test holgado |
|---:|---:|---:|---:|---:|
| 4242 | 7 | 0,9997 | 0,9992 | 0,9895 |
| 42 | 13 | 0,9997 | 0,9997 | 0,9967 |
| 123 | 12 | 1,0000 | 0,9997 | 0,9964 |
| 2024 | 12 | 0,9997 | 0,9997 | 0,9961 |
| 7 | 12 | 1,0000 | 1,0000 | 0,9979 |
| **Media ± DE** | — | **0,9998 ± 0,0001** | **0,9997 ± 0,0003** | **0,9953 ± 0,0033** |

### TCN dinámica M18 (Dataset B; validación n=29, test n=62 = 2/clase)

| Semilla | Mejor época | Val F1 | Test F1 | Test acc |
|---:|---:|---:|---:|---:|
| 4242 | 12 | 0,8736 | 0,9667 | 0,9677 |
| 42 | 10 | 0,8065 | 0,9656 | 0,9677 |
| 123 | 13 | 0,8925 | 0,9828 | 0,9839 |
| 2024 | 14 | 0,8065 | 0,9828 | 0,9839 |
| 7 | 14 | 0,8495 | 0,9656 | 0,9677 |
| **Media ± DE** | — | **0,8457 ± 0,0389** | **0,9727 ± 0,0092** | **0,9742 ± 0,0088** |

(La varianza de validación es alta porque n=29 con 29/31 clases representadas.)

## 3. Calibración (temperatura ajustada solo en validación)

| Modelo | T (validación) | ECE test antes → después | Brier antes → después | NLL antes → después |
|---|---:|---:|---:|---:|
| CNN (test ajustado) | 0,3182 | 0,0420 → 0,0009 | 0,0060 → 0,0007 | 0,0449 → 0,0014 |
| CNN (test holgado) | 0,3182 | 0,0787 → 0,0032 | 0,0322 → 0,0152 | 0,1099 → 0,0289 |
| TCN (test) | 0,9292 | 0,1620 → 0,1151 | 0,0810 → 0,0709 | 0,2281 → 0,1926 |

La calibración dinámica sigue siendo deficiente (ECE 0,115): se declara, no se oculta.
Las temperaturas se aplican en la APK v6.13 vía `temperature` de cada config ONNX.

## 4. Auditoría de duplicados

- Estático (caché 96px, 26.000 imágenes): **0 grupos de duplicados exactos** (SHA-256).
- Dinámico (297 clips únicos por SHA-256): el aHash perceptual de frame completo
  se satura con el fondo negro (2.225 pares ≤8/64 bits, 1.851 de distinta clase) →
  no informativo; se reporta como tal. La unidad de partición es el clip completo.

## 5. App v6.13 (mejoras)

- Abstención de fusión explícita (`aslFusionAbstains`, test unitario `AslFusionTest`):
  si ambos modelos están bajo 0,30 se muestra “sin evidencia suficiente” con ambos %.
- Temperaturas de validación aplicadas (CNN 0,3182; TCN 0,9292).
- APK: `android/LSPConnect-v6.13-debug.apk`, SHA-256
  `696CE5DE64348848DFAD00C10034DE62A762B3182B74A445FFB0BD56E0F63223` (build debug).

## 6. Lo que NO se hizo (honesto)

- Sin signantes nuevos (los datasets no etiquetan persona): la generalización sigue sin probar.
- Sin reanotación humana (`label_verified=false` se mantiene; sin κ inventado).
- Sin estudio de usabilidad con usuarios ASL; sin medición multiusuario del teléfono.
- Sin vídeos web raspados: la ruta externa legal es MS-ASL/WLASL bajo sus términos
  (ver `PLAN_DATOS_EXTERNOS.md`). No existe una “lengua internacional” única entrenable.
