# Proyecto_Lenguaje_Senas — LSP Connect (ASL-only)

Aplicación Android de reconocimiento y producción bidireccional de **lengua de señas americana
(ASL · EE. UU. ↔ español)**, construida sobre los dos recursos del conjunto **SignAlphaSet**
(Garg et al., Mendeley Data 2025, DOI [10.17632/8fmvr9m98w](https://doi.org/10.17632/8fmvr9m98w);
artículo de datos en *Data in Brief* 61:111703). Versión actual: **V6.11**.

## Datasets (no incluidos en este repo por licencia/tamaño)

| Dataset | Contenido | Uso en la app |
|---|---|---|
| **A — SignAlphaSet** (imágenes) | 26.000 imágenes del abecedario (1.000/letra), CC BY 4.0 | CNN robusta de imagen (26 letras) + imágenes de respaldo del deletreo |
| **B — ASL_dynamic** (vídeos) | 300 vídeos → 297 únicos (31 gestos × 10), CC BY 4.0 | TCN temporal sobre landmarks + 31 clips MP4 de producción |

Descarga oficial: Mendeley Data, DOI 10.17632/8fmvr9m98w. Los checkpoints de entrenamiento
(`*.pt`) y las cachés (`*.npz`) tampoco se versionan; los modelos finales ONNX sí están en
`android/app/src/main/assets/models/`.

## Modelos embarcados

| Modelo | Entrada | Clases | Métrica de test registrada |
|---|---|---|---|
| `asl_robust.onnx` (CNN M19) | Recorte de mano 32×32 gris | 26 letras | F1 0,9992 (ajustado) / 0,9895 (flojo-sim) |
| `asl_dynamic.onnx` (TCN M18) | Secuencia bodyrel90 32×90 | 31 gestos | F1 0,9667 (n=62) |

## Compilar la app

Requiere Android SDK (API 34+), JDK y Gradle wrapper incluidos. Desde `android/`:

```powershell
.\gradlew.bat assembleDebug testDebugUnitTest
```

Nota: el build local histórico usó un junction (`C:\lspbuild`) por contener la ruta un carácter
no ASCII; en una ruta ASCII estándar no hace falta.

## Reentrenar los modelos

```powershell
# CNN robusta (Dataset A) — ~12 min en CPU, semilla fija 4242
python reports\experiments\M19_MASTER_TRAINING\training\train_asl_robust_m19.py

# TCN dinámica (Dataset B) — segundos, dataset de 297 clips
python reports\experiments\M18_MASTER\training\train_isolated_m18.py --dataset asl_dynamic --arch tcn --profile standard --seed 4242 --exp m18_asl_dynamic_tcn

# Evaluación ejecutable (curvas, confusiones, Grad-CAM, fallos)
python -m papermill reports\V6_11\notebooks\evaluate_models.ipynb reports\V6_11\notebooks\evaluate_models_executed.ipynb --kernel python3
```

La selección de cada modelo fue **solo por validación** y el test se evaluó **una sola vez** tras
seleccionar; los manifiestos (`metrics.json`, historiales y hashes) están en `reports/experiments/`.

## Informe

Informe completo según plantilla IMRDC/IEEE (investigación de ambos datasets, hasta dónde
llegaron sus creadores, nuestro aporte, arquitecturas, flujo de trabajo, tablas con resultados
reales y pruebas en dispositivo):

- `reports/V6_11/LSP_CONNECT_ASLONLY_REPORT_ES.docx`
- `reports/V6_11/LSP_CONNECT_ASLONLY_REPORT_ES.pdf`

## Licencias y créditos

- Datasets: CC BY 4.0 (Mendeley Data) — se requiere atribución a Garg et al. si se redistribuyen.
- Iconos de la app: dibujados en código (Canvas), sin assets de terceros.
- Código de esta aplicación: reservados los derechos del autor en tanto no se publique una
  licencia expresa en este repositorio.
