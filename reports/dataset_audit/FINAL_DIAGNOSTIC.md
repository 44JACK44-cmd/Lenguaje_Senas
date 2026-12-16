# FINAL DIAGNOSTIC — Fase 1: auditoría real de datasets

## 0. Alcance y restricciones

- No se entrenó ningún modelo.
- No se creó ningún dataset sintético, clase inventada, etiqueta inventada, resultado inventado, URL inventada ni licencia inventada.
- No se borró, movió, reemplazó ni modificó ningún dataset original.
- No se sobrescribió ningún modelo.
- No se cambió la arquitectura funcional existente.
- En esta fase solo se crearon/actualizaron informes en `reports/dataset_audit/`.
- No se consideran válidos archivos `.partial`, ZIP inválidos, PKL incompletos ni paquetes no verificados.
- **ASL y LSP son lenguas distintas**; no se mezclan etiquetas ni clases por nombre parecido.
- No se afirma traducción completa, conversación libre, reconocimiento de frases ni producción general.
- Los resultados anteriores de ASL no se presentan como resultados nuevos; deben repetirse con deduplicación/split correcto.

### Artefactos verificables generados

- `dataset_inventory.csv`
- `dataset_compatibility.csv`
- `class_inventory.csv`
- `data_quality_report.json`
- `duplicate_report.csv`
- `duplicate_summary.json`
- `missing_data_report.csv`
- `audit_facts.json`
- `FINAL_DIAGNOSTIC.md`

---

## 1. Proyecto existente inspeccionado

### Código actual

- `src/config.py`: raíz, `DATA_RAW`, `DATA_KP`, `DATA_PROC`, `LABELS`, `SEQ_LEN=32`, `SEED=42`, `MediaPipe HandLandmarker`.
- `src/preprocessing.py`: `normalize_hands`, `resample`, `to_features`, `mirror_features`, `time_warp`, `augment`; **solo manos**; salida por frame 90 features: `left21*2 + pos_l2 + mask1 + right21*2 + pos_r2 + mask1`.
- `src/dataset.py`: carga `.npz`, `left`, `right`, `left_mask`, `right_mask`; construye secuencias; **no soporte LSP**; `GroupKFold` se hace en `train.py`, pero `groups` son solo números de clip (`1..N`) y no fuente completa, señante ni historia.
- `src/models.py`: `MeanPoolMLP`, `AttentionPool`, `BiLSTM`, `CNN1D`; `build_model`; no modelo LSP.
- `src/train.py`: `GroupKFold`; train/validation/test; scaler calculado solo en train; métricas accuracy/macro-F1/top-5; pero **inner validation no está garantizada por grupos**; `train_fold` usa `np.random.permutation`, no `GroupKFold`, y `train_final` tampoco; `train_final` no debe confundirse con test.
- **Importante:** no se ejecutó `src/train.py`; no se tocaron `models/final_*`, `scaler_*`. El entrenamiento real documentado en el notebook es otra implementación, pero no se revalida aquí.
- `src/realtime.py`: MediaPipe Hands + BiLSTM ASL + `HandBuffer`, umbral `--threshold=0.6`, `deque(maxlen=5)`, votación + smoothing, TTS `Speaker`, teclado. No reconoce LSP ni señas continuas.
- `src/reverse_demo.py`: ASL `A-Z` + `HELLO/YES/NO/SORRY/THANKYOU`, glosario mínimo español→ASL, `sign_text`, clips `.avi`, si no existe no puede inventar. No hay diccionario LSP.
- `src/conversacion.py`: conversación por turnos ASL; STT desacoplado; TTS; `V`, `ENTER`, `ESPACIO`, `B`, `C`; no LSP; no simultáneo.
- `Proyecto_Lenguaje_Senas.ipynb`: entrega actual ASL 31 clases; menciona no LSP como principal; no reemplazado.
- `README.md`: arquitectura actual ASL; no ampliada.

### Arquitectura actual medida, no asumida

1. **Modelo A estático/dinámico híbrido actualmente documentado en notebook:** MobileNetV2 congelado sobre fotogramas + cabeza `1280→256→31`, fusión `0.5 p_keypoints + 0.5 p_frames`.
2. **Modelo B temporal:** BiLSTM bidireccional `LSTM(90→128, num_layers=2, bidirectional, dropout=0.3)`, atención temporal + `Linear(256→31)`, `LayerNorm(90)`, `SEQ_LEN=32`.
3. **Rama imagen:** `MobileNetV2_Weights.IMAGENET1K_V1` congelada; `FRAMES_PER_CLIP=10` en notebook; `adaptive_avg_pool2d`; no EfficientNetV2 ejecutado.
4. **ASL aislado:** no reconocimiento continuo; no CTC; no seq2seq; no avatar; no gramática LSP/ASL.
5. **Dirección inversa:** representación visual mediante videos preexistentes; no generación nueva.

---

## 2. Estado real de los SIETE datasets

### Tabla maestra

| # | Dataset | Idioma | Fuente oficial | Licencia | Ruta local verificada | Estado real | Samples | Clases | Tipo |
|---|---|---|---|---|---|---|---:|---:|---|
| 1 | **SignAlphaSet** | ASL | https://data.mendeley.com/datasets/8fmvr9m98w/2 · DOI https://doi.org/10.17632/8fmvr9m98w.2 · paper https://pmc.ncbi.nlm.nih.gov/articles/PMC12173717/ | **CC BY 4.0** | `data/downloads/SignAlphaSet/SignAlphaSet.zip`; `data/downloads/SignAlphaSet/extracted_SignAlphaSet/SignAlphaSet` | **READY_VERIFIED** | **26.000** | **26** | imágenes estáticas aisladas |
| 2 | **ASL_dynamic** | ASL | SignAlphaSet v2, Mendeley `8fmvr9m98w.2` | **CC BY 4.0** | `ASL_dynamic.zip`; `data/raw/ASL_dynamic/`; cache `data/keypoints/` | **READY_VERIFIED_WITH_QUALITY_ISSUES** | **300 videos**; 28.430 frames decodificados; 27.363 JPG en disco | **31** | dinámico aislado + frames |
| 3 | **LSP-PUCP-DGI156** | **LSP** | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FOJYYYS&version=2.0 · Handle https://hdl.handle.net/20.500.12534/OJYYYS · PeruSIL https://www.sign-lang.uni-hamburg.de/lrec/pub/22013.html | **CC0 1.0** | `XXXX_LSP_peru1235_Keypoints/Keypoints/pkl` | **READY_VERIFIED_USER_LOCAL_ISOLATED_WITH_CLEANUP_REQUIRED** | **3.684 PKL**; **73.158 frames** | **1.083 raw**; semántico UNKNOWN | temporal por seña; segmentado de historias; no original local |
| 4 | **LSP Aprendo en Casa 2020** | **LSP** | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FHDOAGH&version=1.1 · Handle https://hdl.handle.net/20.500.12534/HDOAGH | **CC0 1.0** | `data/downloads/LSP_Aprendo_En_Casa_2020/extracted_*` + `dict.json` + `Meta AEC.tab` | **PARTIAL_VERIFIED_PARTIAL_CORRESPONDENCE** | **2.281 keypointed**; **2.283 video files**; **2.311 instances**; raw + segmented; 2 raw + 2.281 seg | **506** dict; **499** con keypoints | continuo + señas + SRT + keypoints; 30 sin kp |
| 5 | **LSP Sesiones** | **LSP** | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FPHTSWP&version=1.0 · Handle https://hdl.handle.net/20.500.12534/PHTSWP | **CC0 1.0** | `data/downloads/LSP_Sesiones/` | **READY_AS_DOWNLOADS_NOT_TRAINING_READY** | **4 videos**; **2 PDF**; total 6 | UNKNOWN | continuo; sin etiquetas verificadas |
| 6 | **PUCP 305 (glosas)** | **LSP** | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FJU4OLG&version=1.2 · Handle https://hdl.handle.net/20.500.12534/JU4OLG | **CC BY-NC 4.0; research only** | `data/downloads/LSP_PUCP_305_glosas/PUCP 305 (glosas).zip` | **NOT_READY** | UNKNOWN | UNKNOWN | continuo + señas + oraciones oficial; local no extraído |
| 7 | **Videos de prueba Diccionario LSP** | **LSP** | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FFAHXZY&version=1.3 · Handle https://hdl.handle.net/20.500.12534/FAHXZY | **CC BY-NC 4.0; research only** | `data/downloads/LSP_Diccionario_videos_prueba/` | **READY_AS_DOWNLOADS_VERIFY_LABELS** | **38 MP4** | UNKNOWN | señas aisladas; derivado PUCP 305; test/producción visual |

**Nota de paquetes.** El paquete `LSP-PUCP-DGI156 full` (`Videos.tar`, `Keypoints.tar`, `SRT.tar`, `Información de videos.tab`) no está confirmado extraído en `data/downloads/LSP_PUCP_DGI156`; la copia del usuario contiene keypoints DGI156. No se afirma que `XXXX...` contenga SRT/video/metadata.

---

## 3. Clases reales y vocabulario

### SignAlphaSet (ASL estático)
- **A–Z**, 26 clases, 1.000 imágenes por letra.
- Total 26.000 JPG; RGB; muestra verificada 296×296.
- No incluye HELLO/THANKYOU/SORRY/YES/NO en esta parte; no se combina con `ASL_dynamic`.
- `class_inventory.csv` lista todas.

### ASL_dynamic (ASL dinámico)
Clases **exactas** (31):
```text
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
HELLO THANKYOU SORRY YES NO
```
- 26 letras + `HELLO`, `THANKYOU`, `SORRY`, `YES`, `NO`.
- `THANKYOU`, no `THANK YOU`; `SORRY`, no `PERDÓN`.
- 10 clips/clase except `NO`=5, `YES`=5; `S` tiene video pero no `_frames` JPG; `E` tiene clips truncados.
- No es LSP; no `Ñ`; `HELLO` no igual `LSP HOLA`.
- `class_inventory.csv` lista todas.

### LSP-PUCP-DGI156 (LSP)
- **1.083 etiquetas crudas** derivadas del nombre `ETIQUETA_ID.pkl`.
- Hay **5 etiquetas vacías**; **8 numéricas**; **486 con puntuación**; **81 con `_` final**; **543 puntos/frame**; **`Ñ` sí se observaron** en raw LSP: `PEQUEÑO`, `NIÑA`, `NIÑOS`, `MAÑANA`, `BAÑARSE`, `MARZO`, `SEÑA`, `ENGAÑO`, etc. La verificación hace matching de `Ñ/ñ`; `class_inventory.csv` tiene cada etiqueta.
- **Normalización cruda** (tildes/puntuación/espacios) baja a **995**, pero eso **no prueba 995 señas independientes**.
- Frecuencia raw: `PENSAR`105, `MUJER`102, `HOMBRE`83, `YO`81, `CAMINAR`52, `DOS`51, `NO`49, `QUÉ_`41, `YA`39, `MAMÁ`39...
- **664 etiquetas con una sola muestra**; 144 con dos; solo frecuencia no equivale a calidad.
- Variantes observadas, **no fusionadas**:
  - `SI` + `SI_` + `SÍ` + `SÍ_`, `SI,` en otras formas → revisar
  - `DIFICIL`, `DIFÍCIL`
  - `DONDE`, `DÓNDE`
  - `EL`, `ÉL`
  - `TU`, `TÚ`
  - `QUIEN`, `QUIÉN_`
  - `HUMMM`, `HUMMM_`, `HUMMM___`, `HUMMM'`, variantes
  - `FRIO`, `FRÍO`, `FRIÓ`, `FRÍO_`
  - `AHI`, `AHÍ`
  - `ALLA`, `ALLÁ`
  - `DESPUES`, `DESPUÉS`, `DESPÚES`
  - `HOMBRE`, `HOMBRE___`
- `normalization_collisions` en `audit_facts.json`.
- No se inventa mapeo `SÍ→YES`, `NO→NO`, `HOLA→HELLO`, `GRACIAS→THANKYOU`, `PERDÓN→SORRY`.
- `n_id_duplicates=6`, pero los números no son IDs globales; no usar solo `id`. Repetidos observados en `Historias_vinetas_29` con IDs `2649`, `2651`, `2653`, `2655`, `2657`, `2659`, cada uno en dos etiquetas. Split por **video + id + timestamp**, no por `id`.
- Etiquetas que apuntan a acciones/personas/lugares/preguntas/emociones/alimentos/salud/tiempo/situaciones cotidianas **no se cuentan como categorías verificadas**; hay que revisar las etiquetas reales y seleccionar subconjuntos.

### LSP Aprendo en Casa (LSP)
- `dict.json`: **506 glosas**, **2.311 instancias**, dos `source_video_name`: `ira_alegria`, `proteinas_porcentajes`.
- `source_counts`: `ira_alegria`823 + `proteinas_porcentajes`1488 = 2.311.
- **2.281 instancias con keypoints + video + keypoint**; **30 sin keypoints**; **499 clases con keypoints**; **7 clases sin keypoints**.
- Clases sin keypoints exactamente:
```text
???   ??   saludable?   quë??   aprender?   sí?   qué?
```
- 30 instancias sin keypoints: mayoritariamente `???`, resto `??`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`; no se infieren etiquetas correctas.
- `frame_start` / `frame_end`; `keypoints_path`; `unique_name`; `timestep_vide_name`; `instance_id`; `variation_id=-1`; `split=''`; `signer_id=-1`; `image_dimention` (nombre original con typo) sugiere 220×220 pero no se toma como verificación sin revisar.
- **2 videos raw** `ira_alegria.mp4`, `proteinas_porcentajes.mp4`, ~1.721s + ~1.736s, 1280×720, ~29.97 fps; duración total raw ~58m no es horas.
- **2.281 videos segmentados**, 220×220, ~29.97 fps; `video-dict` 0 missing; `dict-video`30 missing keypoints/videos.
- `class_inventory.csv` incluye `n_total`, `n_available`, `n_missing` por glosa.

### LSP Sesiones
- No hay etiquetas; no hay `n_classes`. No inventar `S1`, `S2`, `S3` como clases.
- Videos:
  - `LSP-Nombres, estados y acciones...Sesión 1 (parte 2).mp4`, 68,07s
  - `LSP-Construcción...Sesión 2 (parte 01).mp4`, 24,02s + `.flv`, 24,02s (misma sesión en dos formatos; no duplicado por hash pero no contar como dos historias sin verificar)
  - `LSP-Diálogo...Sesión 3 (parte 02).mp4`, 104,10s
- `S1/S2/S3` son carpetas internas del paquete, no etiquetas de seña.

### PUCP 305 + Videos de prueba
- `PUCP 305` no verificado por ZIP invalid; no contar 305 clases ni samples. El título “305” no prueba 305 clases.
- `Videos de prueba`: 38 MP4; no `n_classes`. `class_inventory.csv` conserva nombres de archivo e inferencias no oficiales marcadas como `inferred_from_filename`; no se inventa mapping. No independiente de PUCP 305.
- No commercial (CC BY-NC 4.0).

---

## 4. Análisis de keypoints temporales reales

### DGI156 `pose33 + left21 + right21 + face468`

| Feature | Puntos/frame | Frames | Shape completa | Numérica | Finite | No-all-zero | NaN | Inf | Missing | Partial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pose` | 33 x + y | 73.158 | 100 % | 100 % | 100 % | no-all-zero | 0 | 0 | 0 | 0 |
| `left_hand` | 21 x + y | 73.158 | 100 % | 100 % | 100 % | no-all-zero | 0 | 0 | 0 | 0 |
| `right_hand` | 21 x + y | 73.158 | 100 % | 100 % | 100 % | no-all-zero | 0 | 0 | 0 | 0 |
| `face` | 468 x + y | 73.158 | 100 % | 100 % | 100 % | no-all-zero | 0 | 0 | 0 | 0 |

### Aprendo en Casa
Mismo esquema; **33.996 frames**; shape/numeric/finite completa; no-all-zero; 0 NaN/Inf/missing; `n_frames_per_clip` min1 max77 mean14.91. Pero no hay `z`, no hay confidence, no hay máscaras. No-all-zero + numeric ≠ manos/cara/cuerpo realmente detectados; puede haber valores de relleno. No se puede medir calidad real de detección sin verificar contra video o `z/confidence`, que no están.

### Dimensiones, FPS y temporalidad
- **ASL_dynamic:** 30 fps todos; frames 17–169; clips ~0,57–5,63s; `SEQ_LEN=32` remuestreo actual; `S` no JPG pero sí frames decodificados; no convertir video en imagen para estudiar movimiento.
- **SignAlphaSet:** no temporal; imagen estática.
- **LSP-DGI156:** frames por clip 1–129; sin FPS/timestamps verificados en copia local; no afirmar FPS. Clips cortos (1 frame) necesitan revisión.
- **Aprendo:** raw ~29.97fps; segmented ~29.97fps; raw dimensions 1280×720; segmented 220×220; `frame_start/frame_end`; SRT timestamps; no usar `timestep_vide_name` como `unique_name` sin verificar.
- **LSP Sesiones:** ~29.97fps; 1920×1080; duraciones verificadas; sin etiquetas temporales.
- **MediaPipe recomendado:** Holistic; evaluar manos solamente, manos+pose, manos+pose+face; no añadir dimensionalidad sin ablación; normalizar translación/escala; manejar puntos faltantes; conservar máscaras `x/y` y `z/confidence` si el extractor nuevo los provee. **No se ha ejecutado esta ablación.**

---

## 5. Correspondencia entre fuentes

### ASL_dynamic
- Cada clase `X` tiene `X_clipN.avi`; `_frames/` contiene JPG por frame.
- `X_clip1`, `X_clip2`, ... son grupos naturales; **no poner frames del mismo clip en train/test**.
- Todos los frames derivados de un clip deben ir juntos.
- Clips duplicados por contenido deben ir juntos/deduplicar antes de split.
- **S** no tiene `_frames`, pero video sí; **no tratar como muestra vacía**. `S` sí tiene 10 AVI.
- `n_frames_jpg_disk=27.363`, `n_frames_decoded=28.430`, `n_actual_vs_jpg_mismatches=10`, **todos son `S_*` sin `_frames`**. Esto no invalida los frames decodificados del video.
- `n_actual_vs_jpg_mismatches=10` por esa misma causa.

### LSP-PUCP-DGI156
- `ETIQUETA_ID.pkl`; label antes del último `_`; numeric id después; historia `Historias_vinetas_*`.
- No hay correspondencia local verificada con video/SRT/ELAN; no inventar.
- La etiqueta no siempre equivale a una palabra limpia: hay señas compuestas, puntuación, variantes, `???`, `??`, numeric, empty.
- Los `.pkl` del mismo `source video + id + timestamp` no pueden dispersarse. Como no hay timestamps verificados, agrupar conservadoramente por historia y, mejor, por señante si se añade metadata.

### Aprendo en Casa: verificado
- `video_stems - dict unique_names`: **0**
- `dict unique_names - video_stems`: **30** (precisamente sin keypoint/video; contando None no aplica; ver `missing_instances`)
- `keypoint stems - segmented video stems`: **0**
- `segmented video stems - keypoint stems`: **0**
- `dict keypoint_path`: **2.311 referencias**; **2.281 reales**; **30 mismatches**; patrón `Keypoints/pkl/<source_video>/<unique_name>.pkl`.
- `unique_name` coincide con stem de video/kp para las 2.281 disponibles.
- `SRT_SIGN` no coincide perfectamente con `dict`; no forzar merge.
- `SRT_SIGN` `ira_alegria`: 823 entries; 253 unique; `dict` 252 unique; 7 SRT no-dict; 6 dict-no-SRT.
- `SRT_SIGN` `proteinas_porcentajes`: 1.495 SRT; `dict`1.488; SRT unique355; dict unique345; 12 SRT no-dict; 2 dict-no-SRT.
- `SRT_SENTENCE`: `ira_alegria`63; `proteinas_porcentajes`207.
- `SRT_VOICE_PUNCTUATION`: `ira_alegria`309; `proteinas_porcentajes`289.
- `SRT_SIGN` ya contiene anotación por seña; `SRT_SENTENCE` por oración; `SRT_VOICE_PUNCTUATION` por voz/puntuación. **No son equivalentes.**
- `Meta AEC.tab` es **XLSX OOXML renombrado `.tab`**; no CSV; existe; contenido local escaso; no inventar `signer_id`. Hay filas blank; referencias observadas `ira_alegria`, `proteinas_porcentajes`, `??`; `Meta AEC` dice 18 variables/945 observations en paquete pero no rellena todo.

### FAHXZY
- `ahora - AHORA_2.mp4` significa spanish_prompt=`ahora`, source sign instance=`AHORA_2`, no necesariamente clase `AHORA_2`. No inferir `n_classes`.
- Nombres `ver - MUCHO_ORACION_1.mp4`, `comer - ANTES_ORACION_1.mp4`, `ayudar - ABURRIDO_ORACION_4.mp4`, `bien - AMIGO_ORACION_1.mp4`, etc. demuestran que source instance no siempre igual spanish_prompt. Requiere `PUCP 305` + verificación.

---

## 6. Duplicados y calidad

### Resultados reales por dataset

| Dataset | Archivos | Únicos | Grupos duplicados | Extras duplicados |
|---|---:|---:|---:|---:|
| ASL_dynamic `.avi + JPG` | 27.663 | 27.377 | **286** | **286** |
| SignAlphaSet imágenes | 26.000 | 26.000 | 0 | 0 |
| LSP-PUCP-DGI156 PKL | 3.684 | 3.684 | 0 | 0 |
| Aprendo keypoints PKL | 2.281 | 2.281 | 0 | 0 |
| Aprendo videos (incl. raw+segmented) | 2.283 | 2.283 | 0 por hash | 0 |
| PUCP 305 | no auditable: ZIP invalid | no | no | no |

**ASL_dynamic:** de 300 AVI, **297 únicos**; 3 pares duplicados. Cada par repetido arrastra frames idénticos. Los 286 grupos = **3 videos + 283 frames JPG**. Los 3 pares verificados:
```text
H/H_clip1.avi                 == H/H_clip2.avi
SORRY/SORRY_clip1.avi         == SORRY/SORRY_clip4.avi
HELLO/HELLO_clip1.avi         == HELLO/HELLO_clip8.avi
```
No se elimina ninguno; se propone deduplicar antes de split. Los resultados anteriores se calcularon sin deduplicación por hash; **no se sabe si están inflados; no se presentan como validados.**

### Otros problemas

- `ASL_dynamic`: `S` sin `_frames`; `E` truncada; `E_clip2=35`, `E_clip3=34`, `E_clip4=33`, `E_clip5=28`, `E_clip1=57`, `E_clip4...` no ocultar que algunas E no son truncadas en extremo; clips E individuales deben verificarse; `E_clip2` sin manos previamente observado no es lo mismo que E sin keypoint global. `NO/YES=5`.
- `ASL_dynamic`: frames originales vs `_frames`; S excepción; no usar frames como samples independientes.
- `ASL_dynamic`: `HAND_MODEL`; detección media previa .941, mediana1, mínimo0; 4 clips <.3 previo; **no reutilizar como métrica nueva**; cache ASL actual `left_mask/right_mask`.
- `LSP`: `???`, `??`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, variantes `SI/SÍ`, `DIFICIL/DIFÍCIL`, `HUMMM`, `QUÉ`, `QUÉ_`, trailing `_`, numeric, empty; puntuación; `Ñ` sí existe en raw. No borrar sin revisión LSP speaker.
- `LSP`: clases con una sola muestra no pueden separar train/val/test y no generalizar.
- `LSP`: no hay señante independiente; no afirmar `signer-independent`.
- `Aprendo`: `signer_id=-1`; no split por señante posible con datos locales.
- `Aprendo`: `Keypoints.rar` actual checksum no verificado; extracción verificada contra `dict.json`; `Videos.rar` checksum verificado al descargar; no reutilizar `.partial`.
- `LSP_SESIONES`: `.mp4` + `.flv` pueden ser dos formatos de misma sesión; no contar ambos como historias independientes sin verificación.
- `PUCP 305`: `is_zipfile=false`, md5 actual `bd4aed7cc438b4742dc43640f42db3b3`, esperado `390d60de0e8a1bf69c9a0b96e0bd019f`, tamaño local `1.190.148.996`, oficial `2.882.120.972`, extraídos `0`, md5 OK `false`.
- `PUCP 305` / `FAHXZY`: **CC BY-NC 4.0**, no comercial.
- `ASL_dynamic_official.zip.partial`, `.partial`, ZIP truncado: no usar.
- `Meta AEC.tab` no reemplaza metadata de señante.

### Faltantes / pendiente

1. Recuperar `PUCP 305` con descarga verificada md5 + `is_zipfile`, extraer, contar classes/samples, verificar ELAN.
2. Verificar `Keypoints.rar` checksum oficial + tar integrity; no reemplazar extracción existente sin autorización.
3. Obtener paquete `LSP-PUCP-DGI156 full`: videos, SRT, `Información de videos.tab`, verificar `Keypoints.tar`.
4. Confirmar que los **27 keypoint landmarks** del repositorio oficial corresponden al PKL local de **543** puntos; no asumir.
5. Recuperar labels `???`, `??`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`; limpiar etiquetas con LSP speaker; verificar SRT discrepancies.
6. Añadir señante/source grouping; para LSP Sesiones obtener ELAN/SRT + keypoint + etiquetas.
7. Verificar FAHXZY contra PUCP 305 y etiquetas oficiales; no inventar.
8. Verificar duplicados `S`, `E`, `NO`, `YES`, `H`, `SORRY`, `HELLO` tras corregir paquete ASL; no eliminar sin autorización.

---

## 7. ¿Estático, dinámico, aislado o continuo?

### Estático
- `SignAlphaSet`: imágenes ASL A–Z; no temporal.
- Frames extraídos `ASL_dynamic`, pero señas dinámicas; frames aislados no permiten estudiar movimiento.
- Fotogramas `S` no disponibles, `E` no asumir calidad.

### Dinámico aislado
- `ASL_dynamic`: una seña por clip; frames + temporal; clases 31; duración; no frases.
- `LSP-PUCP-DGI156`: clips por seña; PKL temporal; keypoints `pose/face/hands`; no confiar hasta limpiar labels; originales no local.
- `Aprendo` `SEGMENTED_SIGN` + `SRT_SIGN`; segmentos de seña; también `SRT_SENTENCE`, `SRT_VOICE_PUNCTUATION`, raw source.
- `FAHXZY`: 38 señas aisladas; no independiente.

### Dinámico continuo
- `Aprendo` raw videos + `SRT_SIGN` + `SRT_SENTENCE`; posible entrenamiento/evaluación continuo **tras alinear y validar**; `frame_start/frame_end` + `SRT` + keypoints por seña; no presuponer glosa/frases completas.
- `LSP Sesiones`: raw videos; no segmentación verificada.
- `PUCP 305`: oficial contiene señas + oraciones + ELAN; local bloqueado.
- `LSP-PUCP-DGI156` originals pendientes; keypoints per sign no reemplazan video original.
- Reconocimiento continuo **no implementar** hasta verificar anotaciones temporales suficientes; evaluar segmentación, boundary detection, CTC si corresponde, seq2seq solo con datos.

---

## 8. Compatibilidad y prohibición de mezclar

### Matriz

| Fuente | Lenguaje | Puede aportar | No es compatible sin trabajo | Condiciones |
|---|---|---|---|---|
| SignAlphaSet | ASL | letras ASL A–Z | LSP, words, pose/face temporal | entrenar separado; no `A_asl==A_lsp` |
| ASL_dynamic | ASL | letras + HELLO/THANKYOU/SORRY/YES/NO temporales | LSP, señas continuas, grammar | dedup + split + re-run; no rename `SORRY→PERDÓN` etc |
| LSP-DGI156 | LSP | 1.083 raw labels isolated + pose/face + temporal | ASL; labels noisy; no confidence/z | curación + source groups + splits |
| Aprendo | LSP | 506 glosses + sentences + SRT + raw + segmented + keypoints | ASL; 30 missing; partial label match | verificar kp + dict + SRT + signer; no merge blindly |
| LSP Sesiones | LSP | raw continuous | no labels; no kp | extraer + anotar + segmentar |
| PUCP 305 | LSP | oficial vocabulary + sentences + ELAN | actual local invalid | repair + verify |
| FAHXZY | LSP | 38 test + production visuals | independiente; PUCP305 derived; NC | verify labels + source; no commercial |

**Regla:** `A_asl != A_lsp`; `YES_asl != SÍ_lsp`; `NO_asl == NO` nombre no implica misma seña; `SORRY_asl != PERDÓN_lsp`; `THANKYOU_asl != GRACIAS_lsp`; `HELLO_asl != HOLA_lsp`. No combinar classes por nombre parecido. No combinar datasets porque ambos tengan MediaPipe keypoints; schemas compartidos no implica semántica compartida. No fusionar train/test entre datasets sin protocolo.

---

## 9. Propuesta de vocabulario amplio para LSP

No se afirma que Aprendo + DGI156 cubran acciones, personas, lugares, preguntas, emociones, alimentos, salud, tiempo y situaciones cotidianas. Se propone **buscar evidencia en etiquetas reales**, no inventar. Pasos:

1. Conservar `label_raw`, `label_clean`, `label_normalized`, `label_lemma`, `label_variant`, `label_discard` separados; no sobrescribir raw.
2. Normalizar **solo** Unicode/tildes mayúsculas, espacios, `_`, puntuación externa, variantes seguras; no fusionar `SÍ/SI`, `DIFICIL/DIFÍCIL`, etc sin LSP speaker. Preservar `Ñ`. No eliminar etiquetas vacías sin auditar video.
3. Revisión con **LSP speaker + intérprete + lingüista**; validar `SÍ`, `NO`, `HOLA`, `GRACIAS`, `PERDÓN`, `POR FAVOR`, `CÓMO`, `QUÉ`, `QUIÉN`, `DÓNDE`, `CUÁNDO`, `POR QUÉ`, `CUÁL`, `CUÁNTO`; no inventar.
4. Elegir un **core vocabulary** balanceado: `n_min_per_class`, `n_test_per_signer`, `n_val_per_signer`, `n_unknown`, y clases con keypoint + video + label + SRT + licencia. No fijar k arbitrario sin evaluación.
5. Mapear componentes A/B/C verificando etiquetas reales:
   - **Acciones:** e.g. `CAMINAR`, `IR`, `COMER`, `DORMIR`, `VENIR`, `ENTRAR`, `SENTIR`, `APRENDER`, `AYUDAR`, `BUSCAR`, `CORRER`, `VER`, `DAR`, `HACER`, `PENSAR`, `CASAR`, `CASARSE`, `COMPRAR`, `CONSERVAR`, `REGRESAR`, `RESPONDER`, `PASEAR`, `AGRADECER`, etc. *Estos nombres solo sirven como queries; deben estar en labels reales.* 
   - **Personas:** `YO`, `TÚ`, `ÉL`, `ELLA`, `USTED`, `USTEDES`, `ELLOS`, `MUJER`, `HOMBRE`, `NIÑA`, `NIÑO`, `NIÑOS`, `MAMÁ`, `PAPÁ`, `ABUELO`, `HERMANO`, `AMIGO`, `POLICIA`, `POLICÍA`, `PATRICIA`, `JUAN`; verificar.
   - **Lugares:** `CASA`, `ESCUELA`, `MUNDO`, `LUGAR`, `DENTRO`, `AFUERA`, `ADENTRO`, `ARRIBA`, `ABAJO`, `METERSE`, `VENIR`, `LIMA`, `PERU`, `PERÚ`, `CIUDAD`, `TRABAJO`, `SALUD`, `HOSPITAL`, `MERCADO`, `CAMA`; verificar.
   - **Preguntas:** `QUÉ`, `QUÉ_`, `QUE`, `QUIÉN`, `QUIEN`, `DÓNDE`, `DONDE`, `CUÁNDO`, `CUANDO`, `POR QUÉ`, `PORQUE`, `CUÁNTO`, `CUANTO`, `CÓMO`, `COMO`, `CUÁL`, `CUAL`, `ADIVINA`, `ADIVINA_ORACION`, `PREGUNTAR`, `RESPONDER`; verificar si son clase de seña vs subtítulo.
   - **Emociones:** `EMOCIÓN`, `SENTIR`, `SENTIR_`, `BIEN`, `MAL`, `ENOJO`, `IRA`, `IRA_ALEGRÍA`, `ALEGRÍA`, `TRISTE`, `FELIZ`, `ABURRIDO`, `FRIO`, `FRÍO`, `CALOR`, `DIFICIL`, `DIFÍCIL`, `EMPATÍA`, `PACIENCIA`, `SORRY`, `SÍ`, `NO`; verificar.
   - **Alimentos:** `PROTEINAS`, `PROTEÍNAS`, `PORCENTAJES`, `PORCIENTO`, `CONSERVAR`, `AGREGAR`, `INGERIR`, `COMER`, `BEBER`, `AGUA`, `PAN`, `CARNE`, `VERDURA`, `FRUTA`, `SOL`, `MONEDA`, `SEMILLA`, `POLEN`, `NATURAL`, `MÁXIMO`, `MÍNIMO`, `SALUDABLE`, `NUTRIENTES`, `MEDICINA`, `PROTEÍNA`; verificar. `saludable?` no es saludable verificado.
   - **Salud:** `SALUD`, `SALUDABLE`, `MEDICINA`, `DOCTOR`, `MÉDICO`, `ENFERMO`, `CUERPO`, `EMOCIÓN`, `FRIO`, `CALOR`, `DOLOR`, `DAÑAR`, `DAÑO`, `NIÑA`, `NIÑO`, `CLASE`, `PRIMARIA`, `EDUCACIÓN`, `MINISTERIO`; verificar. No confundir clases incidental con vocabulario de salud.
   - **Tiempo:** `DIA`, `DÍA`, `DOS`, `TRES`, `CIEN`, `UNO`, `CINCO`, `TIEMPO`, `ANTES`, `DESPUÉS`, `DESPUES`, `YA`, `AHORA`, `SIEMPRE`, `NUNCA`, `DIEZ`, `DOCE`, `HASTA`, `LUEGO`, `HOY`, `MAÑANA`, `MARZO`, `ENERO`, `FEBRERO`, `ABRIL`, `MAYO`, `JUNIO`, `JULIO`, `AGOSTO`, `SETIEMBRE`, `OCTUBRE`, `NOVIEMBRE`, `DICIEMBRE`, `SEMANA`, `MES`, `AÑO`, `CALENDARIO`, `SOL`, `CALOR`, `FRIO`, `FRÍO`, `MES`, `TIEMPO`, `DURACION`, `DURACIÓN`, `VEZ`, `VER`; verificar.
   - **Situaciones cotidianas:** `HOLA`, `BUEN`, `BUENA`, `DIA`, `DÍA`, `GRACIAS`, `SÍ`, `NO`, `CASA`, `ESCUELA`, `PRIMARIA`, `CLASE`, `APRENDER`, `PROFESOR`, `PROFESORA`, `PATRICIA`, `MATEMATICA`, `MATEMÁTICA`, `PERSONAL`, `SOCIAL`, `EDUCACIÓN`, `COMER`, `DORMIR`, `PAPÁ`, `MAMÁ`, `HERMANO`, `AMIGO`, `JUGAR`, `CAMBIAR`, `CUERPO`, `EMOCIÓN`, `CALENDARIO`, `FAMILIA`, `ALMUERZO`, `DESAYUNO`, `CENA`, `BAÑO`, `ROPA`, `MERCADO`, `COMPRAR`, `PREGUNTAR`, `RESPONDER`, `PEDIR`, `AYUDAR`, `AGRADECER`; verificar.
6. Añadir recursos verificados: reparar PUCP305; extraer LSP Sesiones con ELAN; validar Aprendo; obtener paquete FAHXZY + diccionario oficial si licencia permite; **no descargar datasets no verificados**; no usar CC BY-NC para comercial.
7. Para producción visual, usar solo señas con recurso verificado; `no existe representación → avisar`, no inventar; `no hay equivalente exacto → estrategia explícita` (paráfrasis aprobada, dactilología solo si existe, no silently mis-sign).

**Conteo honesto hoy:** hay 1.083 raw + 506 labels LSP, pero no se conoce `n_classes_semantic_final`. **499** clases Aprendo con keypoints, **no hay conteo adicional**. No se puede afirmar vocabulario amplio completo.



---

## 10. Riesgos de data leakage y partición correcta

Obligatorio:

### ASL
- Deduplicar por SHA-256.
- Quitar los 3 pares duplicados conservando uno por contenido **con autorización**; no borrar originales en esta fase.
- Agrupar clip + todos sus `_frames`.
- No poner frames del mismo video en train/test.
- No poner clips duplicados en splits distintos.
- No `GroupKFold` solo por nombre clip si hay duplicados.
- `GroupKFold`/`GroupShuffleSplit`; `train`, `validation`, `test` disjuntos; scaler/vocab solo train.
- **Inner validation también por grupos**, no `np.random.permutation`.
- `GroupKFold` por `clip`; mejor por `source_video + clip`; por señante si se obtiene; no mezclar `E_clip1..10` por clase.
- Folds ASL `H_clip1/H_clip2`, `SORRY_clip1/4`, `HELLO_clip1/8`, `S`, `E`, `NO`, `YES` verificar.
- Cache `dataset_hands.npz`, `mnv2_features.npz` deben reconstruirse solo tras split; no reutilizar cache contaminada.

### LSP-DGI156
- `group_id = source_video/historia + clip id + source segment`, no solo `id`.
- Agrupar todos los clips de una historia; mejor `signer_id` si se añade; no poner dos segmentos de la misma secuencia en train/test.
- No split por `unique_name` aleatorio si deriva del mismo video.
- No scaler/label map fitted on test.
- Separar `label_raw` vs `label_clean`; no merge antes de split.
- No combinar `SI` + `SÍ`, `DIFICIL` + `DIFÍCIL`, etc sin evidencia.

### Aprendo
- Split por `source_video_name` + origen; `ira_alegria`, `proteinas_porcentajes`, **no por instancia**.
- `frame_start/frame_end` no permite contaminación si la historia se reparte; agrupar.
- Si hay señante, split por señante; `signer_id=-1` hoy.
- `SRT_SENTENCE`, `SRT_SIGN`, `SRT_VOICE_PUNCTUATION`, keypoints, raw video alineados bajo el mismo grupo.
- No contar `.mp4 + .flv` duplicada en LSP Sesiones como dos.

### General
- Semillas reproducibles `SEED=42` actual; si se construye nuevo, semillas por experimento y entornos versionados.
- `train_manifest.csv`, `validation_manifest.csv`, `test_manifest.csv`.
- `split_strategy`, `split_seed`, `n_train`, `n_val`, `n_test`, `n_classes`, `n_excluded`, `n_duplicates_removed`, `scaler_mean/std`, `labels`, `language`, `dataset`, `version`, `checksum`.
- No afirmar generalización a señantes no vistos sin test por señante.

---

## 11. Arquitectura definitiva recomendada

No reemplazar la arquitectura funcional existente. **Añadir ramas**, no mezclar.

```text
app/
├── language_selection: LSP | ASL
├── shared_preprocessing_interface
├── shared_model_interface (BiLSTM/GRU/LSTM/CNN...; checkpoints separados)
├── shared_evaluation_framework
├── shared_confidence + unknown + smoothing
├── shared_sign_dictionary_interface
├── shared_speech_to_text + text_to_speech (desacoplado)
└── shared_bidirectional_ui
```

### Rama ASL (independiente; preservar lo que funciona)
- `models/asl/static`, `models/asl/dynamic`; no sobrescribir `models/final_lstm.pt`, `models/final_frames.pt`, `scaler_lstm.npz`, `scaler_frames.npz`.
- SignAlphaSet estático E1; ASL_dynamic E2 tras dedup; baselines `CNN`, `MobileNetV2`, `EfficientNetV2`, `MLP`; temporal `BiLSTM`, `LSTM`, `GRU`, `CNN1D`, `CNN temporal`; no elegir `EfficientNetV2` por nombre; comparar mismas splits + tiempo + tamaño.
- Input 90 keypoint current; imagen MobileNetV2; fusion separada; no mezclar con LSP.
- `asl_labels.json`, `asl_sign_dictionary`, `asl_glossary`, `asl_reverse`.
- `ASL`: `GLOSSARY` actual mínimo; ASL no es español; no asumir orden; no `Ñ`; no `LSP`.

### Rama LSP principal
- `models/lsp/isolated`, `models/lsp/continuous`, `models/lsp/landmarks`, `models/lsp/face`, `models/lsp/fusion`.
- `preprocessing/lsp`; `labels/lsp`; `splits/lsp`; `sign_dictionary/lsp`; `linguistic/lsp`; no reutilizar scalers ASL.
- `LSP` `label_map`, `label_raw`, `label_clean`, `label_lemma`, `label_variant`, `nonmanual`, `semantic_category`, `frequency`, `n_samples`, `n_signers`, `n_source_videos`, `license`, `source`, `representation_path`.
- `pose33 + left21 + right21 + face468`; evaluar subsets; `hands-only`, `hands+pose`, `hands+pose+face`; `position_normalization`, `scale_normalization`, `missing_data_policy`, `masks`, `optional z/confidence`, `face alignment`; no `face` por defecto si no mejora.
- `LSTM`, `GRU`, `BiLSTM`, `CNN temporal`, `MobileNetV2`, `EfficientNetV2`, `CNN`, `MLP`, `attention`, `Graph Neural Network` (hipótesis; no medido), `Transformer` (hipótesis; datos insuficientes hoy); no `fusion indiscriminada`.
- Fusionar LSP outputs **dentro de LSP**, no con ASL. Si fusiona keypoint + video por clip, validar mismas particiones + no leakage; no combinar 506 +1083 classes.

### Reconocimiento estático
- Preprocess → CNN/MobileNet/EfficientNet → clase. No temporal si no corresponde.
- SignAlphaSet `A-Z`, no `Ñ`, no LSP.

### Reconocimiento dinámico
- Frames → MediaPipe → normalizar → secuencia `T` + padding/mask + remuestreo + opcional `CNN` framewise + `LSTM/GRU/BiLSTM`; conservar `T1..Tn`.
- No convertir video a imagen única si hay movimiento.
- `T` no fijar siempre `SEQ_LEN=32`; probar duración real por clase; no remuestrear señas continuas como aisladas.

### Reconocimiento continuo (gated Fase 8-10)
- Requiere verificar PUCP305/Aprendo/LSP Sesiones + `SRT/ELAN` + `frame_start/frame_end` + sign-level labels + sentence-level labels + originals + signers.
- `segmentation`, `boundary detection`, `gloss recognition`, `gloss retrieval`, `sequence modeling`, `CTC` si etiquetas por secuencia sin alineación, `seq2seq` si corresponde; no inventar.
- `SRT_SIGN` + `SRT_SENTENCE` + `SRT_VOICE_PUNCTUATION` separados.
- No traducir palabra a palabra; no sumar módulos sin evaluación.

### Construcción de palabras y frases (módulo lingüístico separado)
- `tokenization`, `gloss normalization`, `lemma`, `variant`, `context`, `confidence`, `unknown`, `entity/disambiguation`; no borrar información.
- **No suponer español orden = LSP orden**; no suponer mapping `español→seña`; no `word-by-word`; investigar LSP grammar con LSP speaker + lingüista.
- `syntactic reorder`, `gloss retrieval`, `morphology`, `directional verbs`, `verbal agreement`, `classifier`, `spatial references`, `pronominal`, `negation`, `question`, `affirmation`, `aspect`, `tense`, `modality`, `facial expression`, `mouthing`, `eyebrow`, `head`, `shoulder`, `gesture`, `prosody`, `discourse`, `core reference`, `coreference`, `ellipsis`, `idiom`, `code-switching`, `regional variation`.
- `nonmanual` separado: **datos actuales permiten schema**, pero no hay etiquetas gramaticales faciales verificadas. `face468` no implica `facial grammar`. `pose33` no implica `body grammar`.
- `confidence aggregation`; no inventar frases si no hay soporte; `unknown`, `no representation`, `low confidence`, `out_of_vocabulary`.

### Linguistic selection para Dirección B
- Entrada español texto → `linguistic/lsp` → `label_map` + `variant` + `order` + `nonmanual` + `translation_notes`; no direct rename.
- Entrada ASL texto → `linguistic/asl`; no reutilizar LSP.
- `dictionary` outputs `image/gif/video`; `formats`; `source`; `license`; `citation`; `audio` not needed; no avatar.
- `no representation available`, `no equivalent`, `approved paraphrase`, `fingerspelling_if_supported`, `sentence_example`, `signer_variant`.

### Bidireccional (Dirección A/B; modos)
1. **Señas → texto → voz:** camera → MediaPipe → ASL/LSP model → stabilized gloss → message builder → TTS; `confidence`, `unknown`, `correction`, `user confirm`, `language`.
2. **Texto → señas:** text → linguistic → dictionary → video/GIF; `no representation`; `no invent`.
3. **Voz → señas:** mic → STT → linguistic → dictionary; `speech_to_text` desacoplado; `audio_quality`; `transcript`; `confidence`.
4. **Comunicación en tiempo real:** two users; turn-taking currently; full duplex target; `turns`, `turn_taking`, `interrupt`, `shared transcript`, `role`, `hearing/deaf`, `preferred output`, `speed`, `subtitle`, `repeat`, `correct`, `feedback`, `privacy`, `latency`, `offline`, `camera permissions`, `mic permissions`, `multi-user`.

---

## 12. Experimentos E1–E11 (no ejecutados salvo lo explícitamente anterior)

| Exp | Dataset(s) | Qué probar | Partición / ablación | Métricas | Estado |
|---|---|---|---|---|---|
| **E1** | SignAlphaSet | CNN, MobileNetV2, EfficientNetV2, MLP-landmarks si disponibles | train/val/test por señante/source si disponible; no random frame leakage | accuracy, macro precision/recall/F1, confusion, inference, FPS, size | **no ejecutado en Fase 1; SignAlphaSet descargado** |
| **E2** | ASL_dynamic | BiLSTM/LSTM/GRU temporal; keypoints + imagen + fusión ASL; dedup | group by clip; remove 3 duplicate pairs + frames; scaler train; repeat previous protocol; signer split if metadata | accuracy, macro-F1, top5, per-class, confusion, latency, FPS, size | **resultados anteriores no revalidados; nuevo re-run pendiente** |
| **E3** | LSP-DGI156 | baseline LSTM/GRU/BiLSTM; curated labels; isolated | group by history/signer/source; split raw labels vs clean; no ASL merge | per-class, macro, confusion, unknown; per-label quality; inference | **no ejecutado; datos parciales** |
| **E4** | Aprendo + DGI156 compatible LSP | integrar recursos verificados; no DGI156+Aprendo indiscriminada | same LSP only; `source=DGI156/AEC` separated; verify Keypoints + SRT + labels + signer; `n_classes_min`; no leakage across sources sharing history/signer | per-source + combined-within-LSP; per-class; transfer; confusion; calibration | **bloqueado por verificación; no ejecutado** |
| **E5** | LSP keypointed | manos | group split; same epochs/data; no label changes | same; deltas vs E3 + CI; inference | **no ejecutado** |
| **E6** | LSP keypointed | manos + pose | same + pose normalization/missing policy | same; ablation | **no ejecutado** |
| **E7** | LSP keypointed | manos + pose + rostro | same + face; check `face468`; nonmanual | same; ablation | **no ejecutado** |
| **E8** | LSP compatible | integración recursos LSP | separate `source`; no PUCP305 invalid; no NC conflicts; no ASL | per-source + LSP combined; leakage checks; calibration | **no ejecutado; pendiente** |
| **E9** | ASL/LSP separate + optional per language | real time | `threshold`, `majority voting`, `smoothing`, `confidence averaging`, `stability`, `unknown`; camera; FPS; latency; buffer; eval per language | FPS, latency, real accuracy, stability, unknown rate, per-class; no offline-only claims | **ASL realtime exists for hands-only; no LSP; not evaluated in Fase1** |
| **E10** | Aprendo + verified LSP + perhaps PUCP305 | palabras y frases | isolated→sentence; `SRT_SIGN`, `SRT_SENTENCE`, `frame_start/end`, gloss clean; baseline vs linguistic module; no order assumption; human eval | WER, chrF/BLEU only if translation task separately, ROUGE not enough, BLEURT if human, accuracy per sign, phrase accuracy, edit distance, unknown; LSP speaker eval | **no ejecutado; data pending** |
| **E11** | ASL + LSP separate | full bidirectional app | Modo1 ASL→text→voice; Modo2 ASL→signs; Modo3 voice→signs; LSP parallel; `unknown`; `no representation`; `feedback`; eval both directions + safety + privacy + accessibility + latency + real users | `end_to_end_accuracy`, `wer`, `latency`, `FPS`, `error_recovery`, `user_success`, `confidence`, `unknown`, `hallucinated_sign`, `no_representation`, `stt_error`, `tts_error`, `representation_error`, `linguistic_error`; human LSP + ASL + deaf + hearing | **no ejecutado** |

**Resultados anteriores trazados, no reutilizados como nuevos.** `reports/metrics/resultados.json` contiene BiLSTM `0.9244716`, MobileNetV2 `0.9375973`, Fusión `0.9608454`; no son LSP; no se ha re-ejecutado con dedup; no son resultados de esta Fase1. `reports/metrics/keypoint_extraction.json` es auditoría cache, no metric learning. `models/final_*` no se tocaron.

### Métricas obligatorias
Accuracy, Precision, Recall, F1, **Macro F1**, confusion matrix, per-class accuracy, **tiempo de inferencia**, **latencia**, **FPS**, **tamaño del modelo**. Continuo: **WER** si reconocimiento transcript, BLEU/chrF solo si corresponde y con precaución, **SER** sequence error, `frame accuracy`, `boundary accuracy`, `sign boundary`, `gloss accuracy`, `sentence accuracy`, `LSP human evaluation`. No presentar accuracy como traducción completa. No fabricar números; resultados reales solo tras ejecutar.

---

## 13. Reproducibilidad por entrenamiento

Cada run guardar:
```text
config.yaml / json
hyperparameters
dataset_name + version + persistent_id + local_path + sha256/md5
source + license + citation
language
split_strategy + seed + source groups + n_train/n_val/n_test + n_classes + n_excluded + n_duplicates + n_missing
train_manifest.csv + validation_manifest.csv + test_manifest.csv
classes.json + labels_raw + labels_clean + label_map + class_weights
MediaPipe version + model_asset + extraction params + FPS + frame_count + normalization
scaler_mean + scaler_std (train only) + model + checkpoint + optimizer
epochs + loss per epoch + accuracy + val_accuracy + val_loss + val_F1 + lr + batch + device + seed
final metrics + per_class + confusion_matrix + confusion_matrix_normalized
history + logs + runtime + inference_time + FPS + model_size + hardware
git_commit / environment + requirements + created_at + notes + limitations
```
No overwriting `final_lstm`, `final_frames`, `final_tag`, `final`, or LSP checkpoints; use `models/<language>/<experiment>/run_id/`.

---

## 14. Estructura propuesta (aditiva, no aplicada)

No mover `data`, no renombrar `XXXX...`, no mover `ASL_dynamic`, no reemplazar `src`. Si autorizas implementación:

```text
reports/dataset_audit/       (creado en Fase1)
data/downloads/              (descargas separadas)
data/raw/                    (existente ASL + LSP raw verificados)
data/processed/lsp/
data/processed/asl/
data/manifests/
data/metadata/
preprocessing/asl/
preprocessing/lsp/
features/mediapipe/
features/normalization/
models/asl/static/
models/asl/dynamic/
models/lsp/isolated/
models/lsp/continuous/
models/exported/
training/train_static.py      (nuevo; no reemplazar src/train.py sin justificar)
training/train_dynamic.py
training/train_lsp.py
training/train_continuous.py
training/evaluate.py
inference/static_inference.py
inference/dynamic_inference.py
inference/realtime.py         (evaluar reutilizar src/realtime.py + rama LSP)
inference/language_router.py
linguistic/asl/
linguistic/lsp/
sign_dictionary/asl/
sign_dictionary/lsp/
speech/speech_to_text/
speech/text_to_speech/
frontend/                     (no existe; opcional)
documentation/
```

**Mínimo si se prefiere conservar estructura actual:** mantener `src/`; crear `src/preprocessing_lsp.py`, `src/models_lsp.py`, `src/train_lsp.py`, `src/labels_lsp.py`, `src/evaluate_lsp.py`, `src/inference_lsp.py`, `src/linguistic_lsp.py`, `src/sign_dictionary_lsp.py`; crear `data/processed/lsp_*`, `models/lsp`, `reports/lsp`; modificar `src/inference.py`, `src/realtime.py`, `src/reverse_demo.py`, `src/conversacion.py`, `README.md`, `requirements.txt`, `src/config.py`, `src/preprocessing.py`, `src/dataset.py`, `src/models.py`, `src/train.py`, `src/evaluate.py` **solo con tests + justificación + no overwrite**.

### Archivos que habría que crear/modificar (no hecho)
- `reports/dataset_audit/FINAL_DIAGNOSTIC.md` **(este informe creado)**.
- `labels_asl.json`, `labels_lsp.json`, `label_map.csv`, `class_inventory`, `nonmanual`, `source`, `variant`, `split`, `checksum`.
- `label_curation_lsp.csv`, `label_normalization_map.csv`, `missing_keypoints_lsp.csv`, `correspondence_lsp.csv`, `srt_alignment_report.csv`, `face_pose_coverage.csv`, `keypoint_schema_report.csv`, `source_video_map.csv`, `signer_split.csv`.
- `training_*`, `evaluation_*`, `realtime_*`, `reverse_*`, `conversation_*` tests.
- `documentation/ACADEMIC_REPORT.md`, `documentation/LIMITATIONS.md`, `documentation/LICENSES.md`, `documentation/CITATIONS.md`, `documentation/DATA_CARDS.md`.

---

## 15. Aporte académico (no novedad inventada)

El aporte metodológico recomendado **no** es “nuevo dataset”, sino:

1. **Auditoría honesta de datasets reales:** verificar checksums, integridad, cantidad, formato, clases, FPS, dimensiones, cobertura, calidad, licencia; distinguir `READY`, `PARTIAL`, `NOT_READY`.
2. **Compatibilidad ASL/LSP + datasets LSP:** matriz; no mezcla; lengua seleccionada; labels separados; schemas vs semántica; no `A_asl==A_lsp`.
3. **Arquitectura multimodelo:** estático + dinámico + LSP aislado + continuo gated; ramas por lengua; MediaPipe Holistic ablations; keypoint + imagen + fusión; confidence + smoothing + unknown.
4. **Información no-manual/corporal:** aprovechar `pose33`, `face468`, `left21`, `right21`; no asumir grammar; medir `hands`, `hands+pose`, `hands+pose+face`; no inventar `facial expression` labels.
5. **Construcción progresiva de palabras/frases:** gloss recognition → phrases; no word-for-word; LSP grammar separado; `no representation`.
6. **Bidireccional LSP + ASL experimental:** `SEÑAS→TEXTO→VOZ`, `TEXTO→SEÑAS`, `VOZ→SEÑAS`, realtime; dictionary verified; no claim completa.
7. **Prevención de data leakage:** dedup; agrupar frames/clips/origen; scaler train only; inner val agrupada; source/signer splits; reproducible manifests; previous ASL results re-run after dedup.
8. **Reproducibilidad + licencias + limitaciones:** traceability; CC BY vs CC0 vs CC BY-NC; research only; no commercial; no hidden synthetic data.

---

## 16. Limitaciones reales actuales

- ASL_dynamic solo 31 clases aisladas ASL; ~300 clips; ~3 señantes sugerido pero no verificado; no frases; `S`, `E`, `NO`, `YES`, duplicados, truncados; no signer split; no results re-run.
- SignAlphaSet solo ASL A–Z estático; no LSP; no palabra completa; no signer verified.
- LSP-DGI156 keypoints-only local; raw labels noisy; no clean `n_classes`; no z/confidence; no videos/SRT/metadata local; no FPS/timestamps verified; no signer; clips short/long; no 1.083 trained classes.
- Aprendo partial; only two source videos verified; `signer_id=-1`; 30 missing; 7 no kp; SRT partial; `Keypoints.rar` unverified; no commercial constraints irrelevant to research only.
- LSP Sesiones raw without annotations.
- PUCP 305 invalid local.
- FAHXZY derived + partial labels + NC.
- No explicit grammar annotations; no verified `facial grammar`, `body grammar`, `nonmanual`, `mouthing`, `classifier`, `directional verbs`, `spatial`, `order`; no LSP↔ASL mapping; no `Ñ` in ASL; LSP `Ñ` exists in raw labels; no complete bidirectional evaluation; no claim `Natural` full conversation.
- `Spanish→LSP` cannot be word-for-word; LSP grammar differs from Spanish; ASL differs from LSP.
- No automatic sign generation; no avatar; no invented resource; no `n_classes` promises.

---

## 17. Próximos pasos — esperar autorización

1. **Fase 2:** reparar + verificar downloads pendientes; no re-download lo ya verificado.
2. **Fase 3:** alinear `Aprendo` `dict/SRT/keypoint/video`; verificar `Keypoints.tar`; recuperar `PUCP305`; validar `LSP Sesiones`.
3. **Fase 4:** curar etiquetas LSP con revisión nativa/LSP speaker + intérprete + lingüista; preservar raw + variants + `Ñ` + `???`; no inventar.
4. **Fase 5:** deduplicar ASL; corregir inner validation agrupada; crear `train/val/test` manifests por grupo/señante/source; no overwriting; hashes; scaler train only.
6. **Fase 6:** `E1`, `E2`, `E3`; no empezar por `E8`; no fusionar.
7. **Fase 7:** `E5-E7`; medir cara/cuerpo/manos; no añadir si no mejora.
8. **Fase 8:** `E4`, `E8`; fusión **dentro de LSP**, no con ASL.
9. **Fase 9:** `E9`, evaluación con cámara real; `unknown`, confidence, smoothing; FPS; latency.
10. **Fase 10:** `E10`, `E11`, grammar; palabras/frases; human eval.

**Pido tu autorización antes de implementar código, entrenar modelos, modificar datasets, mover/descargar nuevos recursos, o integrar componentes.** No se ha entrenado nada en esta Fase 1.

*(Conteos reales: 499 clases LSP-Aprendo con keypoints y 506 glosas en `dict.json`.)*