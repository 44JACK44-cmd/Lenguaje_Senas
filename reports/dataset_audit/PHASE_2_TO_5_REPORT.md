# PHASE 2 TO 5 REPORT — Recuperación, validación, curación propuesta, deduplicación y splits

**Fecha de inspección:** 2026-12-07  
**Restricción:** no se entrenó; no se ejecutaron E1–E11; no se modificó código funcional; no se tocaron datasets originales; no se sobrescribieron checkpoints, modelos, scalers ni resultados; no se reemplazaron `.partial`; no hay mezcla ASL/LSP; no hay equivalencias inventadas.

---

## 1. Fase 2 — recursos recuperados / verificados

### Ya verificado, **no se volvió a descargar**
- **SignAlphaSet** zip + extracción; sha256 OK; 26k; 26 clases.
- **ASL_dynamic** zip sha256 OK; 300 AVI; 27.363 JPG; 31 clases; frames + keypoint cache; original intacto.
- **LSP-PUCP-DGI156** local `XXXX...`; 3.684 PKL; no duplicados; pose/face/manos verificadas; labels raw pendientes.
- **Aprendo** `Videos.rar`, `SRT.rar`, `dict.json`, `Meta AEC.tab`, keypoint retry verified; sources originales intactos.
- **LSP Sesiones** + **Videos de prueba** + otros downloads ya verificados en reports anteriores; no re-download.

### Recuperado en esta etapa
- **`Keypoints_retry.rar`** (no reemplaza `Keypoints.rar` original).
- **`Keypoints_retry`** actual MD5 `8c5e474f9592d8b2eeee0923cd8a0e59`; esperado `8c5e474f9592d8b2eeee0923cd8a0e59`; **OK**.
- **`extracted_Keypoints_retry`**; 2.281 PKL; 0 invalid; 34.007 frames.
- **`pose33 + left_hand21 + right_hand21 + face468`**; todos `x`,`y`; shape numeric finite no-all-zero; no `z/confidence/masks`.
- **Recuperado contenido `familia_2210.pkl`.** Original no sobrescrito.

### Licencias verificadas
- SignAlphaSet / ASL_dynamic: **CC BY 4.0**.
- LSP-PUCP-DGI156: **CC0 1.0**.
- Aprendo en Casa: **CC0 1.0**.
- LSP Sesiones: **CC0 1.0**.
- PUCP305: **CC BY-NC 4.0; research only; no commercial**.
- Videos prueba Diccionario: **CC BY-NC 4.0; research only; no commercial**.
- No hay permiso para comercializar CC BY-NC; CC BY requiere atribución; CC0 sigue pidiendo cita académica.

### Inventario machine-readable
`recovery_resources.csv`, `data/downloads/*/recovery_report.json`, `descarga_extra_report.json`, `descarga_report.json` si existe, checksums reports, `audit_facts.json`.

---

## 2. Fase 3 — correspondencia verificada y no verificada

### Aprendo en Casa (verificado con archivos reales)
- `dict.json`: **506 glosas**; **2.311 instances**; `label_original` preservado.
- Fuentes: `ira_alegria` **823**; `proteinas_porcentajes` **1.488**.
- `unique_name` + `source_video_name` + `keypoints_path` + `timestep_vide_name` + `frame_start` + `frame_end`.
- `unique_name == segmented video stem == keypoint stem` para **2.281**.
- **2.281 match** `video + keypoint retry + glossa + source + frame span`; **30 no match**; no se infieren labels faltantes.
- `frame_end - frame_start + 1 == n_frames_actual`: **2.281/2.281**; mismatches **0**.
- `video-dict` 0 missing; `dict-video` **30**; original `unique_name` `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, etc no inventados.
- **7 glosas sin keypoints**; 30 instancias sin keypoints; 499 glosas con keypoints.
- `excluded_missing_keypoints_manifest.csv`; `aprendo_instance_correspondence.csv`.
- `n_frames_annotated_span` vs `n_frames_keypoint_actual`; no fake frames.
- Original `familia_2210` invalid pero `Keypoints_retry` válido; no reemplazo.

### SRT / timestamps / metadata
- `SRT_SIGN`; `SRT_SENTENCE`; `SRT_VOICE_PUNCTUATION`; no son equivalentes.
- `SRT_SIGN` counts vs dict **no perfect match**. `ira_alegria`: SRT 823; dict 823; 7 SRT-no-dict; 6 dict-no-SRT; `proteinas`: SRT 1.495; dict 1.488; 12 SRT-no-dict; 2 dict-no-SRT. `SRT` label variants no fusionados.
- `SRT_SIGN` **no se logró verificar alineación completa** por `order + timestamp + label`. No se fuerzan correspondencias. `srt_alignment_report.csv` incluye `start`, `end`, `label`, `COUNT_MISMATCH_NO_FORCED_MATCHING`; no afirmar temporal verified.
- `Meta AEC.tab` es **XLSX OOXML renombrado `.tab`**; contenido escaso; no inventar `signer_id`; `SRT` source videos verificados `ira_alegria`, `proteinas_porcentajes`.
- `SRT_SENTENCE`, `SRT_VOICE_PUNCTUATION`, `SRT_SIGN`, `SRT` no se mezclan.
- `Meta AEC` no reemplaza metadata de señante.

### DGI156
- Etiqueta `ETIQUETA_ID.pkl`; raw `label_original` + `numeric_id_source_local`; numeric id no global; no `source_video_name` local verificado; no SRT/video local.
- Grouping propuesto por historia; `group_id=LSP-PUCP-DGI156::Historias_vinetas_*`.
- `source_video + id + timestamp` requerido para verificación temporal; `source_video + id + label` no inventar.
- `n_frames_per_clip` min1 max129; `n_frames_total=73.158`; pose/face/manos 100%; no z/confidence.
- Discrepancia oficial `27 keypoint landmarks` vs verificado `543` puntos/frame; no resolver inventando.
- **Paquete DGI156 full pendiente**; si `data/downloads/LSP_PUCP_DGI156/recovery_report.json` existe, ver resultados verificados/fallidos.

### PUCP 305
- `PUCP 305 (glosas).zip` local **invalid**; MD5 no OK; no ZIP; no extracción; no counts; no overwriting; no train.
- Original `PUCP305` **CC BY-NC**; no comercial.
- **Videos de prueba** `FAHXZY` derivado de PUCP305; no independiente; etiquetas solo filename candidates; no matching inventado.

### LSP Sesiones
- No labels verified; no PKL/SRT/ELAN; no classes; no arbitrary `S1/S2/S3` classes. `LSP Sesiones` separado, no mezclar.

---

## 3. Fase 4 — etiquetas LSP originales + propuestas, no fusiones

### Principios
- `label_original` **siempre conservado**; `label_original_preserved=true`.
- No `label_translation`, no `proposed_new_label`, no invented `semantic_category`; `proposed_merge=false`; `proposed_discard=false`; `n_discard=0`.
- No `SI→SÍ`, `SI→YES`, `DIFICIL→DIFÍCIL`, `QUÉ→QUE`, `QUÉ_`, `HUMMM`, `SENTIR_`, `FRIO`, `FRÍO`, `FRIÓ`, `MAMÁ`, `MAMA`, `NIÑO`, `NIÑA`, etc fusionados por nombre parecido. No `SORRY→PERDÓN`, `THANKYOU→GRACIAS`, `HELLO→HOLA`, `YES→SÍ`, `NO→NO`. 
- `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, labels empty/numeric, `_`, puntuación, `Ñ`, variantes **no eliminados**. `no `proposed_discard=true``. 
- **Safe proposal only:** Unicode NFC + trim + collapse whitespace in `label_safe_candidate`. 
- `label_normalized_candidate_crude` es propuesta de análisis; **no aplicada**; requiere revisión humana; no se borran tildes ni puntuación automáticamente. 
- `variant_group`, `variants_observed`, `n_samples`, `n_samples_available`, `n_missing`, `frequency`, `source`, `evidence`, `review_status`. No `n_distinct_raw_labels=1083` tratado como `n_classes=1083`.

### Conteos verificados
- DGI156 `n_original_labels=1.083` raw; `n_samples=3.684`; `n_empty_labels=5`; `n_numeric=8`; `n_singletons=664`; `n_samples_two=144`; `n_labels_with_punctuation=486`; `n_trailing_underscore=81`; `n_question` no se usa; `Ñ` raw verificado; `n_distinct_crude=995` no semántico.
- DGI156 `n_variant_groups=68` propuestas; ej `SI`,`SÍ`,`DIFICIL`,`DIFÍCIL`,`HUMMM`,`FRIO`,`FRIÓ`,`FRÍO`,`QUÉ`,`QUE`, `TU`,`TÚ`, `AQUÍ`,`AQUI`, etc. **No merge.**
- Aprendo `n_original_glosses=506`; `n_labels_with_keypoints=499`; `n_labels_without_keypoints=7`; `n_variant_groups=13`; 30 instancias no keypoint; no declarar verified corrected `???`. 
- **`label_curation_lsp.csv`**; `labels_original_lsp.csv`; `label_variants_lsp.csv`; `label_curation_summary.json`. 
- `label_original` + `label_safe_candidate` + `label_normalized_candidate_crude` + `variants` separados.

### Vocabulary expansion (Fase4 propuesta, no dataset nuevo)
Evaluar qué etiquetas reales cubren acciones, personas, lugares, preguntas, emociones, alimentos, salud, tiempo, situaciones cotidianas. **No inventar**. Recuperar PUCP305; verificar Aprendo; LSP Sessions con anotación; recursos oficiales verificados. `n_classes_min`, `n_signer_min`, `n_source_video_min`; `no arbitrary k`. Revisión humana LSP speaker + intérprete + lingüista.

---

## 4. Fase 5 — deduplicación + partición + anti-leakage

### Duplicados verificados
- ASL_dynamic `n_files=27.663`, `n_unique=27.377`, `n_duplicate_groups=286`; extra `286`; `n_avi=300`, `n_avi_unique=297`, `n_avi_duplicate_pairs=3`, `n_frame_duplicate_groups=283`. 
- **Originales no borrados.** `duplicate_report.csv`, `duplicate_exclusions.csv`, `duplicate_summary.json`.
- Pairs:
```text
H/H_clip1.avi == H/H_clip2.avi
SORRY/SORRY_clip1.avi == SORRY/SORRY_clip4.avi
HELLO/HELLO_clip1.avi == HELLO/HELLO_clip8.avi
```
- Asociated repeated frames too. 
- SignAlphaSet duplicates **0**; LSP-DGI156 PKL duplicates **0**; Aprendo PKL duplicates **0**; Aprendo videos duplicates by hash **0**. 
- PUCP305 no scan porque invalid. 
- `.mp4 + .flv` LSP Sesiones no se cuenta como dos historias sin verificar misma sesión. 
- `LSP Sesiones` no classification split.

### Criterio de partición
1. **Separado por dataset + lenguaje**; no train combined ASL/LSP; no label merge.
2. **ASL_dynamic:** group by `clip`, `class + clip`, `source_video`; todos `_frames` con su clip; no frames independientes; duplicate canonical `extra_references` excluidos **solo en manifest**; originals preserved; scaler train; repetir E2 con dedup; inner validation **GroupKFold/GroupShuffleSplit**, no `np.random.permutation`. `NO/YES=5`; class coverage check. 
3. **SignAlphaSet:** no signer/source verified; grouped structural split; no false signer independence; separate ASL. 
4. **LSP-DGI156:** group by history `Historias_vinetas_*`, no `id` only; `numeric_id_source_local`; no `signer`; no source SRT/video local; `label_raw→label_clean` no auto. `n_groups=27`. 
5. **Aprendo:** group by `source_video_name` + raw + segmented + SRT + keypoint + frame boundaries; **no arbitrary random sample split**. **Bloqueado train/val/test de tres vías porque `n_groups=2`.** `BLOCKED_INSUFFICIENT_GROUPS`; no random fallback. `SRT` mismatches no forzar. 
6. **Recovery**: `Keypoints_retry` no altera original; manifests `keypoint_path_verified_retry`; no `.partial`. 
7. **PUCP305** no split; **LSP Sessions** no split; **FAHXZY** no split independiente. 

### Manifests generated (references, no copies, no training)

```
reports/dataset_audit/manifests/
├── scaler_train_only_plan.json
├── manifest_index.csv
├── ASL_dynamic/train_manifest.csv
├── ASL_dynamic/validation_manifest.csv
├── ASL_dynamic/test_manifest.csv
├── ASL_dynamic/all_reference_manifest.csv
├── ASL_dynamic/all_original_references.csv
├── ASL_dynamic/excluded_duplicate_references.csv
├── ASL_dynamic/leakage_checks.json
├── SignAlphaSet/train_manifest.csv ...
├── LSP_PUCP_DGI156/train_manifest.csv ...
├── LSP_Aprendo_En_Casa_2020/train_manifest.csv (empty; blocked)
├── LSP_Aprendo_En_Casa_2020/validation_manifest.csv (empty; blocked)
├── LSP_Aprendo_En_Casa_2020/test_manifest.csv (empty; blocked)
├── LSP_Aprendo_En_Casa_2020/all_reference_manifest.csv
├── LSP_Aprendo_En_Casa_2020/excluded_missing_keypoints_manifest.csv
├── LSP_Aprendo_En_Casa_2020/leakage_checks.json
└── ...blocked datasets with empty CSV + checks
```

**Splits deterministic seed=42**; `GroupShuffleSplit` `test=.1`, `val=.1`; no scaler. 
`train_manifest.csv`, `validation_manifest.csv`, `test_manifest.csv` nomenclatura. 
No `sample_id`, `group_id`, `source`, `history`, `clip`, `label_original`, `paths`, `frame_start/end` invented. 
No data copying; references only. 

### Conteos reales generados

#### ASL_dynamic
- Original references: **300**; included after removing **3 duplicate extra video references**: **297**.
- Train **237**; validation **30**; test **30**.
- Groups `{'train': 237, 'validation': 30, 'test': 30}`; group overlap `{'train_validation': 0, 'train_test': 0, 'validation_test': 0}`; id overlap `{'train_validation': 0, 'train_test': 0, 'validation_test': 0}`.
- `classes_missing_from_train` **0**; classes_missing val/test listed in JSON. 
- Excluded duplicate videos **3**; repeated frames **283** reported; no originals deleted. 
- `n_duplicate_excluded_video_references=3` if read inner checks.
- **Status:** structure only; not final training readiness; previous results not re-run.

#### SignAlphaSet
- **26.000**; train **20800**; val **2600**; test **2600**; no group/sample overlap; all classes in train. 
- No signer/source independence verified; no LSP mix.

#### LSP-PUCP-DGI156
- **3.684**; train **2782**; val **503**; test **399**; no group/sample overlap. 
- **21/3/3 groups** train/val/test from 27 histories. 
- `classes_missing_from_train` **151**; raw labels require human curation; `n_classes_final` UNKNOWN; **no claim** all classes can train. 
- `classes_only_in_train`, `classes_missing`, per-class counts in JSON. 
- **Status:** structural only; labels not cleared; no human review; no scaler.

#### Aprendo
- **2.281** keypointed instances in `all_reference`; **2.311** original dictionary instances; **30** in `excluded_missing_keypoints`. 
- train/val/test **empty**; `BLOCKED_INSUFFICIENT_GROUPS`. 
- `n_groups=2`; sources `ira_alegria`, `proteinas_porcentajes`. 
- No arbitrary sample splitting; no claim test on two source videos; possible future **2-source cross-validation** requires design + human label check; no train/val/test yet.

### Checks contra data leakage

For ready datasets verified:
- `sample_id_overlap` train/val/test **0**.
- `group_overlap` **0**.
- `source_overlap` **0** where source field available.
- `history_overlap` **0** where history field available.
- `clip/frames` no leakage: clip-level split; all `_frames` grouped; duplicate extra removed only in manifest; no per-frame random split.
- `duplicate_report` groups extras; canonical first; no original deletion. 
- `scaler` **not created**; `fit_source=training_manifest_only`; forbidden `validation`, `test`, `all_dataset`, `LSP+ASL`. 
- `scaler` existing `models/scaler_lstm`, `scaler_frames`, `final_*` untouched; no LSP scalers; no ASL scaler recalculation. 
- `train/val/test` per dataset; no combination ASL/LSP. 
- no `.partial`, invalid ZIP, no invalid PKL, no fake samples. 
- `no_training`; `no_test_evaluation`; `no_results`. 
- **Stop checkpoint.**

---

## 5. Qué se puede entrenar en el siguiente permiso — y qué no

### Listo solo como **structural manifest**, no training-ready final
- **E1** SignAlphaSet if verify no source/signer independence + class splits.
- **E2** ASL_dynamic after human verify dedup + classes + splits; repeat previous results.
- **E3** LSP-DGI156 only after **curated labels** + source/signer verification + scaler train + no leakage; currently `151 classes missing from train` in this particular split; no claim final.
- **E4** Aprendo after verified Keypoints + label curation + aligned SRT + source/signer + **3+ source groups**; currently blocked.
- **E5–E7** only after E3/E4 verified; no ablación run.
- **E8** no; no indiscriminate integration.
- **E9–E11** no.

### Bloqueos explícitos
- PUCP 305 (glosas) ZIP invalid; no extraction; no samples/classes counted.
- PUCP305 current local bytes=1,190,148,996; official reported=2,882,120,972; MD5 actual != `390d60de0e8a1bf69c9a0b96e0bd019f`; `is_zipfile=false`.
- PUCP305 actual MD5 `bd4aed7cc438b4742dc43640f42db3b3`.
- PUCP305 retry/HEAD attempt encountered official server `503 Service Unavailable`; no overwrite.
- Keypoints.rar original currently MD5 `611dc776766d2272fd4df8b85afaab88` (not official); left untouched; `Keypoints_retry` verified.
- Original `extracted_Keypoints` `familia_2210.pkl` invalid; original untouched; verified retry full set available.
- DGI156 `SRT`/`Videos`/full package pending verification; local DGI156 keypoints are separately verified, not re-download.
- DGI156 full retry failed in this run: `Videos.tar` connection reset; later `Could not resolve host: datos.pucp.edu.pe`; no checksum reached; no `.partial` used.
- DGI156 `Videos.tar`, `Keypoints.tar`, `SRT.tar`, `Información de videos.tab`: no verified recovery; `recovery_report.json` records `NOT_READY`.
- No `.partial` may be used. `.partial` files currently left on disk are not complete datasets.
- No signer IDs verified; DGI156 no source video/SRT local; Aprendo signer_id=-1; no signer-independent claim.
- PUCP305 not recovered; no classes/samples; no continuous recognition trained.
- DGI156 retry recovery report exists; see `data/downloads/LSP_PUCP_DGI156/recovery_report.json`.
- DGI156 pending not verified: Videos.tar
- DGI156 pending not verified: Keypoints.tar
- DGI156 pending not verified: SRT.tar
- DGI156 pending not verified: Información de videos.tab

### Limitaciones que impiden iniciar entrenamiento responsable
1. No revisión humana LSP de 1.083 +506 + variantes; no `n_classes_final`.
2. No `Ñ`, punctuation, accent, trailing `_`, `??`, `???`, numeric, singleton, doubtful labels auto-removed/merged. 
3. No `signer_id`, no signer-independent test. 
4. No verified complete Aprendo SRT alignment; no forced matching. 
5. `Keypoints` original invalid + `Keypoints.rar` checksum invalid; `Keypoints_retry` verified but original not overwritten. 
6. **PUCP305** invalid + server pending. 
7. `LSP-PUCP-DGI156` full originals + `SRT` + metadata pending; only local keypoints verified. 
8. No `z`, confidence, masks; pose/face/manos schema no-all-zero no implica detección perfecta. 
9. No `face grammar`, `body grammar`, `nonmanual`, `mouthing`, `classifier`, `directional verbs`, `spatial`, `order`, `sentence`, `phrase` annotation verified. 
10. No production `dictionary` for LSP; no invented `representation`. 
11. No continuous recognition / full conversation; `LSP Sesiones`, PUCP305, raw Aprendo need aligned labels. 
12. No automatic LSP/ASL translation; no ASL↔LSP map; `A_asl != A_lsp`. 
13. No results new; previous ASL results traceability only, not re-run in this phase. 
14. No commercial use for CC BY-NC; CC BY attribution; CC0 citation. 

---

## 6. Registro de trabajo: archivos creados / modificados

### No reemplazado
- Original datasets `ASL_dynamic`, `SignAlphaSet`, `XXXX_LSP_peru1235_Keypoints`, `Aprendo`, `LSP_Sesiones`, `PUCP305`, `FAHXZY`. 
- `Keypoints.rar`, `Keypoints` original, `extracted_Keypoints`, `extracted_Videos`, `extracted_SRT`, `dict`, `SRT`, `Meta`. 
- `ASL_dynamic_official.zip.partial`, `PUCP...partial`, `Videos.tar.partial`, `.partial`. 
- `models/final_lstm.pt`, `models/final_frames.pt`, `models/final_tag`, `scaler_lstm`, `scaler_frames`, `scaler_tag`, `final_*`; no nuevos checkpoint; no scaler output. 
- `reports/metrics/resultados.json`, `reports/figures`, `reports/metrics/keypoint_extraction`, `FINAL_DIAGNOSTIC`, `dataset_audit` originals; phase1 no overwrite. 
- `src/*`, `Proyecto_Lenguaje_Senas.ipynb`, `README`, `requirements`, `models`, `data` originals; no code changes in Fase2–5. 

### Downloads / recovered copies added (nothing overwritten)
- `data/downloads/LSP_Aprendo_En_Casa_2020/Keypoints_retry.rar`
- `data/downloads/LSP_Aprendo_En_Casa_2020/extracted_Keypoints_retry`
- `data/downloads/LSP_PUCP_DGI156/` **new pending directory**; only verified artifacts counted; `.partial` not used. 
- No verified resource re-downloaded. 
- No original `.partial` removed. 

### Reports created
- `reports/dataset_audit/PHASE_2_TO_5_REPORT.md`
- `recovery_resources.csv`
- `label_curation/label_curation_lsp.csv`
- `label_curation/labels_original_lsp.csv`
- `label_curation/label_variants_lsp.csv`
- `label_curation/label_curation_summary.json`
- `correspondence/aprendo_instance_correspondence.csv`
- `correspondence/srt_alignment_report.csv`
- `correspondence/keypoint_schema_report.csv`
- `correspondence/correspondence_summary.json`
- `duplicate_exclusions.csv`
- `leakage_checks.json`
- `manifests/scaler_train_only_plan.json`
- `manifests/manifest_index.csv`
- `manifests/ASL_dynamic/*`
- `manifests/SignAlphaSet/*`
- `manifests/LSP_PUCP_DGI156/*`
- `manifests/LSP_Aprendo_En_Casa_2020/*`
- blocked `LSP_Sesiones`, `PUCP_305`, `LSP_Diccionario`, `LSP_Aprendo_*_blocked` placeholders (empty; no fake samples). 
-  

### Validations executed
- `audit_project_datasets` read-only scans; `scan_pkls`; `n_files_invalid`.
- Keypoints retry **MD5 + tar extraction + full rescan + set/content comparison**; one original invalid PKL discovered; verified retry all.
- `n_frames_annotated_span` checks; `SRT` parsing + attempted alignment; no forced match.
- SHA-256 full **duplicate scan** across ASL + SignAlphaSet + LSP + Aprendo; no originals removed. 
- `label_curation` output check `proposed_merge=false`, `proposed_discard=false`, `label_original`. 
- `check_leakage` sample/group/source/history overlap; scaler checks. 
- `.partial` scan; invalid ZIP/PKL checks; `PUCP305` `zipfile.is_zipfile`, MD5. 
- `train/val/test` no `.partial`, no invalid `PUCP305`, no ASL/LSP mixed. 
- No tests require training; no model test E1–E11. 

### Validaciones pendientes
- Human review; signer; licensing per downstream use; source `SRT` alignment; semantic class map; classes with insufficient samples. 
- `PUCP305`, DGI156 full package, original Keypoints `Keypoints.rar`, original `familia_2210`, `.partial`. 
- Re-run `n_duplicate` after any authorized recovery; re-run manifests + scaler **only after labels + splits approved**. 

---

## 7. STOP — esperar autorización

**Fases 2–5 completadas en su alcance verificable.** No se inicia implementación funcional ni entrenamiento. No se ejecuta `E1`–`E11`. No se crea `models/lsp`, `models/asl`, `training`, `inference`, `frontend`, `services`, ni scalers. No se cambia arquitectura. No se inventa progreso. 

Pido revisión del informe y **autorización expresa** para la siguiente etapa, con alcance explícito (p. ej. `E1`, `E2`, `E3`, `E4`, `E5–E7`, curación humana, reparar PUCP305, recuperar DGI156 full, implementar inferencia, etc.).