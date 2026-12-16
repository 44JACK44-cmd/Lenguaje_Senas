# E3A_FINAL_SELECTION_REVIEW — Revisión humana, selección y cierre del subconjunto E3a

**Estado:** `PARTIALLY_PREPARED`  
**Revisión humana real:** no documentada. No `label_verified`, no revisor, no evidencia revisada, no clases seleccionadas. 
**No train / no E3a / no E1–E11 / no implementación / no arquitectura / no code / no data modify / no checkpoint scaler result overwrite / no invented labels translations equivalences signers sources metrics.** LSP main; ASL separate. 

---

## 1. Resultado de la revisión humana, si existe

**No existe.** Campos `label_verified`, `label_confirmation`, `reviewer`, `review_date`, `evidence`, `observations`, `nonmanual_observations`, `label_verified_source` vacíos. `label_original` intacto; no conversion automática. `n_label_verified=0`. 
No etiquetas auto-merge `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUE`, `HUMMM`, `FRIO`, `FRÍO`, `FRIÓ`, `TU`,`TÚ`, `SORRY`, `PERDÓN`, `THANKYOU`, `GRACIAS`, `HELLO`, `HOLA`, etc. `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `label_original_empty`, numeric no removed. 

### Catálogo + instrucciones
Worklist **per sample**: `E3A_human_review_worklist.csv`. **3.684** rows, `n_total=3684`, `n_original_labels=1.083`. 
Reviewer fields. 
`label_confirmation` proposed values `CONFIRMAR`, `RECHAZAR`, `CORREGIR_PROPUESTO`, `PENDIENTE`, no auto. 
`label_verified`, `reviewer`, `review_date`, `evidence`, `observations`. 
No `n_reviewer`. 

### Instrucciones concretas para revisión humana
1. Abrir `E3A_human_review_worklist.csv`; localizar `sample_id`, `label_original`, `history_id`, `keypoint_path`. 
2. Si existe `video_path`, `SRT`, `ELAN`, `source_video`, `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE`, usarlos como evidencia; **en la copia DGI156 verificada no hay `video_path` original**. Si no hay evidencia visual/lingüística suficiente, `label_confirmation=PENDIENTE`, `pending_evidence`, no marcar `label_verified`. 
3. Si `label_original` correcta, `label_confirmation=CONFIRMAR`, `label_verified=label_original`, `evidence`, `observations`. 
4. Si `label_original` incorrecta, `label_confirmation=RECHAZAR`, `label_verified=""`, `evidence`; no borrar `label_original`. 
5. Si propuesta de `label_clean` / `label_safe_candidate` / `label_variant`, usar `label_confirmation=CORREGIR_PROPUESTO`, `label_verified` con propuesta documentada; no auto merge; `label_original` no sobrescribir. 
6. Registrar `reviewer`, `review_date`, `evidence`, `observations`, `nonmanual_observations`, `mouthing`, `context`, `n_source`, `n_signer`, `n_frames`; `n_signer` solo si verificado. 
7. `n_min`, `n_classes`, `n_train`, `n_val`, `n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min` decidir con revisión humana + lingüista + intérprete; no `n_metric`. 
8. Re-run `stratified_grouped_split` diagnostic + `n_leakage` checks **solo sobre clases `label_verified` + `n_min` + `n_val/test` + `n_source/signer` aprobados**; no scaler hasta `n_train`. 
9. No `proposed_merge`, `proposed_discard`, `proposed_translation`, no ASL/LSP. 

### Per class
`E3A_class_distribution.csv`, `E3A_human_review_catalog.csv`. 
**Pending evidence** original video/SRT/source/signer. 
**Sample identifier** `sample_id`. 
**History** `history_id`. 
**Video/sequence reference** `keypoint_path`, `video_path=""`, `sequence_reference`. 
**Visual representation** no original video; keypoint PKL available; no rendered preview claimed. 
**No original source video in local DGI156.** 
**No matching `Videos.tar` recovered.** 

### Source + signer
`n_source_original_verified=0`; `n_source_video_unknown`. `n_histories=27`. 
`n_signer_verified=0`, `n_signer_unknown=3.684`. No `n_signer` inferred. `n_source`, `n_history`, `n_signer`. 
No `Meta`, `SRT`, `ELAN`, `source_video`, `signer` invented. 
`n_source_min`, `n_signer_min`. 

---

## 2. Clases candidatas y seleccionadas

- `n_classes_raw=1.083`. 
- `n_classes_candidate_diagnostic`, see `E3A_diagnostic_classes.csv`. 
- `n_classes_candidate`, per scenario `E3A_scenario_detail.csv`. 
- **`n_classes_selected=0`.** 
- **`n_classes_final=UNKNOWN`.** 
- `n_classes_verified=0`. 
- No class selected by highest frequency. No artificial class removal. 
- No class excluded `proposed_discard=true`. `n_doubtful`, variants `n_variant`, singletons, insufficient `n_samples` simply shown. 
- `n_classes_with_3_distinct_history=183`, `n_classes_with_5_distinct_history=81`, `n_classes_with_10_distinct_history`, exact CSV. 
- `n_singletons=664`, `n_with_2_samples=144`. 

### Required human selection
Human LSP speaker + intérprete + lingüista must verify `n_classes`, `n_min`, `n_train`, `n_val`, `n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min`. 
`n_min` chosen scientific + practical + human, **not** `n_metric`. 
Rejected classes need `reject_reason`, no delete. 
Accepted classes need `n_samples`, `n_distinct_history`, `n_source`, `n_signer`, `n_val/test`. 

---

## 3. Escenario `n_min=3`, `n_min=5`, `n_min=10`

**Real recalculation** `E3A_scenario_detail.csv`. 
`n_min` = minimum `n_samples_per_class`. 
Possible train/val/test **not claimed**. 
`n_source_verified`, `n_signer_verified`. 
`n_distinct`, `n_clip`, `n_duplicate`, `n_history`. 
`n_val`,`n_test`. 

| n_min | n_candidate_classes | n_samples | n_distinct_history | n_samples_per_class_min | n_samples_per_class_max | n_samples_per_class_mean | n_distinct_history_per_class_mean | n_classes_with_3_distinct_history | n_classes_with_5_distinct_history | n_source_verified | n_signer_verified | n_val_per_class | n_test_per_class | possible_validation | possible_independent_test | label_verified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 275 | 2732 | 27 | 3 | 105 | 9.935 | 4.222 | 183 | 81 | 0 | 0 | None | None | False | False | 0 |
| 5 | 169 | 2374 | 27 | 5 | 105 | 14.047 | 5.45 | 140 | 81 | 0 | 0 | None | None | False | False | 0 |
| 10 | 75 | 1775 | 27 | 10 | 105 | 23.667 | 7.88 | 72 | 59 | 0 | 0 | None | None | False | False | 0 |

### Interpretation
- **n_min=3:** `n_candidate_classes`, `n_classes`, `n_samples`, `n_distinct_history`, `n_distinct_history_per_class`, `n_samples_per_class`, `n_classes_with_3_distinct_history`, `n_classes_with_5_distinct_history`. 
- **n_min=5:** `n_candidate_classes`, `n_samples`, `n_distinct_history`; no robust `n_val/test`. 
- **n_min=10:** `n_candidate_classes`, `n_samples`, `n_distinct_history`; `n_val/test`. 
- `n_distinct_history>=3` necessary not sufficient; no per-class val/test + group consistency + `n_signer`. 
- **n_distinct_history not `n_signer`.** `n_source_original` unknown. 
- No random sample fallback. No auto filter `n_doubtful`. 
- `n_classes_with_3_distinct_history` etc. 

### `n_min=3`
- `n_candidate_classes`, `n_samples`, `n_samples_per_class`, `n_distinct_history_per_class`. 
- `n_distinct_history`, `n_distinct_source`, `n_distinct_signer`. 
- `n_train`, `n_val`, `n_test`. 

### `n_min=5`
- `n_candidate_classes`, `n_samples`, `n_distinct_history`, `n_distinct_source`. 
- `n_val_per_class`, `n_test_per_class`. 

### `n_min=10`
- `n_candidate_classes`, `n_samples`, `n_distinct_history`. 
- `n_val`, `n_test`. 

**Recommendation if forced diagnostic:** `n_min=5` pilot only after human + `n_val/test` + `n_distinct_history` + `n_source` + `n_signer`. But no selection. 

---

## 4. Distribución por clase

- `n_samples_per_class` min1 max105 mean3.4 median1. 
- `n_frames_per_clip` min1 max129 mean19.86 median17; p90=34 p95=41. 
- per class `n_frames`, `n_frames_mean`, `n_frames_median`, `n_frames_min`, `n_frames_max`. 
- `n_samples_insufficient`. 
- `n_empty=5`, `n_numeric=8`, `n_doubtful`, `n_variant`. 
- `n_distinct_raw=1083`, `n_distinct_crude=995`, no `n_distinct_semantic`. 
- `n_frames=73.158`. 
- `n_frames_per_class`. 
- no `n_frames` conversion. 

---

## 5. Distribución por historia y fuentes

- `n_histories=27`. `history_id`. 
- `n_samples_per_history`, `n_classes_per_history`, `n_frames_per_history`. 
- `n_samples_per_history` min39 max543 mean136 median100. 
- `n_frames_per_history` min808 max11040 mean2709 median1976. 
- `n_distinct_history_per_class`. 
- no original video/SRT/ELAN. 
- no source matching. 
- `n_distinct_source=UNKNOWN`; `n_source_verified`. 
- no `n_source_original`, no `n_source_video`, no `n_source_video_name`. 
- `n_source_history=27`. 
- no `n_signer`. 
- no `n_region`. 

---

## 6. Propuesta definitiva de partición

**No output final manifests.** No `train_manifest`, `validation_manifest`, `test_manifest`. 
No `n_train`,`n_val`,`n_test`. 
No scaler. 

If human approval + technical verification:
- `stratified_grouped_split`. 
- `n_classes` restricted. 
- `n_min`, `n_train`, `n_val`, `n_test`. 
- `n_train_per_class`, `n_val_per_class`, `n_test_per_class`. 
- `n_val`, `n_test`. 
- `n_distinct_history`, `n_distinct_source`, `n_distinct_signer`. 

### Groups + leakage
`history`, `source`, `clip`, `sequence`, `id`, `timestamp`, `n_duplicate`, `n_frames`, `n_signer`. 
**No** random sample/frame. 
**No** per-frame. 
**No** same history/source/signer/clip/sequence/duplicate across train/val/test. 
**No** `SRT`, `video`, `keypoint`, raw + segmented. 
**No** `S`,`E`, etc ASL cross. 
**No** ASL/LSP. 
**No** `PUCP305`, `Aprendo`, FAHXZY, `Keypoints_retry` indiscriminate. 
**No** `label_original` modifications. 
**No** val/test `n_scaler`. 
**No** test hyperparam. 
`n_leakage=0`. 

**Aprendo separate blocked `n_groups=2`.** 
**PUCP305 `NOT_READY`.** 
**DGI156 full not recovered.** 

---

## 7. Arquitectura prevista

- **BiLSTM hands-only**. 
- **GRU**. 
- **LSTM**. 
- `n_classes`, `n_features`, `n_frames`, `n_train`, `n_val`, `n_test`. 
- `n_params`, `n_compute`, `n_epochs`, `n_memory`, `n_overfitting`. 
- Same splits + seed + prepro + budget. 
- No `Transformer`, no `CNN-LSTM`. 
- No pose/face in first; no `nonmanual`. 
- No implement. 

---

## 8. Risks + scientific + technical limitations

- No human `label_verified`. 
- `n_classes`, `n_min`. 
- `n_samples`, `n_singleton`, `n_with_2`, `n_samples_per_class`. 
- `n_distinct`, `n_source`, `n_signer`. 
- `n_history`. 
- `n_leakage`. 
- `n_doubtful`, `n_variant`, `n_nonmanual`. 
- `n_frames`. 
- `n_overfitting`. 
- `n_independent`. 
- no `n_metric`. 
- no complete bidirectional, no conversation. 
- LSP raw `n_classes`, no translation `SORRY→PERDÓN`, `THANKYOU→GRACIAS`, `HELLO→HOLA`, `YES→SÍ`, etc. 
- ASL separate. 

---

## 9. `READY_TO_TRAIN` checklist

- [ ] `label_original` + `label_verified`, rejected + corrected proposals. 
- [ ] `n_classes`, `n_min`. 
- [ ] `n_samples`. 
- [ ] `n_train`, `n_val`, `n_test`. 
- [ ] `n_train_per_class`, `n_val_per_class`, `n_test_per_class`. 
- [ ] `n_classes_missing_from_train=0`. 
- [ ] `n_distinct_history`, `n_source`, `n_clip`, `n_distinct`, `n_duplicate`. 
- [ ] `n_signer`. 
- [ ] `n_val`, `n_test`. 
- [ ] no leakage. 
- [ ] `train_manifest`, `validation_manifest`, `test_manifest`. 
- [ ] scaler `mean`,`std`,`n_eps` train. 
- [ ] `n_frames`, `n_missing`, `n_out_of_range`, `n_anomaly`, `n_padding`, `n_remuestreo`. 
- [ ] license + attribution. 
- [ ] reproducibility. 
- [ ] acceptance `n_metrics`, `n_per_class`, `n_confusion`, `n_calibration`, `n_unknown`, `n_inference`, `n_FPS`, `n_latency`, `n_size`. 
- [ ] explicit authorization. 

**Currently no `READY_TO_TRAIN`.** 

---

## 10. Archivos consultados + creados

### Consulted
- `E3A_PREPARATION_REPORT`, `E3A_HUMAN_CURATION_AND_CLASS_SELECTION`. 
- `E3A_class_distribution`, `E3A_human_review_catalog`, `E3A_history_distribution`, `E3A_candidate_scenarios`, `E3A_diagnostic_classes`, `E3A_class_distribution_summary`. 
- `label_curation`, `labels_original`, `label_variants`. 
- `duplicate`, `duplicate_exclusions`, `leakage`, `manifest`, `scaler`. 
- `PHASE_2_TO_5`, `NEXT_STAGE`. 
- original LSP PKL. 

### Created
- `reports/experiments/E3A_FINAL_SELECTION_REVIEW.md`. 
- `reports/experiments/E3A_human_review_worklist.csv`. 
- `reports/experiments/E3A_scenario_detail.csv`. 

### Not created
- no original verified output. 
- no final train/val/test. 
- no scaler/model/checkpoint/result. 
- no code change. 

---

**STOP.** `PARTIALLY_PREPARED`; revisión humana + `n_min`,`n_classes`,`n_train`,`n_val`,`n_test`,`n_source`,`n_signer`, split + acceptance still required. No `READY_TO_TRAIN`. Wait explicit authorization for first E3a training.