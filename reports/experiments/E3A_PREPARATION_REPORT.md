# E3A_PREPARATION_REPORT — Preparación técnica de E3a LSP aislado

**Estado:** `PARTIALLY_PREPARED`  
**No se ejecutó E3a.** No se entrenó; no se ejecutó E1–E11; no se implementó arquitectura; no se modificó código; no se tocó dataset original; no se descargó; no se eliminó/movió; no se sobrescribió checkpoint/scaler/resultado; no se creó `label_verified` sin revisión humana; no se mezcla ASL con LSP.  
**Objetivo.** Preparar un experimento reproducible de **reconocimiento aislado LSP**, no ejecutarlo. **LSP** es rama principal; ASL separado. 

---

## 1. Subconjunto LSP candidato

### Fuente principal verificada
- **LSP-PUCP-DGI156** `hdl:20.500.12534/OJYYYS` v2.0; CC0; **American? no, Lengua de Señas Peruana (LSP)**. 
- Fuente: https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FOJYYYS&version=2.0 ; Handle https://hdl.handle.net/20.500.12534/OJYYYS ; PeruSIL. 
- Path `XXXX_LSP_peru1235_Keypoints/Keypoints/pkl`. 
- **3.684 `.pkl`**; **3.684 únicos** por hash; `n_duplicate=0`. 
- `n_frames_total=73.158`. 
- `pose33`, `left_hand21`, `right_hand21`, `face468`; `x`,`y`; no `z`, no confidence, no masks; no invalid `n_files`. 
- `n_histories=27`. 
- `n_original_labels=1.083`. 
- **No hay `label_verified`**; `n_label_verified=0`. 
- **`n_candidate_final=0`.** 
- `n_candidate_structural_diagnostic=183` classes satisfy `n_total>=3 + n_distinct_history>=3`, **not human verified, not selected**. 
- `n_candidate_structural_diagnostic_samples=2.340`. 
- `n_candidate_structural_diagnostic=183` **diagnostic only**; no classes removed. 

### `label_original`
- `label_original` **sin modificaciones**. 
- `n_empty_label_occurrences=5`. 
- `n_numeric=8`. 
- `n_doubtful_names` **flags para revisión, no errores confirmados**. 
- `n_singletons=664`; `n_with_2_samples=144`. 
- `n_distinct_raw=1.083`; `n_distinct_crude=995` **no semántico**. 
- `n_variant_groups=68`; no auto merge `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `HUMMM`, `FRIO`, `FRIÓ`, etc.
- `label_safe_candidate`, `label_normalized_candidate_crude`, `label_variants`, `suggested_action`; `proposed_merge=false`, `proposed_discard=false`. 
- `label_original→label_verified` **no convertido automáticamente**. `label_verified` requires `reviewer`, `review_date`, `review_notes`, `evidence`. 
- `labels_original_lsp.csv`, `label_curation_lsp.csv`, `label_variants_lsp.csv`. 
- Dudosas `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `saludable?`, `qué?`, `??`, etc preserved. 
- No invented `label_verified`, translations, `LSP→Spanish`, `Spanish→LSP`, `ASL→LSP`, `SORRY→PERDÓN`, `THANKYOU→GRACIAS`, `HELLO→HOLA`, `YES→SÍ`, `A_asl==A_lsp`. 

### Clases incluibles / excluidas **propuesta**
**Incluibles pendiente revisión humana** `E3A_class_distribution.csv`. 
No `n_classes` respondido. 
**Condiciones mínimas demostradas:** `n_distinct_history`, `n_samples`, `n_distinct_clip`, `n_frames`. 
**Condiciones no demostradas:** `label_verified`, `n_signer`, `n_source`, `n_min`, `n_val`, `n_test`, `n_source_min`, `n_signer_min`. 

**Exclusiones diagnósticas por clase** `exclusion_reasons`, no eliminación:
- `n_samples=1`.
- `n_samples=2`.
- `n_samples_insufficient_for_3_way`.
- `n_samples_insufficient_for_n_min5_diagnostic`.
- `n_samples_insufficient_for_n_min10_diagnostic`.
- `n_distinct_history_lt_3`.
- `n_distinct_history=1`.
- `label_original_empty`.
- `name_requires_human_review_not_auto_discard`.
- `variant_group_requires_human`.
- `label_verified_missing`.
- `n_signer_unknown`.
- `n_source_original_unknown`. 
No clase se excluye automáticamente. No `n_classes` recorte por `n_metric`. 

---

## 2. Etiquetas originales y verificadas

| Campo | Estado |
|---|---|
| `label_original` | **1.083 raw**, conservado |
| `label_original_preserved` | true |
| `label_verified` | **no existe / vacío** |
| `n_label_verified` | **0** |
| `label_verified_status` | `NOT_HUMAN_VERIFIED` |
| `review_status` | `PENDING_HUMAN_LSP_REVIEW` |
| `reviewer`, `review_date`, `review_notes` | vacíos |
| `proposed_merge`, `proposed_discard` | false |
| `proposed_new_label`, `proposed_translation`, `proposed_semantic_category` | vacíos |

**Catalogo** `E3A_human_review_catalog.csv` + `E3A_class_distribution.csv`. 
**Revisión humana requiere** LSP speaker + intérprete + lingüista; verificar `label_original→label_verified`, `n_variants`, `nonmanual`, `mouthing`, `context`, `order`, `source`, `frame_start/end`, `n_frames`, `n_signer`, `n_source`. 

---

## 3. Distribución real por clase

**Conteos verificados (no inventados):**
- `n_samples_total=3.684`. 
- `n_classes=1.083`. 
- `n_samples_per_class` `min=1`, `max=105`, `mean≈3.40`, `median=1`. 
- percentiles `p10=1`, `p90=7`, `p95≈12.9`. 
- `n_singletons=664`. 
- `n_with_2_samples=144`. 
- `n_with_3_total=275`. 
- `n_with_4_total=209`. 
- `n_with_5_total=169`. 
- `n_with_10_total=75`. 
- `n_empty_label_occurrences=5`. 
- `n_numeric_labels=8`. 
- `n_classes_with_3_distinct_history=183`. 
- `n_classes_with_5_distinct_history=81`. 
- `n_classes_with_3_total_and_3_history=183`. 
- `n_classes_with_10_distinct_history`, `n_classes_with_10_total` `n_classes_with_10_total=75`, former per-class `n_distinct_history>=10` not chosen. 
- `n_distinct_history_per_class` `min=1`, `max=20`, `mean≈1.89`, `median=1`. 
- `n_distinct_clip=3.684`. 
- `n_clip`. 
- `n_source_original=UNKNOWN`. 
- `n_source_history=27`. 

**Top frecuentes** `PENSAR`105, `MUJER`102, `HOMBRE`83, `YO`81, `CAMINAR`52, `DOS`51, `NO`49, `QUÉ_`41, `YA`39, `MAMÁ`39. 
**Aprendo separate** `comer`72, `tú`63, `porcentaje`55, `sí`45, `cuánto`45, `bien`42, `yo`39, `dos`39, `proteína`37, `G-R`34. **No mezclar.** 

**Clases con insuficientes** si `n_min=3`: 808? No, `n_classes - n_with_3_total = 1.083 -275 = 808`. If `n_min=3`, `n_classes_with_3_distinct_history=183`. `n_classes_with_3_total` sin condición historia `275`. 
**n_min=5**: `1.083 -169 = 914`; `n_classes_with_5_distinct_history=81`. 
**n_min=10**: `1.083 -75 =1.008`. 

**Muestra `n_samples_insufficient`.** No `n_classes` remove proposal. 
**Muestra `n_class_balance`.** `class_weights` train-only hypothetical not created. 

---

## 4. Longitud de secuencias

`n_frames_per_clip` `min=1`, `max=129`, `mean≈19.86`, `median=17`. `p10=9`, `p90=34`, `p95=41`. `n_frames_short_1=17`, `n_frames_short_lt4=38`. 
`n_frames_total=73.158`. 
Per history `n_clips`, `n_distinct_raw_labels`, `n_frames`, `n_frames_mean`, `n_frames_median`, `n_frames_min`, `n_frames_max`, `n_samples_per_history`. 
`n_samples_per_history` `min=39`, `max=543`, `mean≈136.4`, `median=100`. 
`n_frames_per_history` `min=808`, `max=11.040`, `mean≈2.709`, `median=1.976`. 

**No `FPS` verified DGI156.** No `duration` claims. **`n_frames` not `n_duration`.** 
**Sequence policy.** Preserve original `n_frames`, `n_frames_original`, `n_frames_resampled`, `n_pad`, `n_truncate`, `n_short`; no frame→image; no convert video to one image; no auto discard `n_frames=1`. `n_frames=1`. 
Candidate `SEQ_LEN=32` **ASL current only**; for LSP evaluate `T` `p50`,`p90`,`p95`,`max`, per class + `n_frames` distribution; `padding`, `masks`, remuestreo `n_frames`. If `masks` not in original, don't invent. 
**Shape per frame:** hands-only raw `left21 + right21 = 42` `x`,`y`; proposed per-hand normalization + positions + `mask` **derived only if verified**; current ASL `90`, but **not assume LSP `n_features=90`.** 

---

## 5. Historias, fuentes y signantes

**History.** `n_distinct_history=27`, `Historias_vinetas_*`; group by `history`. `n_history`. 
**Source.** no original video/SRT/ELAN local; no source match; `n_source_original=UNKNOWN`; `n_source_video=UNKNOWN`; `n_source=UNKNOWN`. `n_source_history` verified. `numeric_id_source_local`, not global; `unique_name`, `instance_id`, `timestep`. 
**Signer.** `n_signer=UNKNOWN`, `n_signer_known=0`, `n_signer_unknown=3.684`. **Do not infer `n_signer` from `n_history=27`.** No `region`, `age`, `dialect`, `sex`, `n_signer`. 
**Clip.** `n_clip=3.684`, `n_distinct_clip`. 
**Sequence.** `n_frames`, `n_frames_start/end` not verified; `n_sequence`. 
**Duplicate.** no hash duplicate; check content + semantic + same history + source. 
**Source verification.** obtain official `Información de videos.tab`, `SRT`, `ELAN`, original `Videos`, `n_signer`, `n_source`, `n_source_video`; no invent. 

**Aprendo separate.** LSP-Aprendo verified `n_keypointed=2.281`, `n_source_video_name=2`, `ira_alegria`,`proteinas_porcentajes`, `n_dictionary=506`, `n_instances=2.311`, `n_missing=30`, `n_classes_without=7`, `signer_id=-1`. **Cannot combine independently while `n_groups=2`.** `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE`, `Meta`, `frame_start/end`, `n_frames` per sign ok but SRT not perfect; `Keypoints_retry` verified but original `Keypoints.rar` + `familia_2210` invalid + no replacement. 

---

## 6. Propuesta de partición agrupada `stratified_grouped_split`

**No output train/val/test in this phase.** Existing `reports/dataset_audit/manifests/LSP_PUCP_DGI156` **untouched**; no candidate `train_manifest`, `validation_manifest`, `test_manifest` under `reports/experiments`. 
If final approved, create **new** artifact, not modify originals. 

### Groups
Primary `group_id=history + source + id + timestamp + clip`. 
No per-frame. 
`group_by history`; `group_by source_video`; `group_by signer` **if verified**; `group_by clip`; `group_by sequence`; `group_by duplicate`. 
`source_video`, `history`, `clip`, `sequence`, `numeric_id`, `unique_name`, `frame_start`, `frame_end`. 
No cross split. 

### `stratified_grouped_split`
`n_classes`, `n_min`, `n_train`, `n_val`, `n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min`, `n_distinct_history`, `n_split_groups_min`. 
`n_val`,`n_test` names. 
**Classes with `n_total=1`,`n_total=2`, insufficient `n_distinct_history`, `n_val+n_test+n_train`, `n_source`, `n_signer`** cannot support independent validation; **do not force**. 
**Classes insufficient remain unassigned with reason**; no auto-merge. 
**No `n_min` chosen.** 

### Scenarios verified diagnostic — no classes selected
`E3A_candidate_scenarios.csv`. 

| `n_min` | `n_classes` total | `n_samples` | `n_classes_with_3_distinct_history` | `n_classes_with_5_distinct_history` | `n_classes_with_10_distinct_history` | ready |
|---:|---:|---:|---:|---:|---:|---|
| 3 | 275 | 2.732 | 183 | 81 | 21 | no |
| 5 | 169 | 2.374 | 140 | 81 | 21 | no |
| 10 | 75 | 1.775 | 72 | 59 | 21 | no |

Machine-readable `E3A_candidate_scenarios.csv` has exact per scenario. 
**Exact known `n_min=3`:** `n_classes=275`, `n_samples=2732`, `n_classes_with_3_distinct_history=183`, `n_samples_with_3_distinct_history=2340`, `n_classes_with_5_distinct_history=81`, `n_classes_with_10_distinct_history=21`. 
**Exact known `n_min=5`:** `n_classes=169`, `n_samples=2374`, `n_classes_with_3_distinct_history=140`, `n_classes_with_5_distinct_history=81`, `n_classes_with_10_distinct_history=21`. 
**Exact known `n_min=10`:** `n_classes=75`, `n_samples=1775`, `n_classes_with_3_distinct_history=72`, `n_classes_with_5_distinct_history=59`, `n_classes_with_10_distinct_history=21`. 
Do not use prose shorthand for percentages.

### Checks contra leakage
1 no sample_id overlap; 
2 no group overlap; 
3 no `clip` overlap; 
4 no `history` overlap; 
5 no `source` overlap; 
6 no `signer` overlap when verified; 
7 no `SRT` + `video` + `keypoint` + raw + segmented source in multiple splits; 
8 no duplicate content + normalized duplicates + derivative FAHXZY + PUCP305 + Aprendo + DGI156 cross dataset in classification splits; 
9 no `label_curation` transformations across splits; 
10 no frames. 

**Current existing Fase5 split checks:** no sample/group/source/history overlap where fields available, no per-frame. `n_groups=27`, `n_classes_missing_from_train=151`; cannot simply reuse current split. 
**Restricted diagnostic `StratifiedGroupKFold`:** on raw classes with `n_distinct_history>=3`, **183** can be evaluated; in a simple 3-fold test **128** classes appear in every test fold, **183** in any; no leakage from `StratifiedGroupKFold`; no label verification. **No final output.** 

**Split feasibility.** Currently **not** `READY_TO_TRAIN`. 
Blocked: `n_label_verified`, `n_min`, `n_val`, `n_test`, `n_source`, `n_signer`, `n_class_coverage`, `n_train`, scientific restricted `n_classes`. 

---

## 7. Propuesta de arquitectura: BiLSTM vs GRU vs LSTM

### Baseline recommended `BiLSTM` hands-only
**Current** `src/models.py::BiLSTM` **inspected**. 
- `nn.LSTM(input_dim, hidden=128, num_layers=2, batch_first=True, bidirectional=True, dropout=.3)`. 
- `norm`, temporal attention `score`, `head`. 
- current `SEQ_LEN=32`, current `LABELS=31`, **ASL model not LSP**. 
- `n_features=90` current ASL; proposed LSP hands-only `n_features` measured. 
- `n_params` measured skeleton `BiLSTM(90,1083)` **not trained** ~899.312, but no implementation in E3a. 
- `n_classes` actual curated `n_classes`, no `1.083` unless verified + enough samples. 
- `n_train`, `n_val`, `n_test`. 

**Justification**
- Is short isolated signs; temporal order + transitions; bidirectional context appropriate for `n_frames`, no requirement streaming first. 
- Keypoints smaller than raw video; no assume Transformer. 
- Hands-only simplest verified baseline; face+pose not included until `E5-E7`. 
- `n_samples` restricted; `n_classes` restricted; regularization `dropout`, early stopping, `weight_decay`, `class_weights` train-derived optional; no augmentation initial. 
- `n_source` + `n_signer` not verified; can't promise generalization. 
- `n_frames` short + long; remuestreo + masks. 

### GRU
**Pros** `n_params`, `n_memory`, `n_compute`, `n_epochs`, `n_frames`, `n_train`, easier on `n_samples`, fewer overfitting. 
**Cons** less capacity + no bidirectional variant chosen; baseline compare `n_params`, `n_epochs`, accuracy + per-class + inference. 

### LSTM
**Pros** explicit `n_gates`, stable temporal; baseline. 
**Cons** `n_params`, `n_memory`, `n_compute` vs GRU; BiLSTM already LSTM. 
**Compare** same splits + seed + `n_frames` + preprocessing + `n_epochs` + hyperparam budget; no result. 

### Not `Transformer`, not `CNN-LSTM`
- No insufficient `n_samples`, no verified `n_frames`, no `nonmanual`, no pre-trained LSP. 
- **CNN-LSTM** only if separate verified image branch + `n_frames` + per-clip source + no leakage; not E3a. 
- **Transformer** requires stronger justification + sufficient verified samples + baseline; no invent. 
- No pose/face in E3a. 

---

## 8. Propuesta de preprocesamiento

### Per hand
`left`,`right`; `n_points=21`. 
- `WRIST=0`, `MIDDLE_MCP=9`. 
- `scale=max(norm(pts[MIDDLE_MCP]-pts[WRIST]),1e-3)`. 
- `shape=(pts - pts[WRIST])/scale`. 
- `pos=pts[WRIST]`. 
- `mask`. 
- `n_missing`. 
- **No `z`.** No invent `n_conf`. 
- No delete `n_out_of_range`, `n_offframe`, `n_negative`, `n_above1`, `n_extreme`; record; no auto drop. 
- **No auto discard `face`, `pose`.** Face + pose remain separate E5-E7. 
- `mouthing` not in keypoint hands. 
- `n_coordinate_range`. 
- If `n_missing`, `n_mask`, imputation, `n_zero`, `n_mean`, `n_learned`, `n_drop` requires approved policy train-only. 
- `n_frames=1`. 

### Temporal
- `n_frames`, `n_frames_original`, `n_frames_resampled`. 
- `resample` + `padding`, `mask`, `n_short`, `n_long`, `n_truncate`, `n_pad`. 
- `T` choose `n_frames` after human + `n_class` analysis. no assume `32`. 
- `n_frames_annotated`, `n_frames_actual`. 
- `n_fps`. 

### Scaler
- `n_mean`, `n_std`, `n_min`, `n_max`, `n_eps`, `n_features`. 
- **Fit `mean`,`std` train only**; not `val`,`test`,`all`. 
- `n_train`. 
- `n_scaler=0`. 
- Don't overwrite `models/scaler_lstm`, `models/scaler_frames`, `models/scaler_tag`. 
- `n_missing` + `n_out_of_range` don't imply drop. 
- No scaler created. 

---

## 9. Riesgos de sobreajuste

- **n_samples** small; **n_singletons**664; **n_with_2**144; **n_classes**1.083; `n_samples_per_class` imbalance `min1 max105`. 
- `n_classes_missing_from_train`; `n_val/test per class` insufficient; `n_classes_with_all_three` low. 
- `n_histories=27`, `n_source`; `n_signer=UNKNOWN`. 
- **n_frames** short + long; `n_frames=1`. 
- **Variants** `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUE`, `HUMMM`, `SENTIR_`, `FRIO`, `FRÍO`, `FRIÓ`, `TU/TÚ`, `AQUÍ`, etc. no auto clean. 
- **n_classes** `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `label_original_empty`, numeric. 
- `n_nonmanual` not annotated; `mouthing`,`facial`,`head`,`shoulder`,`order`,`context`. 
- **n_duplicate** + repeated sources + source leakage. 
- **n_scaler** leakage + val/test. 
- **n_hyperparameter** test leakage + cherry picking. 
- **n_augmentation** inappropriate for LSP + masks. 
- **n_source** training + test same history; no independent signer. 
- **n_class_balance** macroF1 + per-class + confusion + `n_unknown`. 
- `n_train`, `n_val`, `n_test` small `n_val_per_class`, `n_test_per_class`. 

---

## 10. Limitaciones

**Scientific**
- No human verified `n_classes`. 
- No reliable `n_signer`, `n_source`, `n_region`, `n_dialect`. 
- No independent test; no source-independent + signer-independent eval. 
- No `SRT`, `ELAN`, `sentence`, `order`, `nonmanual`, `facial`, `pose` ground truth verified. 
- LSP `n_frames`, pose/face present but actual detection not verified; no `z`, no confidence. 
- No LSP `z`, `mouthing`. 
- No `face468` `nonmanual`. 
- No `S`,`E`, `S`, `E`, `S`, etc ASL confusion relevant; ASL separate. 
- `label_verified`, not `label_clean`. 
- **n_classes** raw not `n_classes_final`. 
- No generated translation; no `n_dictionary`. 
- No complete bidirectional, no natural conversation, no sequence/frases. 
- No `E1/E2`, no `E3a`, no `E4`. 
- No results. 

**Technical**
- `n_pose`, `n_face`, no `n_z`, no `n_masks`, `n_out_of_range`. 
- no FPS/source verification DGI156. 
- `numeric_id` source-local. 
- `Keypoints_retry`, original invalid + `Keypoints.rar`. 
- Aprendo `n_groups=2`, `n_missing`, `SRT`, `Meta`, `n_signer`. 
- PUCP305, DGI156 full, `.partial`, invalid. 

---

## 11. Criterios objetivos para autorizar entrenamiento / `READY_TO_TRAIN`

**Dataset**
- `n_labels` `label_original`, `label_verified` documented per class + `n_doubtful=0` **in accepted restricted subset**; no global `n_doubtful=0` demand if simply restricted but restricted still no invent. 
- `n_classes` `n_classes_min`, `n_samples_per_class`, `n_min`, `n_train`, `n_val`, `n_test`, `n_val_per_class`, `n_test_per_class`, `n_train_per_class`. 
- `n_samples` `n_train`, `n_val`, `n_test`. 
- `n_distinct_history`, `n_histories`, `n_source`, `n_source_video`, `n_source_min`, `n_signer`, `n_signer_min`. 
- `n_clip`, `n_sequence`, `n_duplicate`. 
- no `n_partial`, no invalid, `n_missing_policy`. 
- `n_frames`, `n_frames_distribution`, `n_frames_min`, `n_frames_max`, `n_frames_mean`, `n_frames_median`, `n_frames_p90`, `n_frames_p95`, `n_frames_anomaly_policy`. 
- no auto exclusion `n_singleton`; exclusions documented `n_excluded`, `n_reason`. 
- `n_classes_missing_from_train=0`, `n_classes_with_insufficient_val/test=0`, `n_val_per_class`, `n_test_per_class`. 
- `n_distinct_history`, `n_source`, `n_signer`, `n_clip`, `n_duplicate`, `n_leakage=0`. 
- `n_scaler` fit train; `n_scaler_leakage=0`. 
- `n_face`, `n_pose`, `n_hand`; **hands-only**. 
- license + attribution + CC0. 

**Split**
- `train_manifest`, `validation_manifest`, `test_manifest`. 
- `stratified_grouped_split`. 
- `seed`. 
- no `sample_id`, `group`, `history`, `source`, `clip`, `sequence`, `signer`, `duplicate`, `SRT`, `video`, `keypoint`. 
- no `val/test`. 

**Scientific**
- `n_human` LSP speaker + intérprete + lingüista. 
- test `n_test`, no test used scaler/hyperparam. 
- `n_metrics`, `n_per_class`, `n_confusion`, `n_source`, `n_signer`, `n_unknown`, `n_calibration`, `n_inference`, `n_FPS`, `n_latency`, `n_size`. 
- reproducible `config`, `hyperparams`, `checkpoint`, `history`, `scaler`, `classes`, `seed`, `hardware`. 
- **No `READY_TO_TRAIN` until human + n_min + split + labels + acceptance verified.** 

---

## 12. Archivos consultados + artefactos creados

### Consulted
- `reports/dataset_audit/NEXT_STAGE_READINESS_REPORT.md`
- `reports/dataset_audit/PHASE_2_TO_5_REPORT.md`
- `reports/dataset_audit/FINAL_DIAGNOSTIC.md`, `dataset_audit`. 
- `dataset_inventory`, `dataset_compatibility`, `class_inventory`, `data_quality`, `duplicate`, `duplicate_exclusions`, `missing`. 
- `label_curation`, `labels_original`, `label_variants`, `label_curation_summary`. 
- `recovery_resources`, `keypoint_schema`, `aprendo_instance`, `srt`, `correspondence`. 
- `manifests`, `leakage`, `manifest_index`, `scaler_train_only`. 
- `src/config`, `preprocessing`, `dataset`, `models`, `train`, `inference`, `realtime`, `reverse`, `conversacion`. 
- `XXXX...pkl`. 

### Created in E3a preparation
- `reports/experiments/E3A_PREPARATION_REPORT.md`. 
- `reports/experiments/E3A_class_distribution.csv`. 
- `reports/experiments/E3A_human_review_catalog.csv`. 
- `reports/experiments/E3A_history_distribution.csv`. 
- `reports/experiments/E3A_candidate_scenarios.csv`. 
- `reports/experiments/E3A_diagnostic_classes.csv`. 
- `reports/experiments/E3A_class_distribution_summary.json`. 

### Not created
- no `train_manifest`, `validation_manifest`, `test_manifest`. 
- no scaler; no checkpoint; no model; no result. 
- no `label_verified`. 
- no source/dataset changes. 

---

## STOP

**E3a técnicamente `PARTIALLY_PREPARED`; no `READY_TO_TRAIN`.** Falta revisión humana verificada + `n_min`,`n_classes`,`n_train`,`n_val`,`n_test`,`n_val_per_class`,`n_test_per_class`,`n_source`,`n_signer`, clases suficientes + split + `n_doubtful`. No train. No implement. No E3a. No E1–E11. Espero autorización expresa.
