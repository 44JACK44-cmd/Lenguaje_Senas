# E3A_EVIDENCE_RECOVERY_REPORT — Recuperación de evidencia visual + revisión humana LSP

**Estado:** `PARTIALLY_PREPARED`  
**Scope.** Sólo investigación + documentación. No se entrenó; no se ejecutó E3a; no se ejecutó E1–E11; no se implementó; no se modificó código; no se modificó dataset original; no se movió ni eliminó; no se sobrescribió checkpoint/scaler/resultado; no se descargó nuevo recurso; no `.partial`; no invalid package; no `label_verified`; no invented labels/translations/equivalences/sources/signers/metadata; ASL separate. 

---

## 1. Resumen ejecutivo

**DGI156 local verified keypoints** no significa evidencia visual original. La copia `XXXX_LSP_peru1235_Keypoints` trae **3.684 PKL**, no `Videos`, no `SRT`, no `ELAN`, no `Información`, no original source video, no per-instance `frame_start`,`frame_end`. No `n_signer`. 

**Official `LSP-PUCP-DGI156` v2.0** `hdl:20.500.12534/OJYYYS` publica paquete completo `Videos.tar`, `Keypoints.tar`, `SRT.tar`, `Información de videos.tab`. But it is **not** recovered locally; no checksum validated; no complete correspondence verified. 

**Samples:**
- `n_samples=3.684`.
- `n_samples_with_valid_keypoints=3.684`. 
- `n_samples_with_keypoint_valid=3.684`. 
- `n_samples_with_original_video=0`. 
- `n_samples_with_srt=0`. 
- `n_samples_with_frame_start_end=0`. 
- `n_samples_with_metadata=0`. 
- `n_samples_with_source_original=0`. 
- `n_samples_with_signer=0`. 
- `n_samples_with_verified_label=0`. 
- `n_samples_with_human_review=0`. 
- `n_samples_with_visual_evidence_original=0`. 
- `n_samples_with_visual_evidence_keypoint=3.684` **keypoint-only**. 
- `n_samples_pending_evidence=3.684`. 
- `n_samples_pending_human=3.684`. 

**No originals recovered**; no artificial `n_video`, `n_srt`, `n_frame_start`. 

---

## 2. Recursos oficiales identificados

### LSP-PUCP-DGI156
- Dataset https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FOJYYYS&version=2.0 . 
- Handle https://hdl.handle.net/20.500.12534/OJYYYS . 
- PeruSIL https://www.sign-lang.uni-hamburg.de/lrec/pub/22013.html . 
- **CC0 1.0**. 
- Official title `Lengua de Señas Peruana (LSP) PUCP-DGI156`, version2. 
- Official description: original + segmented videos, `SRT`, `pkl`, `pose`, `hands`, `face`, `27 keypoint landmarks`; local verified **543 `x`,`y` points/frame** discrepancy. 

### `Videos.tar`
- Official file id `14427`. 
- `https://datos.pucp.edu.pe/api/access/datafile/14427`. 
- size `1.078.811.648`. 
- `md5=3bdc92bae940846a52a9c5374d12de21`. 
- `pid=hdl:20.500.12534/OJYYYS/ZGR3R2`. 
- **Not recovered.** Local `Videos.tar.partial` exists size **0**; not use; no checksum; no extraction. 

### `Keypoints.tar`
- Official file id `14428`. 
- `https://datos.pucp.edu.pe/api/access/datafile/14428`. 
- size `723.681.280`. 
- `md5=706632fc01c1213d901eec0693d4d75c`. 
- `pid=hdl:20.500.12534/OJYYYS/QRYAMU`. 
- **Not recovered in data/downloads**; no checksum; no re-download. 
- But user-supplied `XXXX_LSP_peru1235_Keypoints` has **3.684 PKL**; no individual original `Keypoints.tar`. 
- No claim local extracted `XXXX` equals checksum `706632...` unless full `Keypoints.tar` verified. 

### `SRT.tar`
- Official id `14429`. 
- `https://datos.pucp.edu.pe/api/access/datafile/14429`. 
- size `196.096`. 
- `md5=f31f59c5e84a1c74b2ebb2505b404129`. 
- `pid=hdl:20.500.12534/OJYYYS/8I3H4Y`. 
- **Not recovered**; no SRT local in DGI156; no match. 

### `Información de videos.tab`
- Official id `14626`. 
- `https://datos.pucp.edu.pe/api/access/datafile/14626`. 
- size `2.296`. 
- `md5=df959704c3f22959edb4a6805e9e1b84`. 
- `originalFileName=XXXX_LSP_peru1235_Información.de.videos.csv`. 
- `originalFileFormat=text/csv`, `format=original`. 
- `pid=hdl:20.500.12534/OJYYYS/ZFIK9R`. 
- Content per official: participants + history; flags video frames; `n_rows` official `27 observations`; `n_variables=10`. 
- **Not recovered**; no `n_signer`. 

### Recovery attempts documented
`data/downloads/LSP_PUCP_DGI156/recovery_report.json`. 
- `Videos.tar` `NOT_READY`, `partial_size=0`, connection reset + DNS. 
- `Keypoints.tar` `NOT_READY`, no checksum. 
- `SRT.tar` `NOT_READY`, no checksum. 
- `Información de videos.tab` `NOT_READY`, no checksum. 
- no download in this readiness/evidence phase. 

### Related **not** recovered `PUCP305`
- `PUCP305` `hdl:20.500.12534/JU4OLG`; local invalid ZIP; MD5 mismatch; no extraction; no original video evidence. CC BY-NC research. 
### `FAHXZY`
- 38 test videos; derived PUCP305; no independent matching to DGI156. 
### `Aprendo`
- `Aprendo` verified retry keypoints + 2.283 videos + `SRT` + `SRT_SIGN`,`SRT_SENTENCE`,`SRT_VOICE`, `frame_start`,`frame_end`, `dict`; **only two sources**; `n_signer=-1`; separate. 
- No indiscriminate matching to `Historias_vinetas`. 
### `LSP Sesiones`
- 4 raw videos; no labels/SRT keypoints verified; separate. 

---

## 3. Recursos recuperables y no recuperables

### Recuperable local (no re-download)
- `pose33`, `left_hand21`, `right_hand21`, `face468`. 
- `x`,`y`; shape numeric finite no-all-zero; no `z`, no confidence, no masks. 
- `n_frames` per clip; `n_frames_total=73.158`. 
- `label_original`. 
- `history_id`. 
- `sample_id`. 
- `numeric_id_source_local`. 
- `n_distinct_history=27`. 
- `n_distinct_raw_labels=1.083`. 
- No duplicates by hash. 
- Key point `PKL`. 
- Keypoint visualization possible **only as keypoint rendering**; **no original visual label verification**. 

### No recuperable local
- `video_original`. 
- `video_checksum`. 
- `srt_reference`. 
- `srt_sign`, `srt_sentence`, `srt_voice`. 
- `frame_start`, `frame_end`. 
- `source_video_name` original. 
- `n_source`. 
- `n_signer`. 
- `n_region`, `n_dialect`. 
- `mouthing`, `nonmanual`, `facial`, `pose`, `hand`, `body`, `order`, `sentence`, `context`. 
- `label_verified`. 
- `n_distinct`. 
- `n_duplicate` semantic. 

---

## 4. Correspondencias verificadas y no verificadas

### `E3A_evidence_recovery_correspondence.csv`
One row per sample. Requested fields:
`sample_id`, `label_original`, `history`, `keypoint_path`, `video_original_path`, `video_checksum`, `srt_reference`, `frame_start`, `frame_end`, `n_frames`, `evidence_status`. 
Others `n_keypoint_valid`, `n_video_original`, `n_srt`, `n_source_original`, `n_signer`, `label_verified`. 

### Per sample verified
- `keypoint_path` exists + PKL readable for **3.684**. 
- `sample_id` `LSP-PUCP-DGI156::history::stem`. 
- `label_original`. 
- `history`. 
- `n_frames`. 
- `label_original` preserved. 
- no `n_video`, `n_srt`, `n_frame_start`, `n_source`, `n_signer`. 

### PKL internal structure
- `stem=ETIQUETA_ID`. 
- `label_original`. 
- `numeric_id`. `numeric_id` repeated in one history; `numeric_id` not global; no `unique_name`. 
- `n_frames` actual per PKL. 
- no `frame_start`,`frame_end`. 
- no `fps`. 
- no `source_video_name`. 
- no `n_signer`. 

### Correspondence test results
- `n_sample_id=3.684`. 
- `n_distinct_sample_id`. 
- `n_distinct_history=27`. 
- `n_distinct_clip`. 
- `n_keypoint_valid`. 
- `n_duplicate`. 
- `n_video`, `n_srt`. 
- no match `video_original`, `SRT`, `ELAN`, `Información`. 
- no claim from numeric `id`. 
- no match Aprendo or ASL. 

### Not forced
No matching `PKL→video`, `SRT→glossa`, `SRT→timestamp`, `source→history`, `signer→history`, `label→translation`, `variant→label`, `n_distinct`. No `n_min`. 

---

## 5. Muestras con evidencia visual

### `n_video_original=0`. 
**No original video samples recovered.** 
No `n_srt=0`, no `n_frame_start/end=0`. 
**3.684 samples keypoint-only.** 

### `n_keypoint_visual` 
- `pose`, `face`, `left`,`right`. 
- rendered preview **not claimed**; no generated preview counted. 
- Key point evidence cannot verify whether `label_original` refers to correct LSP sign when no original video. 
- `n_doubtful`, `n_variants`, `n_question`, `n_empty`, numeric labels require human review. 
- `n_distinct_raw=1.083`. 
- `n_singletons=664`. 
- `n_variants=68`. 
- no `n_verified`. 

### What can be inspected human
- Keypoint `PKL` can be rendered in skeleton view **if reviewer has tool**; original label verification still needs video. 
- **No rendered preview was created.** 

---

## 6. Muestras pendientes

**All `n_samples_pending_evidence=3.684` for original video/SRT/source/signer + human verification.** 
Categories:
- `n_samples_pending_video`. 
- `n_samples_pending_srt`. 
- `n_samples_pending_frame`. 
- `n_samples_pending_source`. 
- `n_samples_pending_signer`. 
- `n_samples_pending_label`. 
- `n_samples_pending_review`. 
- `n_samples_pending_scientific`. 

Per class `n_doubtful`, `n_singleton`, `n_with_2`, `n_variant`. 
No classes auto removed. No `n_classes_final`. 

---

## 7. Procedimiento de revisión humana

Use `E3A_human_review_worklist.csv`, `E3A_evidence_recovery_correspondence.csv`, `E3A_human_review_catalog.csv`. 

### Requisito de evidencia
To mark `label_verified`, reviewer needs:
1. Original video `video_original_path`, not `.partial`, not invalid. 
2. `video_checksum`, matching official `Videos.tar` `md5=3bdc92bae940846a52a9c5374d12de21` then per-video checksum. 
3. Locate sample `sample_id`, `label_original`, `history`. 
4. `n_frames`, `fps`, `n_frames_start`, `n_frames_end`; if no `SRT`, view full segmented sign; if `SRT`, `SRT_SIGN` match. 
5. Replay slow, inspect LSP form + `nonmanual`, `mouthing`, `facial`, `pose`, `order`, `context`. 

### Reviewer fields
`label_original`, `label_verified`, `label_confirmation`, `label_corrected_proposal`, `label_verified_status`, `reviewer`, `review_date`, `evidence`, `observations`, `nonmanual_observations`, `n_doubtful`, `n_source`, `n_signer`. 

### Reviewer choices
- `CONFIRMAR`. 
- `RECHAZAR`. 
- `CORREGIR_PROPUESTO`. 
- `PENDIENTE`. 
No auto. 
`label_original` unchanged; `label_verified`, not `label_clean`. 
If no video evidence, `label_confirmation=PENDIENTE`; `pending_evidence`. 
No `label_verified=true`. 
No invented `label_verified`. 

### Required human
**LSP speaker** + intérprete + lingüista. `n_human`. 
No `n_signer`. 
**No classes selected automatically.** 

### Fields `n_min`, `n_classes`, `n_train`, `n_val`, `n_test`
Only after review: `n_min`, `n_classes`, `n_train`, `n_val`, `n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min`. 

---

## 8. Escenario diagnóstico `n_min=5`

**Not selected.** `n_min=5`. 
**Classes candidate** `n_samples_per_class >=5`. 
**Source** `E3A_scenario_detail`, `E3A_candidate_scenarios`, `E3A_nmin5_evidence_assessment`, `E3A_diagnostic_classes`. 

### Real recalculation
- `n_candidate_classes=169`. 
- `n_samples=2.374`. 
- `n_samples_per_class` `min=5`, `max=105`, `mean≈14.05`, `median=8`. 
- `n_distinct_history_per_class` `min=1`, `max=20`, `mean≈5.45`, `median=4`. 
- `n_distinct_history=27`. 
- `n_classes_with_3_distinct_history=140`. 
- `n_classes_with_5_distinct_history=81`. 
- `n_classes_with_10_distinct_history=21`. 
- `n_distinct_source_verified=0`. 
- `n_video_original_recoverable_local=0`. 
- `n_keypoint_samples_available=n_samples`. 
- `n_srt_reference=0`. 
- `n_signer_verified=0`. 
- `n_label_verified=0`. 
- `n_grouped_split_valid=0`. 
- `n_train`, `n_val`, `n_test`. 
- `n_val_per_class`, `n_test_per_class`, `n_train_per_class`. 

### Cumulative filters `n_min=5`
| Condition | `n_classes` | `n_samples` |
|---|---:|---:|
| `n_min=5`, no other filter | **169** | 2.374 |
| + `n_distinct_history>=3` | **140** | check CSV |
| + `n_distinct_history>=5` | **81** | check CSV |
| + verified original video | **0** | 0 |
| + verified source | **0** | 0 |
| + verified signer | **0** | 0 |
| + `label_verified` | **0** | 0 |
| + valid `stratified_grouped_split` + `n_val/test` + `n_duplicate` + `n_scaler` + `n_min` + `n_classes` + `n_train` + acceptance | **0** | 0 |

### `n_distinct_history`, not `n_signer`. 
`n_distinct_history` cannot establish `n_signer`. `n_history` cannot establish `n_source`. 
`n_source` unknown. `n_signer` unknown. 

### Grouped split diagnostic
- `n_min=5` class total sufficiency is not enough. 
- `n_distinct_history`, `n_distinct_source`, `n_distinct_signer`, `n_val`, `n_test`, `n_val_per_class`, `n_test_per_class`, `n_duplicate`. 
- **No random sample/frame.** 
- No split output. 
- No scaler. 
- Current `n_min=5` recommendation remains **diagnostic only**. 

---

## 9. Bloqueos restantes

1. `Videos.tar` + `Videos.tar.partial`; size 0; no checksum; no originals. 
2. `Keypoints.tar`; no checksum; but local keypoint already verified separately. 
3. `SRT.tar`; no SRT. 
4. `Información de videos.tab`; no metadata. 
5. `frame_start`, `frame_end`, `n_frames_start`. 
6. `n_source`, `n_source_original`, `n_source_video`. 
7. `n_signer`. 
8. `label_verified`, `n_human`. 
9. `n_min`, `n_classes`, `n_train`, `n_val`, `n_test`. 
10. `n_val_per_class`, `n_test_per_class`, `n_train_per_class`. 
11. `n_leakage`. 
12. `n_variant`, `n_doubtful`. 
13. `n_distinct`, `n_duplicate`. 
14. `nonmanual`, `mouthing`, `sentence`, `order`. 
15. `PUCP305`, `Aprendo`, `LSP_Sessions`, `FAHXZY`. 
16. Official server/network pending; no new downloads authorized. 
17. `n_classes` raw not `n_classes_final`. 
18. no independent `n_val`,`n_test`, no `n_source`, no `n_signer`. 

---

## 10. Próximos pasos concretos

1. User grants explicit permission + source to recover `Videos.tar`, `SRT.tar`, `Información de videos.tab`, `Keypoints.tar`. 
2. Recover + verify official `md5`, `size`, `is_zip`, `tar`, per-file checksum, extraction to **new** dirs. 
3. Build sample map `sample_id`,`label_original`,`history`,`keypoint_path`,`video_original_path`,`video_checksum`,`srt_reference`,`frame_start`,`frame_end`,`n_frames`,`fps`,`n_signer`,`n_source`. 
4. Verify which `SRT` type `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE`; do not conflate. 
5. LSP human review `label_verified`, `n_doubtful`, `n_variant`, no semantic merge. 
6. Evaluate `n_min=3`,`n_min=5`,`n_min=10` **with evidence**; choose `n_min`,`n_classes`,`n_train`,`n_val`,`n_test`. 
7. Create `stratified_grouped_split`, `n_leakage`, `n_duplicate`, `n_source`, `n_signer`, `n_history`. 
8. Fit scaler **train only** separately. 
9. Only after explicit authorization, train baseline `BiLSTM` vs `GRU` vs `LSTM`, not `Transformer`, no `CNN-LSTM`. 
10. Stop checkpoint. 

### Artifacts created in this phase
- `reports/experiments/E3A_EVIDENCE_RECOVERY_REPORT.md`. 
- `reports/experiments/E3A_evidence_recovery_correspondence.csv`. 
- `reports/experiments/E3A_nmin5_evidence_assessment.csv`. 

### No `READY_TO_TRAIN`. **Stop.** Wait explicit authorization.