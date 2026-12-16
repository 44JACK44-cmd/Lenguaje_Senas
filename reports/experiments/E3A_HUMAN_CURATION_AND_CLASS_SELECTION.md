# E3A HUMAN CURATION AND CLASS SELECTION — Fase de curación humana y selección experimental LSP

**Estado:** `PARTIALLY_PREPARED`  
**No se ejecuta E3a. No se entrena. No se implementa. No se modifica. No se inventa.** `label_original` intacto; `label_verified` vacío. No `n_classes_final`, no `n_min`, no `n_train`, no `n_val`, no `n_test`. No split final. 

---

## 1. Objetivos

1. Distribución detallada por clase.
2. Distribución por historia.
3. Longitud de secuencia.
4. Catálogo revisión humana.
5. Propuesta de clases `n_classes` + `n_min`.
6. Fuente/signante verificables.
7. `stratified_grouped_split`.
8. `n_val`/`n_test`, `n_train`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_signer`, `n_classes`.
9. Primer experimento **reproducible** condicionado a aprobación.
10. `READY_TO_TRAIN`. 

---

## 2. Distribución de clases (real)

**Source** `E3A_class_distribution.csv`, `E3A_class_distribution_summary.json`. 
`n_total=3.684`; `n_classes_raw=1.083`. 
`label_original`, `n_samples`, `n_clips`, `n_distinct_clip`, `n_distinct_history`, `n_histories`, `n_source`, `n_signer`, `n_frames`, `n_variants`. 
**Diagnostic classes** `E3A_diagnostic_classes.csv`, scenarios `n_min3`, `n_min5`, `n_min10`; `not_selected=true`, `scientific_ready=false`, `label_verified=""`. No automatic class selection. 
**Verified** `n_label_verified=0`. 

### `n_samples_per_class`
- `min=1`; `max=105`; `mean≈3.40`; `median=1`. 
- `n_singletons=664`. 
- `n_with_2_samples=144`. 
- `n_with_3_total=275`. 
- `n_with_4_total=209`. 
- `n_with_5_total=169`. 
- `n_with_10_total=75`. 
- `n_empty=5`. 
- `n_numeric=8`. 
- `n_doubtful` **flag** `n_doubtful_names=94` **heuristic name review, not confirmed invalid**. 
- `n_variant_groups=68`. 
- `n_samples_insufficient` no arbitrary `n_min`. 

**Top raw classes** `PENSAR`, `MUJER`, `HOMBRE`, `YO`, `CAMINAR`, `DOS`, `NO`, `QUÉ_`, `YA`, `MAMÁ`. 
**No** `SORRY`, `THANKYOU`, `HELLO`, `YES` automatic equivalence. 
**No** `GRACIAS`, `HOLA`, `PERDÓN`, `SÍ`, `NO`, etc invented. `SÍ` + `SI` variants `SI`,`SI_`,`SÍ`,`SÍ_`, not merged. 
**No** `NIÑO` + `NIÑA`, no `DIFICIL` + `DIFÍCIL`, no `FRIO` + `FRÍO`, no `QUÉ` + `QUÉ_`. 
**No** `label_original_empty`, numeric `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `saludable?`, `qué?`, etc removed. 

### Clases con suficientes / insuficientes muestras
- If `n_min=3`, **275** have `n_samples>=3`, but only **183** also have `n_distinct_history>=3`. 
- If `n_min=5`, **169** `n_samples>=5`, but only **81** `n_distinct_history>=5`. 
- If `n_min=10`, **75** `n_samples>=10`, but `n_distinct_history` check actual CSV. 
- Singletons cannot train + validate + test. `n_samples=2` cannot support three-way. 
- More `n_samples` doesn't guarantee per-class val/test if concentrated in one history. 
- No classes selected by highest `n_metric`, no `n_min` set. 

---

## 3. Distribución por historia

**File** `E3A_history_distribution.csv`. 
- `n_distinct_history=27`. 
- `history_id`, `source_video_name`. 
- `n_clips`. 
- `n_distinct_raw_labels`. 
- `n_singleton_within_history`. 
- `n_frames_total`, `n_frames_min`, `n_frames_max`, `n_frames_mean`, `n_frames_median`. 
- `n_samples_per_history` `min=39`, `max=543`, `mean≈136`, `median=100`. 
- `n_frames_per_history` `min=808`, `max=11.040`, `mean≈2.710`, `median=1.976`. 
- `n_source_original_video=UNKNOWN`. 
- `n_signer_unknown`. 
- **Do not infer `n_signer`.** 27 histories != 27 signers. 
- `n_distinct_history_per_class` `min=1`, `max=20`, `mean≈1.89`, `median=1`. 
- `n_history_per_class`. 
- Groups `Historias_vinetas_*`. 

**Required source recovery** `Información de videos.tab`, `Meta`, `SRT`, `ELAN`, `source_video`, `history`, `signer`. 

---

## 4. Longitud de secuencias

**File** `E3A_class_distribution.csv`, history. 
- `n_frames_per_clip` `min=1`, `max=129`, `mean≈19.86`, `median=17`. 
- `p10=9`, `p90=34`, `p95≈41`. 
- `n_frames_total=73.158`. 
- `n_frames_short_1=17`. 
- `n_frames_short_lt4=38`. 
- Per-class `n_frames`, `n_frames_mean`, `n_frames_median`, `n_frames_min`, `n_frames_max`, `n_frames_p10`, `n_frames_p90`, `n_frames_p95`. 
- `n_frames_invalid=0` in verified `Keypoints_retry`; original `familia_2210` invalid in original extraction, not claim all original. 
- no FPS verified; no duration. 
- **No auto discard** short + long. 
- **No fixed `SEQ_LEN=32`.** `T` choose after per class + `n_min`. `n_pad`,`n_truncate`. 

---

## 5. Catálogo de revisión humana

**File** `E3A_human_review_catalog.csv`. 
Fields `label_original`, `label_verified`, `label_verified_status`, `label_safe_candidate`, `label_normalized_candidate_crude`, `n_samples`, `n_distinct_history`, `n_distinct_clip`, `n_frames`, `n_variants`, `n_singleton`, `n_doubtful`, `n_source`, `n_signer`, `reviewer`, `review_date`, `review_notes`, `review_status`, `exclusion_reasons`. 

### Regla `label_original→label_verified`
- `label_original` cannot change. 
- `label_verified` **requires** documented human verification `reviewer`, `review_date`, `review_notes`, `evidence`. 
- No `label_verified=true` automatic. 
- `label_verified` does not equal `label_safe_candidate`. 
- `label_safe_candidate` only NFC + trim + collapse. 
- `label_normalized_candidate_crude` only diagnostic; no semantic. 
- `label_variant` + `label_variant` no auto merge. 
- `label_verified` cannot invent `translation`, `asl`, `spanish`, `LSP`, `source`. 

### Review questions
1. `label_original` correcta? 
2. `label_verified` vs `label_original` correction? 
3. variante ortográfica vs distinta seña? 
4. `Ñ`, tildes, puntuación, `_`, `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUE`, `HUMMM`, etc? 
5. fingerspelling, compound, lexicalized, phrase, `nonmanual`, `mouthing`, `context`. 
6. `n_frames`, `n_frames_start/end`, `n_frames_anomaly`. 
7. source + history + clip correct. 
8. `n_signer`, `region`, `n_signer` match. 
9. `n_distinct` source + leakage. 
10. `n_doubtful`. 
11. `label_original_empty`, numeric, `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, etc. 
12. `SRT`, `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE` match if used. 

### Revisión por clase + por instancia
- `n_samples`, `n_histories`, `n_source`, `n_signer`. 
- per instance `frame_start`, `frame_end`, `n_frames`, `nonmanual`. 
- no instance invent. 

### Quién
- **LSP speaker** + intérprete + lingüista. 
- no assume one majority variant. 

---

## 6. Propuesta de clases + parámetros

### Requisitos
`n_classes`, `n_min`, `n_train`, `n_val`, `n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min`, `n_distinct_history`, `n_distinct_clip`, `n_duplicate`. 
`n_min` must be chosen from statistical requirement + scientific goal + human review, **not** maximizing accuracy. 
`n_val`,`n_test` adequate per class; no leakage. 
`n_val` not `validation` vs `val`. 
`n_classes` cannot simply set `n_classes=1083`. 
**No `n_classes_final`.** 

### Scenario `n_min` diagnostic, not classes selected

| `n_min` | `n_classes` | `n_samples` | `n_classes_with_3_distinct_history` | `n_classes_with_5_distinct_history` | `n_classes_with_10_distinct_history` |
|---:|---:|---:|---:|---:|---:|
| **3** | 275 | 2.732 | 183 | 81 | 21 |
| **5** | 169 | 2.374 | 140 | 81 | 21 |
| **10** | 75 | 1.775 | 72 | 59 | 21 |

### Options

#### Option A `n_min=3` — pilot diagnostic only
- `n_classes_with_3_distinct_history=183`. 
- `n_samples_with_3_distinct_history=2340`. 
- `n_val_per_class`,`n_test_per_class` `1` **hypothetical diagnostic**, no claim robust. 
- `n_train_per_class` at least `1` in restricted; but `n_train` total no. 
- Fast but weak per-class stats; no scientific validation. 
- Requires human labels + source + no leakage + `n_val/test`. 

#### Option B `n_min=5` — **recommended diagnostic pilot if human review confirms** (not applied)
- `n_classes=169`, `n_samples=2374`, `n_classes_with_5_distinct_history=81`. 
- Better class coverage + source diversity than `n_min=3`, but `n_val=1`,`n_test=1` still weak. 
- `n_train`,`n_val`,`n_test`,`n_val_per_class`,`n_test_per_class` not final. 
- `n_classes` subset human curated; no artificial remove. 

#### Option C `n_min=10` — robust pilot conditional
- `n_classes=75`, `n_samples=1775`. 
- Fewer classes but more per-class data. 
- Better `n_val/test` if source/signer distribution permits. 
- No claim `n_classes_with_10_distinct_history=21` means ready. 
- Human choice + val/test target. 

**Recommendation if a single diagnostic scenario is required:** **Option B**, only for a first restricted LSP pilot after human verification; **not selecting classes now**. 

### No artificial filtering
No classes removed to improve metrics. No merging `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUE`, `HUMMM`, `FRIO/FRÍO/FRIÓ`, etc. No `label_verified` invented. 

---

## 7. `stratified_grouped_split`

**Strategy** `stratified_grouped_split`. 
**Group** `history`, `source`, `clip`, `sequence`, `id`, `timestamp`, `signer`, `duplicate`. 
**No** random frame/sample split. 
**No** random sample fallback. 
**No** per-frame. 
**No** per-class random if source same. 

### Split `train`,`validation`,`test`
- `n_train`,`n_val`,`n_test`. 
- `n_train`,`n_val`,`n_test`,`n_total`. 
- `n_val`,`n_test`. 
- `n_val_per_class`,`n_test_per_class`,`n_train_per_class`. 
- `n_classes`. 
- `n_classes_missing_from_train=0`. 
- `n_classes_with_insufficient_val/test=0`. 
- `n_val`,`n_test`,`n_source`,`n_signer`. 

### Leakage checks
- no sample id. 
- no `group`. 
- no `history`. 
- no `source`. 
- no `signer`. 
- no `clip`. 
- no `sequence`. 
- no `duplicate`. 
- no `SRT`,`video`,`keypoint`, raw + segmented. 
- no scaler leakage. 
- no `label_merge`. 
- no ASL/LSP. 
- no test influence. 
- no `n_min` selected because metric. 

### Current verified evidence
- `n_leakage=0` in current Fase5 for `n_train/n_val/n_test`. 
- But current `n_classes_missing_from_train=151`. 
- Current `n_classes_with_all_three=51`. 
- Current `n_groups=27`. 
- current `n_classes_in_train=931`, `n_val=227`,`n_test=190`. 
- Cannot reuse current `n_split`. 
- `n_classes_with_3_distinct_history=183`. 
- Diagnostic `StratifiedGroupKFold` `n_min=3` on raw classes `n_distinct_history>=3` `n_classes=183`, no leakage; **no label verification; no final output.** 
- Aprendo `n_groups=2` blocked. 
- no scaler. 

### If insufficient
**BLOCKED**; no forced `n_classes`, no fake classes, no artificial duplicates, no merging. `n_excluded`, `n_reason`. 

---

## 8. Risks

- `n_singletons`, `n_with_2`, `n_classes`, `n_samples`. 
- `n_classes_missing`. 
- `n_histories`, `n_source`, `n_signer`. 
- `n_variant`, `n_label_doubtful`, `n_label_original`, `n_nonmanual`. 
- `n_frames`, `n_frames_short`, `n_frames_long`. 
- `n_frames_missing`. 
- `n_overfitting`, `n_class_balance`, `n_val/test`. 
- `n_leakage`. 
- `n_scaler`. 
- `n_independent`. 
- `n_lsp`, `n_signer`, `n_region`. 

---

## 9. Limitations

- No human `label_verified`. 
- `n_classes_raw` not `n_classes_final`. 
- No `n_min`, `n_val`, `n_test`, `n_train`, `n_classes`. 
- No `n_signer`. 
- No `n_source`. 
- No independent test. 
- No `n_metric`. 
- No `SRT`, `ELAN`, `nonmanual`, sentence `order`, `mouthing`, `face`, `body`, `mouthing`. 
- `pose33`,`face468`,`hands` presence schema not `nonmanual` labeling. 
- No ASL/LSP merge. 
- `Keypoints_retry` + original invalid + `Keypoints.rar`. 
- PUCP305, DGI156, Aprendo pending. 
- **No E3a, no E1–E11, no train.** 

---

## 10. Criterios para cambiar a `READY_TO_TRAIN`

- Human `label_verified` documented; `n_doubtful=0` **within accepted subset**; `n_original`, `n_verified`, `n_discarded_reason`. 
- `n_classes`, `n_min`, `n_train`, `n_val`, `n_test`. 
- `n_samples_per_class`, `n_val_per_class`, `n_test_per_class`. 
- `n_source`, `n_history`, `n_clip`, `n_distinct`, `n_signer`. 
- `n_classes_missing_from_train=0`. 
- `n_val/test`. 
- `n_leakage=0`. 
- `stratified_grouped_split`. 
- `n_duplicate`. 
- `n_missing`, `n_out_of_range`, `n_anomaly`, `n_padding`, `n_remuestreo`, `n_frames`. 
- `n_scaler`, `n_train`, `n_val`, `n_test`. 
- `n_prepro`, `n_arch`. 
- `n_license`. 
- `n_repro`. 
- `n_human`. 
- no `n_result`. 

---

## 11. Relation to `E3A_PREPARATION_REPORT`

Full technical + architecture + preprocessing + leakage + scaler + acceptance + architecture comparison in `reports/experiments/E3A_PREPARATION_REPORT.md`. 

### `BiLSTM`, `GRU`, `LSTM`
- Baseline **BiLSTM hands-only**. 
- `BiLSTM` `LSTM bidirectional + attention`. 
- `GRU`, `LSTM`. 
- no `Transformer`, no `CNN-LSTM`. 
- no `n_params` result. 

**Stop.** `PARTIALLY_PREPARED`. Wait explicit authorization. No train.
