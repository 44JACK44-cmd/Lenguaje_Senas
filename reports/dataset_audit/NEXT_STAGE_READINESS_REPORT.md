# NEXT_STAGE_READINESS_REPORT — Auditoría verificable y plan de la siguiente etapa

**Alcance.** Sólo auditoría + informe nuevo. No se entrenó; no se ejecutaron E1–E11; no se implementó código; no se cambió arquitectura; no se descargó; no se modificó/movió/eliminó ningún dataset; no se sobrescribió checkpoint/scaler/resultado; no se creó muestra/etiqueta/clase/traducción/resultado inventado; ASL y LSP permanecen separados.  
**Fuente principal.** `reports/dataset_audit/PHASE_2_TO_5_REPORT.md`, contrastado con artefactos reales. **No se acepta un `OK` sin recalcular evidencia.**

---

## 1. Resumen ejecutivo

### Realidad
- Hay **26.000 imágenes ASL + 31 señas aisladas + 300 videos dinámicos** en dos datasets SignAlphaSet/ASL independientes.  
- **LSP** es rama principal, pero **no está lista como vocabulario limpio completo**.  
- `LSP-PUCP-DGI156`: keypoints temporales **schema completo + no-all-zero + finite**, **3.684** clips, **73.158** frames, **1.083 raw labels**, pose33+manos21+manos21+cara468. **No hay `z`, confidence, máscaras; no `n_signers`; no originals/SRT local**.  
- `Aprendo`: **506 glosas + 2.311**; **2.281** keypointed; **30 sin keypoints**; **499** clases con keypoint; **7 sin**; **solo 2 `source_video_name`**. `SRT` + videos + metadata existen, pero **correspondencia SRT/glossa/timestamps no perfecta**; `Meta AEC` escaso.  
- `PUCP305` **NOT_READY**; `DGI156 full`, `LSP Sessions`, FAHXZY condicionados.  
- `SIGNALPHASET` static separate; `ASL_dynamic` has **3 duplicate video pairs + repeated frames**; `ASL_dynamic` + `SignAlphaSet` results not claimed.  
- **Scalers no calculados** en Fase5; checkpoints/scalers anteriores intactos.

### Recomendación
**Siguiente etapa con rigor:** **`E3a` — LSP-PUCP-DGI156 reconocimiento aislado restringido sobre subconjunto curado**. No full `1.083`, no `1.083-class`. 
- Partir por **etiquetas LSP originales + revisión humana**; seleccionar `n_min`, `n_val`, `n_test`, `n_source`, `n_signer` con evidencia.  
- Baseline **`BiLSTM` sobre keypoint temporal `left21+right21`, `pose33/face468` desactivados inicialmente**; comparar `LSTM`/`GRU` si procede; split **por historia + señante si existe**; scaler train only.  
- **No CNN-LSTM/Transformer automático**; no `E4`, no `E5-E7`, no `E8`, no `E10/E11`.  
- Si no se aprueba curación humana, **usar solo smoke test estructural**, no métricas científicas. 

**Reconocimiento aislado y secuencial en etapas separadas**; no saltar a secuencias. **Continuo bloqueado** por insuficiencia de anotación + split + alineación + cobertura. 

---

## 2. Auditoría de Fases 2–5

### Fase 2 recuperación
- Verified: `Keypoints_retry.rar` **MD5 `8c5e474f9592d8b2eeee0923cd8a0e59`**; `extracted_Keypoints_retry` **2.281**; `familia_2210`. 
- `Keypoints_retry` **full rescan 34.007 frames**; no invalid; pose/face/manos complete. 
- `Keypoints.rar` original + `extracted_Keypoints` no sobrescritos; **original invalid `familia_2210.pkl`**; `Keypoints.rar` checksum no-ok. 
- `SignAlphaSet` **sha256**; `ASL_dynamic` **sha256**; no re-download. 
- Source checksum + license evidence in `recovery_resources`, reports. 
- **PUCP305** `MD5 actual=bd4aed7cc438b4742dc43640f42db3b3`, expected `390d60de0e8a1bf69c9a0b96e0bd019f`, actual size `1.190.148.996`, official `2.882.120.972`, `is_zipfile=false`, **no extraction**. Server `503`. 
- **DGI156** `Videos.tar`, `Keypoints.tar`, `SRT.tar`, `Información de videos.tab` `NOT_READY`; `connection reset` + DNS; `.partial` not used. 
- **`.partial`** files not removed; not referenced in manifests. 

### Fase 3 correspondencia
**Aprendo (real recheck):**
- `dict_key`, `label_original`, `unique_name`, `source_video_name`, `frame_start`, `frame_end`, `keypoints_path`, `timestep_vide_name`. 
- `n_frames_actual == frame_end - frame_start + 1` **2.281**; no mismatches. 
- `segmented_video stem == keypoint stem == unique_name` **2.281**; `video-dict` no missing; `dict` **30** no keypoint. 
- `n_frames_keypoint_actual` from verified retry; `n_frames_annotated_span`. 
- 30 missing = 24 `???`, `??`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `saludable?`, `qué?`, etc **no recount invented**; exact per-instance list in `aprendo_instance_correspondence`. 
- Actual 30 classification from artifact: 24 `???`, plus `??`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`. 
- **7 classes with no keypoints:** `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`. 
- `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE_PUNCTUATION`. 
- `SRT_SIGN` counts vs dict **not perfectly match**; `ira_alegria` SRT823/dict823 +7/-6; `proteinas` SRT1495/dict1488 +12/-2. 
- `SRT_SIGN` + `frame_start/end` + `dict` + `label` **order/timestamp verification failed**; `srt_alignment_report` documents; no matching invented. 
- `SRT_SENTENCE`, `SRT_VOICE`, `SRT_SIGN`, `SRT` not conflated. 
- `Meta AEC.tab` XLSX `A1:R946`; **only header + two data rows with any value** in local worksheet; `ira_alegria`, `proteinas_porcentajes`; `Isabel`, `Moises`; no `signer_id` claim. 
- Source `ira_alegria` **823**; `proteinas_porcentajes` **1.488**. 

**DGI156:** grouping `Historias_vinetas_*`; `numeric_id_source_local`; no verified per-instance `source_video`, `SRT`, `frame_start/end`, `signer`; official `27 keypoints` vs actual **543**. 
**PUCP305:** no correspondence. 
**LSP Sessions:** no labels/keypoints/SRT. 
**FAHXZY:** derived + inferred filename + PUCP305 + NC. 

### Fase 4 etiquetas
- `label_original` preserved; `labels_original`, `label_curation`, `label_variants`. 
- `n_original_labels=1.083 +506`; `n_total=1.589`. 
- `n_empty=5`, `n_numeric=8`, `n_punctuation=486`, `n_trailing_underscore=81`, `n_singletons=664`, `n_with_2=144`, `n_variants=68`, `n_total_crude=995`, `Ñ`. 
- safe candidates only NFC + trim + collapse; no removing accents/punctuation; no `SI→SÍ`, `DIFICIL→DIFÍCIL`, `QUÉ→QUE`, `QUÉ_`, `HUMMM`, `SENTIR_`, `FRIO/FRÍO/FRIÓ`, `TU/TÚ`, `AQUÍ/AQUI`, etc. 
- no `proposed_merge`, `proposed_discard`, `proposed_new_label`, `proposed_translation`; `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, `saludable?`, empty/numeric preserved. 
- `n_classes_with_keypoints`, `n_classes_without_keypoints`; no `n_classes_final`. 

### Fase 5 splits + duplicates
**Duplicates** verified SHA-256:
- ASL `n_files=27.663`, `n_unique=27.377`, `n_duplicate_groups=286`, `n_extra=286`, `n_avi=300`, `n_avi_unique=297`, `n_avi_duplicate_pairs=3`, `n_frame_duplicate_groups=283`. 
- `H_clip1==H_clip2`; `SORRY_clip1==SORRY_clip4`; `HELLO_clip1==HELLO_clip8`. 
- SignAlphaSet 26k unique. 
- LSP DGI156 3.684 unique. 
- Aprendo keypoints + videos unique. 
- No original removal. 

**Split strategy** per dataset; no ASL/LSP; no `.partial`; no `label_merge`. 
`seed=42`; `GroupShuffleSplit` `.1/.1`; train/val/test per ready dataset; references not copies. 
**Scaler plan:** `fit_source=train`, not `validation`,`test`,`all`,`ASL+LSP`; no values. 

---

## 3. Estado individual de cada dataset

### A. ASL_dynamic
**Tipo.** 31 clases ASL aisladas; 300 AVI; 27.363 JPG; 28.430 frames decodificados; 30fps; ~3.159s mean; `n_frames`1–169. Clases `A–Z + HELLO THANKYOU SORRY YES NO`. 
**Integridad/calidad.** zip sha256; no invalid in cache checked; `S` no JPG frames; `S` video ok; `E` truncated + short; `E_clip2/3/4/5`, `E_clip1`, etc; no assume all E same; `no_masks_confidence_z` not present in current hands-only cache. 
**Samples.** raw per class 10; `NO`,`YES`=5; `S`=10; no `n_signers`; **297 after removing 3 duplicate extra videos + associated repeated frames**. 
**Splits.** 237/30/30; no sample/group overlap; train has all classes; val/test not per-class stratified; `NO/YES` sparse; train-only scaler. 
**Risks.** duplicate extras removed in manifests only; no signer independence; `S` no JPG; `E`; no semantic evaluation; **previous ASL results not re-run**. 
**Training.** Conditional `E2` after explicit authorization; no result now. 
**License.** CC BY 4.0. 

### B. SignAlphaSet
**Tipo.** 26k static JPG; 26 ASL letters; 1k/class; 296×296; no temporal. 
**Integridad.** sha256 + counts. **No** source/signer verification; no `Ñ`. 
**Splits.** 20.8k/2.6k/2.6k; no overlap; all classes in train. 
**Training.** `E1` conditional; separate ASL. 
**License.** CC BY 4.0. 

### C. LSP-PUCP-DGI156
**Tipo.** per-sign LSP keypoints from stories; **not LSP-Sessions**; no original video local. 
**Schema.** `pose33`, `left21`, `right21`, `face468`; `x`,`y`; list frames; temporal; no `z/confidence/masks`. 
**Samples.** 3.684; 73.158 frames; `n_frames`1–129; **n_histories=27**; raw `n_classes=1.083`; **1.083 raw ≠ 1.083 ready classes**. 
**Class distribution.** `n_samples_per_class min=1`, `max=105`, `mean≈3.40`, `median=1`; `n_singletons=664`; `n_with_2=144`; `n_with_at_least_3=275`; `n_with_at_least_5=169`; `n_with_at_least_10=75`; `n_empty_label_occurrences=5`; `n_numeric`, punctuation etc. 
**Quality.** no NaN/Inf; no-all-zero; schema complete. **Out-of-[0,1] measured** does not automatically mean invalid; cannot separate out-of-frame vs extraction error without confidence/source checking. 
**Splits.** 2.782/503/399; groups 21/3/3 of27; no sample/group overlap; **151 classes without train**; only **51 classes in train+val+test**; `n_classes_in_train=931`. 
**Blocked.** human labels; variants; `??`; source/signer; `n_classes_min`; `n_val/test per class`; `SRT/originals`. 
**License.** CC0. 

### D. LSP Aprendo en Casa 2020
**Tipo.** LSP continuous raw + segmented + `SRT` + per-sign keypoints + gloss; **only two source histories**. 
**Samples.** raw 2 + segmented 2.281; keypoints 2.281; raw videos ~1.721s + ~1.736s; raw 29.97fps 1280×720; segmented 220×220 ~29.97fps; per-sign `n_frames`1–77; `n_frames_total=34.007` verified retry; original scan `n_frames=33.996` because `familia_2210` invalid; not claim original full. 
**Classes.** `n_glosses=506`; `n_instances=2.311`; `n_available=2.281`; `n_missing=30`; `n_available_per_gloss min0 max72 mean4.51 median2`; `n_total_per_gloss min1 max72 mean4.57 median2`; `n_gloss_with_1_total=240`; `n_gloss_with_available_1=234`; `n_gloss_with_total_at_least_3=178`; `n_gloss_with_total_at_least_5=117`; `n_gloss_with_total_at_least_10=61`. 
**Splits.** **train/val/test blocked `n_groups=2`**; no arbitrary sample fallback; `n_source_video_name=2`. 
**Blocked.** `Keypoints_retry` verified but `Keypoints.rar` original checksum invalid; original invalid `familia`; label curation; SRT alignment; `SRT` no match perfect; `signer_id=-1`; no source signer. 
**Continuous.** possible raw + `SRT_SENTENCE` + `SRT_SIGN`, but no complete verified alignment; no claim CTC. 
**License.** CC0. 

### E. LSP Sesiones
**Tipo.** LSP continuous raw `3 MP4 +1 FLV`; 2 methodology PDFs. 
**Videos.** `ira...`; `LSP Nombres...68.07s`, `Construcción...24.02s mp4 + flv`, `Diálogo...104.10s`; 1920×1080 ~29.97fps; no labels; no keypoints; no verified segmentation; no classes. 
**Splits.** none; no train. **License.** CC0. 

### F. PUCP 305 (glosas)
**Official.** 305 in title not verified class count; official says videos + ELAN + sentences + signs. 
**Local.** invalid truncated ZIP; no extraction; no `n_samples`, `n_classes`, keypoint/video/SRT verified; no scaler. 
**Blocked.** recover valid ZIP + MD5 + structure + labels + `n_groups`. **License.** CC BY-NC research only. 

### G. Videos de prueba Diccionario LSP
**Tipo.** 38 segmented test MP4; LSP; derived from PUCP305; `n_distinct_inferred_labels` not `n_classes`. 
**Blocked.** verify per-file official label + match + source + not independent; no commercial. **License.** CC BY-NC research only. 

---

## 4. Matriz de preparación

| Dataset | Integridad | Muestras usables | Clases | Distribución | Val. independiente | Leakage | Licencia | Recomendación |
|---|---|---:|---:|---|---|---|---|---|
| SignAlphaSet | schema + checksum; source no verified | **26.000** | 26 | uniform 1k | no signer verified | grouped structural; no source leakage check possible | CC BY 4.0 | `E1` independently if approved |
| ASL_dynamic | checksum + cache; 3 duplicates removed in manifests; `S`,`E` | **297** clips; all frames grouped | 31 | 8–10; `NO/YES`4 after dup? actual `NO/YES` raw5; `NO`4 in current train not class total | no `signer_id` | no sample/group overlap; per-class val/test not stratified; duplicate checked | CC BY 4.0 | `E2` re-run + corrected inner val |
| LSP-DGI156 | **keypoints full**; originals/SRT no; `n_files_invalid=0` | **3.684 raw; curated `n` UNKNOWN** | **1.083 raw; `n_final` UNKNOWN** | min1 max105 mean3.4; 664 singletons | no signer/source verified | no sample/group overlap; current 151 no train; stratified regroup needed | CC0 | **`E3a` curated restricted**; full `E3` blocked |
| Aprendo | verified retry kp+video; `SRT` partial; original invalid + `Keypoints.rar` invalid | **2.281 keypointed; 30 excluded** | 499 kp; 506 raw | min0 max72; imbalanced; `???` | `signer_id=-1`; only2 source | no kp overlap; source grouping; no3-way split | CC0 | `E4` blocked until curation + groups |
| LSP Sesiones | videos + PDF; no labels/kp | raw videos; no `n_samples` classification | UNKNOWN | no per-class | no | no | CC0 | require annotation |
| PUCP305 | invalid ZIP | **0 verified** | UNKNOWN | no | no | no | CC BY-NC research | recover |
| FAHXZY | 38 videos; no independent labels | **38 test**; no training claim | UNKNOWN | no verified | no independent | derived PUCP305 | CC BY-NC research | test/production only after verify |
| ASL + LSP combined | separate | no | no | no | no | forbidden | check per source | **never indiscriminately merge** |

### Readiness scoring (qualitative, not metric)
- **GREEN schema:** ASL_dynamic, SignAlphaSet, DGI156, Aprendo verified retry. 
- **GREEN structure:** all generated split manifests pass leakage checks. 
- **YELLOW training readiness:** DGI156 structure only; ASL needs re-run; SignAlphaSet needs source verification. 
- **RED:** full LSP vocabulary, `n_signers`, SRT alignment, PUCP305, continuous, `nonmanual`, production dictionary. 

---

## 5. Problemas detectados

### Fase2–5 verificación
1. **Informe vs artifacts.** All key PHASE2-5 claims checked; `OK Fase2-5`; **no claim accepted solely from report.** 
2. **Earlier invalid reports corrected.** FINAL diagnostic phase1 `n_files_invalid=0` for original Aprendo does not override current phase2 finding `familia_2210` invalid; verified retry separately. 
3. **`Keypoints` original corrupted + `Keypoints.rar` checksum invalid.** `Keypoints_retry` verified; original not overwritten. 
4. **PUCP305 invalid**, not just pending. 
5. **DGI156 full not recovered**; no checksum. 
6. **Report generated artifacts are additive**; `.partial` leftovers remain; no original removed. 
7. **`n_samples` reported raw vs usable** must not be conflated. `n_distinct_raw`, `n_distinct_crude`, `n_classes_final`, `n_samples` separate. 
8. **Original `label` + proposals** separate; no auto merge/discard. 

### DGI156 151 classes ausentes del entrenamiento — causa exacta recalculada
- **123** classes with `n_samples=1`.
- **20** with `n_samples=2`.
- **4** with `n_samples=3`.
- **2** with `n_samples=4`.
- **2** with `n_samples=5`.
- total = **151**. 
- Samples in those classes currently in val/test; no train. 
- `n_missing_from_train` = `n_valtest_without_train`. 
- Currently **8** classes missing train have `n_total>=3`; **2** have `n_total>=5`; **0** have `n_total>=10`. 
- `n_classes_with_total_at_least_3=275` overall; `n_classes_with_total_at_least_5=169`; `n_classes_with_total_at_least_10=75`. 
- Cause = **class imbalance + singleton/small classes + unstratified GroupShuffleSplit + random grouped split not class-balanced**. 
- Fixes without inventing data: **human-approve restricted class set**; `n_min`; **stratified grouped split**; **leave-out classes with insufficient `n_train/val/test`**; **GroupKFold only for classes with enough groups**; **not merge `SI/SÍ`, `DIFICIL/DIFÍCIL`, etc**; no sampling fake duplicates; no moving duplicates to train if they'd violate group split. 
- A singleton cannot appear in train + val + test. A two-occurrence class cannot support three-way evaluation. A class with 3 can only minimally support one per split if no other constraints. Robust per-class evaluation needs more evidence. 

### Aprendo blocked — cause
- `n_groups=2`, not enough for train/val/test. 
- `n_dictionary_instances_missing_keypoints=30`. 
- `n_classes_without_keypoints=7`; many classes `n_available=1`. 
- SRT/gloss + timestamp mismatch; `Meta` scarce; `signer=-1`; no independent source. 
- Source-wise `2-fold CV` can be evaluated in proposed next stage **if human approves**, but cannot produce source-independent train/val/test now. 
- No indiscriminate combining `ira_alegria`,`proteinas`,DGI156 because **same language but no verified class/source matching**. 

### Linguistic annotation
- `label_original` noise; accents/punctuation; `SI` vs `SÍ`; `DIFICIL` vs `DIFÍCIL`; `HUMMM`; `QUÉ_`; `QUÉ`,`QUE`; trailing `_`; `??`,`???`; `quë??`; `saludable?`; `aprender?`; `sí?`; `qué?`. 
- **Do not auto-normalize semantic variants.** Human LSP speaker + intérprete + lingüista. 
- No `Ñ` in ASL, but `Ñ` raw in LSP; no `Ñ` removal. 
- No invented translations `SORRY→PERDÓN`, `THANKYOU→GRACIAS`, `HELLO→HOLA`, `YES→SÍ`, etc. 
- No `A_asl==A_lsp`, `YES_asl==SÍ_lsp`, `NO`, `SORRY`, `THANKYOU`, etc. 

### Facial + corporal + temporal
- `pose33`,`face468`,`left`,`right` schema no-all-zero, but **no-all-zero + finite + shape ≠ actual detection**. 
- **Out-of-[0,1]** measured; cannot separate off-frame vs corrupt without `z`, confidence, masks, source check. 
- No `z`; no per-point confidence; no mouthing labels; no `facial grammar`; no `body grammar`; no `nonmanual`; no `classifier`,`directional verbs`,`spatial`,`order`,`sentence`,`phrase`. 
- No `n_frames` alignment beyond per-sign Aprendo `frame_start/end` + actual `n_frames`. 
- No `FPS` for DGI156; no `source_video`; no `timestamps`. 
- `n_frames=1`; short/long; no noise; `n_frames` actual + annotated per-sign verified. 

### Dataset source + license
- SignAlphaSet CC BY attribution. 
- CC0 separate; no commercial for **PUCP305 + FAHXZY CC BY-NC**; no commercial inference. 
- CC0 doesn't remove acceptable citation. 
- No new datasets; no license invented. 

---

## 6. Análisis de splits

### Current verified checks
- `sample_id_overlap` train/val/test = **0**. 
- `group_overlap` = **0**. 
- `source_overlap`/`history_overlap` where available = **0**. 
- `n_groups`, `n_train`,`n_validation`,`n_test`, `n_total`, `n_assigned`, `n_excluded`. 
- `classes_missing_from_train`, `classes_only_in_train`, `n_classes_with_all_three`, `n_classes_with_train_and_valtest`, `n_valtest_without_train`, `n_train_only`. 
- `scaler_values_created=false`. 

### Required stronger checks before training
- **No frames vs clip leakage**: all `_frames`, all segments, raw+segmented, `SRT`, keypoint, video by `source_video + history + clip + id`. 
- **No duplicate content leakage**: SHA-256 canonical + duplicate exclusions; don't put `H_clip1` train + `H_clip2` test; `SORRY`; `HELLO`. 
- **No source/signer leakage**: `source_video_name`, `Historias`, `signer_id`, `unique_name`, `instance_id`, `timestep`, `frame_start/end`, `split`. 
- **No `SRT` leakage**: same raw source in train/test with segmented signs; match `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE`. 
- **No scaler leakage**: fit normalization + vocabulary + class map + imputation + augmentation stats **train only**. No existing scaler reuse. 
- **No ASL/LSP leakage**: per-language per-dataset per-class; no class rename; no fusion. 
- **No inner val leakage**: `train_fold`, `train_final` currently use **`np.random.permutation`**, not `GroupKFold`; proposed `E2` corrects; outer `GroupKFold` alone insufficient. 
- **No cache leakage**: `dataset_hands.npz`, `mnv2_features.npz`, keypoint caches must regenerate only after approved split; no cache fitted on test. 
- **Test untouched**: no hyperparameter tuning on test; no scaler/class filtering based on test; no test-derived vocabulary. 

### Better LSP DGI156 split for `E3a`
Do **not modify existing manifest**. Create new artifact only after approval. 
- `n_classes_min`, `n_samples_per_class_min`, `n_val_per_class`, `n_test_per_class`, `n_source_min`, `n_signer_min` chosen from actual distribution. 
- `stratified_grouped_split` per class + history/signer; **classes insufficient are excluded with evidence, not altered**. 
- `n_classes_currently_at_least_3=275`, `at_least_5=169`, `at_least_10=75`; final `n_classes` chosen human. 
- `GroupKFold` `n_splits=k` only for classes with `n_total>=k`; no full k on singletons. 
- `n_classes_missing_from_train` recalc. 
- `n_histories=27`; no claim signer. 

### ASL better split
- `GroupKFold` `n_splits=5` candidate because `NO`,`YES` have 5; recheck dedup + per-class; `n_splits=10` only if class `n>=10`. 
- `stratified_grouped_split`; no per-frame. 
- `inner_val` grouped. 

### Aprendo future
- source-wise **2-fold** possible structure, but not train/val/test. 
- With more verified source videos/signers + aligned labels, grouped `train/val/test`. 

---

## 7. Riesgos de leakage

- Same clip frames; repeated clips by hash; `H`,`SORRY`,`HELLO`. 
- Same source video/history; `ira_alegria`, `proteinas`, `Historias`, `unique_name`. 
- Same signer; `n_signers` absent not same as no leakage. 
- Same segmented + raw + `SRT` source; `frame_start/end`. 
- Derivative datasets FAHXZY + PUCP305. 
- Label normalization leakage; no merging. 
- Scaler / imputer / `mean`,`std`,`min`,`max`, vocabulary from all data. 
- Augmentation stats from val/test. 
- Cross-language / cross-dataset. 
- `S`, `E`, `NO`, `YES`, `SORRY`, `THANKYOU` class name doesn't imply same sign. 
- Duplicate extraction `Keypoints_retry` + original + `Keypoints.tar`; no double count. 
- `.partial`, invalid PKL. 
- Previous results reuse; no re-run. 

---

## 8. Reconocimiento aislado vs secuencial

### Reconocimiento aislados — posible progresivo
**Input unit** one verified sign/clip/image. 
**Datasets** SignAlphaSet; ASL_dynamic; DGI156 curated; Aprendo segmented verified. 
**Models** `CNN`, `MobileNetV2`, `EfficientNetV2`, `MLP`, `LSTM`,`GRU`,`BiLSTM`, CNN temporal. 
**Conditions** labels + splits + scaler + no leakage. 
**Metrics** accuracy/precision/recall/F1/macro-F1/confusion/per-class; inference; FPS; latency; size. 
**Steps** `E1`,`E2`,`E3`,`E4`,`E5`,`E6`,`E7`,`E8`,`E9`. 

### Reconocimiento secuencial
**Requirements** `gloss` + `frame_start/end` + `sentence` + `source` + `order` + `nonmanual` + `alignment`. 
**Aprendo `frame_start/end` + `SRT` per-sign verified, but `SRT` order+timestamp+label not perfect.** 
**Continuous raw** in Aprendo/LSP Sessions + PUCP305 not sufficiently annotated. 
**No `CTC`, `seq2seq`, Transformer, phrase/frases, `WER`, `full conversation`.** 

### Secuencias LSP
- `SRT_SIGN` + `SRT_SENTENCE` + `SRT_VOICE_PUNCTUATION`. 
- `SRT_SIGN` `SRT_SENTENCE` order + `SRT` timestamps + `gloss` verification incomplete. 
- `n_frames_annotated` per-sign ok. 
- **Cannot claim sentence-level ground truth.** 

### Construcción de palabras/frases
Separate `linguistic/lsp` module. No simplistic word-for-word translation; no LSP=Spanish order; no unknown filling; no invented `gloss`; no representation fallback invented. 

---

## 9. Propuesta de experimentos

All are **proposals**, no experiments executed. 

| Fase | Experimento | Dataset | Prerrequisito | Diseño | Estado |
|---|---|---|---|---|---|
| Now possible after approval | **E1** | SignAlphaSet | verify source? no need claim independent; checksum + classes + splits + scaler train | `CNN`,`MobileNetV2`,`EfficientNetV2`,`MLP-landmarks`; no temporal; compare macroF1 + per-class + inference; `no LSP` | possible structural; no result |
| Now possible after approval | **E2** | ASL_dynamic | dedup + corrected inner val + scaler + `n_groups`; no claim previous | re-run current `BiLSTM` keypoint + MobileNetV2 + fusion ASL; `GroupKFold`; dedup hash; `n_splits` verify; `NO/YES`; `S`,`E`; per-class; FPS | possible; no result |
| Requires corrections | **E3 full** | LSP-DGI156 | curated `n_classes_final`, human labels, splits source/signer, `n_min`, `n_val`, `n_test`; no `1.083` | full vocabulary `BiLSTM` | blocked |
| **Recommended restricted** | **E3a** | LSP-DGI156 | human-curated subset + `n_min` + no leakage + scaler train | hands-only `BiLSTM` + `GRU/LSTM` compare; macroF1/per-class + per-source; no `E5` assume | conditional |
| Requires corrections + human | **E4** | Aprendo + DGI156 LSP | verified `Keypoints_retry`, `SRT`, `frame`, labels; **more than 2 source groups**; `n_min`; no conflicts NC; no leakage | LSP only; `source=AEC`,`DGI156` separate; no combined 506+1083; evaluate per-source + combined **within LSP** | blocked |
| Requires corrections | **E5** | LSP keypointed | E3a cleared; no label change | hands | not run |
| Requires corrections | **E6** | LSP keypointed | E5 + pose normalization + missing policy | hands+pose33 | not run |
| Requires corrections | **E7** | LSP keypointed | E6 + face check + nonmanual review | hands+pose+face468 | not run |
| Requires corrections + human | **E8** | LSP compatible | `E4`,`E5-E7`, no PUCP invalid, no license conflicts | integration only if measured | not run |
| Requires corrections | **E9** | ASL/LSP separate | `E3/E2`; `unknown`, `threshold`, `smoothing`, `majority`, `confidence averaging`; real camera; FPS; latency | per-language; `no_asl_lsp`; `no_free_conversation` | not run |
| Blocked + human | **E10** | Aprendo + verified LSP + perhaps PUCP305 | aligned `SRT`, `gloss`, `sentence`, `frame_start/end`, `order`, `nonmanual`, human eval | isolated→sentence; `CTC`,`seq2seq` only if corresponds; no word-for-word; `WER` etc | blocked |
| Blocked + human | **E11** | LSP + ASL separate | E9,E10 + dictionary + `unknown`, `no representation`, `feedback`, `speech`,`tts`, `stt`, privacy, accessibility, human eval | full bidirectional + real conversation **only if evidence**; LSP main + ASL separate | blocked |

### Recommended sequence
1. **E3a** (LSP restricted isolated) **with human-curated labels + leakage-safe split.** 
2. Compare baseline `BiLSTM` + `GRU`, then `LSTM` if needed. 
3. Only after baseline, `E5`,`E6`,`E7`. 
4. `E2` + `E1` independently; **no shared scalers/classes**. 
5. `E4` when `n_groups`, `SRT`, keypoint + labels verified. 
6. `E8` only inside LSP. 
7. `E9`, then `E10`, `E11`; no leap to conversation. 

### Architecture justification
- Current `BiLSTM` already accepts `(batch,time,features)`; LSP frames `x`,`y`, pose/face optional; reuse pattern, no replacement. 
- Start hands-only because simplest verified baseline + reduce dimensionality; don't assume `face+pose` helps. 
- `CNN-LSTM` hybrid only if image branch + per-clip verified + source split; no need for LSP DGI156 which has keypoints. 
- `Transformer` only if sufficient verified samples + baseline + stronger need; no invented pretraining; no auto choice. 
- `CNN`/`MobileNetV2`/`EfficientNetV2` for static/frame or segmented video separate; no `EfficientNetV2` winner claim. 
- `LSTM/GRU/BiLSTM` temporal; no `CTC` until alignment. 
- No unified `1.083 +506 +31 +26`. 
- No augmentation until baseline; existing `augment` ASL only. 

---

## 10. Requisitos de anotación humana

**LSP speaker + intérprete + lingüista.** Verify `label_original`, `label_clean`, `label_lemma`, variants `Ñ`, punctuation, `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUÉ`, `QUE`, `HUMMM`, `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, empty/numeric; no delete doubtful without evidence. 
Verify which labels are **inflection**, **variant**, **misannotation**, **different sign**, **compound**, **lexicalized**, **nonmanual**, **fingerspelling**. 

**Per-instance** 
- `label_original`, `label_verified`, `label_corrected`, `label_variant`, `source_video`, `history`, `signer_id`, `region`, `age`, `frame_start`, `frame_end`, `n_frames`, `fps`. 
- `segmentation`, `gloss`, `sentence`, `Spanish translation`, `sentence order`, `mouthing`, `facial expression`, `head`, `shoulder`, `hand`, `classifier`, `directional verb`, `spatial`, `agreement`, `negation`, `question`, `conditional`, `role shift`, `aspect`, `modality`, `topic`. 
- `SRT` timestamps + `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE` alignment. 
- `SRT` `n_mismatch` resolution; no forced match. 
- Face/pose presence; `no confidence`; `n_missing`. 

**Production** verified `dictionary` `image/gif/video`, `nonmanual`, `mouthing`, `face`, `pose`, `hand`, `order`, `variant`, `signer`, `license`, `source`, `representation_available`. 
**No invented seña or translation.** 

**Curation `n_min`.** Human choose `n_min`,`n_val`,`n_test`,`n_source`,`n_signer`, `n_classes`; no arbitrary k. 

---

## 11. Limitaciones científicas y técnicas

### Scientific
- `n_classes_final` unknown; raw `1.083 +506` noise; singletons + imbalance; short clips; no signer; no source independence; no human verified labels; no reliable order + `SRT`. 
- no explicit grammatical annotation; no `nonmanual`, `facial expression`, `mouthing`, `body`, `spatial`, `classifier`, `directional`, `negation`, `question`, `sentence`. 
- LSP-specific `NIÑO`, `Ñ`, accents, `LSP` regional variants; no `ASL=LSP`; no `LSP→Spanish` simple word-for-word; no `Spanish→LSP` order; no free conversation. 
- `n_frames` not temporal annotation. 
- `SRT` not `ELAN` verified; `SRT_SIGN`,`SRT_SENTENCE`,`SRT_VOICE` not conflate. 
- SignAlphaSet static; ASL dynamic separate; no merging; no LSP result. 
- `S`,`E`,`NO`,`YES`,`SORRY`,`HELLO`,`THANKYOU`, `SORRY`, etc conditions. 
- no `n_metric`, `accuracy`, `macroF1`, `WER`, `FPS`, `latency`, `model_size`, `human eval`. 
- no `independent test`; no `n_signer`. 

### Technical
- PKL `x`,`y`, no `z`, confidence, masks. 
- no-all-zero + finite doesn't verify actual detection. 
- Out-of-[0,1] needs review, not auto delete. 
- `n_frames=1`, short/long; fixed `SEQ_LEN=32` ASL not automatically LSP. 
- `n_frames_annotated` verified per-sign not sentence. 
- Original `Keypoints` invalid + `Keypoints.rar` invalid + `familia_2210`; `Keypoints_retry`. 
- `n_frames` original scan 33.996 + retry34.007. 
- `n_duplicate` only by hash, not semantic duplicate; no `Ñ`. 
- `n_id` source-local. 
- `n_pose33`,`face468`, `n_z`, `n_conf`. 
- SRT encoding errors; `Meta`; source video. 
- `PUCP305`, `DGI156`, `.partial`, network. 
- no train scaler. 
- no automatic avatar. 
- no current code support `LSP`; proposed not implemented. 

### What `.partial`, invalid ZIP, unverified checksum block
No use `.partial`; no `PUCP305`; no invalid `Keypoints`; no original `familia_2210`; no DGI156 full; no no-label data. 

---

## 12. Plan de la siguiente etapa

### Recommended `E3a`, after explicit authorization

**0. Freeze verified inputs.** DGI156 `.pkl`, `label_curation`, `source`, `license`, `n_frames`, `n_features`, `history`. `Keypoints_retry` for Aprendo separate. 

**1. Human-curated restricted LSP subset.** `label_original→label_verified` without overwriting `label_original`. Select classes with enough `n_train`, `n_val`, `n_test`, `n_source`, `n_signer`; no invented. Preserve `n_excluded`, `n_reason`. 

**2. Corrected `E3a` split.** New artifact only; no edit current. `stratified_grouped_split`; group `history + id + timestamp + source + signer`. `n_splits`; `n_classes`; `n_samples`. `train/val/test`. **No random frame.** 

**3. Dataset + preprocessing.** `n_frames` remuestreo + padding + masks; `left`,`right` normalization; `face`,`pose` disabled; no `z`. `n_frames`, `n_clips`. Save `n_feature`. **Scaler** `mean`,`std` `fit train`; output separate `models/lsp` or reports pending permission; **not in this readiness phase**. 

**4. Baseline `BiLSTM`.** reuse current `BiLSTM`; `n_classes` actual; `n_epochs`, `lr`, `batch`, `seed`, `dropout`, `patience`, `device`, `loss`, `label_smoothing`, `class_weights` only if train-derived. No ASL scaler/checkpoint. 

**5. `BiLSTM` vs `GRU` + `LSTM`.** Same data + splits + seed + preprocessing + hyperparam budget. No Transformer unless separately justified. 

**6. Evaluation.** accuracy, precision, recall, F1, macroF1, per-class, confusion, `n_val`, `n_test`, `n_classes`, per-source; `n_train`, `n_val`, `n_test`; `n_unknown`, confidence, calibration; inference, FPS, latency, size. No result reported before run. 

**7. Error analysis.** label noise, `n_missing`, `n_confusion`, per-source, `nonmanual`, class imbalance, `n_frames`, `n_variant`. Human LSP review. 

### If `E3a` not possible
Only **data pipeline smoke test** on current verified schema; **not** scientific result. Stop. 

### If `E3a` passes
Only then consider `E5`, `E6`, `E7`, `E4`, `E8`, `E9`. 

### `E2` independently
Re-run ASL `E2` **not** combine with LSP; `n_duplicate`; corrected inner val. `E1` separate. 

### Continuous later
`E10`,`E11` require explicit `SRT` + `gloss` + `sentence` + `order` + `frame` + `nonmanual` + `n_groups` + `n_signer`. `CTC`,`seq2seq`,Transformer choice after verified baseline, not before. 

---

## 13. Criterios objetivos de aceptación

### Data readiness `E3a`
- `n_source` checksum + license + official URL. 
- `n_files_invalid=0`; no `.partial`; no invalid. 
- `n_frames`, `n_points`, `x`,`y`; no NaN/Inf; missing policy; out-of-range policy; no confidence claim. 
- `label_original`, `label_verified`, `label_variants`, `n_doubtful=0 in accepted subset`, `n_merges=0`. 
- `n_classes`, `n_samples_per_class`, `n_samples_min`, `n_singletons_excluded`, `n_excluded_reason`. 
- `n_histories`, `n_source_video`, `n_signer`, no `-1` treated verified. 
- `n_duplicate`, `n_duplicate_extra`, no originals removed. 
- train/val/test `n`, `n_groups`, `n_overlap=0`, `n_duplicate_overlap=0`, `n_source_overlap=0`, `n_history_overlap=0`, `n_signer_overlap=0` if available. 
- `classes_missing_from_train=0` **for accepted subset**; `n_val_per_class`, `n_test_per_class` meet approved minima. 
- `scaler_fit_source=train`, `n_scaler`, `n_leakage=0`. 
- human review + reproducible `seed`, `config`, `hyperparams`, `checkpoint`, `history`, `confusion`, metrics. 
- no previous result reuse; no `n_result` before execution. 
- no ASL/LSP mix. 

### Continuous acceptance `E10`
- verified `frame_start/end`, `n_frames`, `fps`. 
- `SRT_SIGN`, `SRT_SENTENCE`, `SRT_VOICE`, `ELAN`, `gloss`, `sentence`, `order`, `nonmanual`. 
- `n_phrases`, `n_signs`, `n_continuous`, `n_groups`, `n_signer`, `n_source`. 
- no forced match; `n_srt_mismatch=0` accepted; `n_missing=0` accepted. 
- `WER`, per-class, boundary, `FPS`, `latency`, human eval. 
- `n_classes`, `n_sentence`, `n_continuous`, no claim full conversation. 

### Bidirectional acceptance `E11`
- LSP + ASL separate; `dictionary` verified; `no representation`; `unknown`. 
- `stt`, `tts`, `speech`, `voice`, `text`, `order`, `confidence`, `feedback`, `safety`, `privacy`, accessibility. 
- Directions 1–4 tested; `n_users`, `n_deaf`, `n_hearing`, `n_LSP`, `n_ASL`, `n_trials`, human evaluation; no invented. 

---

## 14. Archivos consultados y evidencia

### Código existente inspeccionado (no modificado)
- `src/config.py`, `src/preprocessing.py`, `src/dataset.py`, `src/models.py`, `src/train.py`. 
- `src/inference.py`, `src/realtime.py`, `src/reverse_demo.py`, `src/conversacion.py`, `src/predict_clip.py`. 
- `Proyecto_Lenguaje_Senas.ipynb`, `README.md`, `requirements.txt`, `reports`. 
- Current `train.py` findings: outer `GroupKFold`; train-only scaler; inner val uses `np.random.permutation`, **not grouped**; `train_final` not test; `GroupKFold` `groups` only clip number. 
- Current ASL `BiLSTM`, `MobileNetV2`, fusion ASL; `SEQ_LEN=32`; `LABELS=31`. 

### Fase2–5 source
- `reports/dataset_audit/FINAL_DIAGNOSTIC.md`, `PHASE_2_TO_5_REPORT.md`. 
- `dataset_inventory`, `dataset_compatibility`, `class_inventory`, `data_quality`, `duplicate`, `missing`. 
- `recovery_resources`. 
- `label_curation`, `labels_original`, `label_variants`. 
- `aprendo_instance_correspondence`, `srt_alignment`, `keypoint_schema`, `correspondence_summary`. 
- `duplicate_exclusions`. 
- `leakage_checks`, `manifest_index`, `scaler_train_only_plan`. 
- `manifests/ASL_dynamic`, `SignAlphaSet`, `LSP_PUCP_DGI156`, `LSP_Aprendo`, blocked. 
- `reports/metrics/resultados`, `keypoint_extraction`. 

### Recomputation this readiness phase
- Re-read report + CSV + JSON; independently recalc `n_samples`, `n_classes`, per-class, `n_singletons`, `n_duplicates`, split overlaps. 
- `validate_phase2_5_final` `OK`. 
- DGI156 `n_frames=73.158`, no invalid; pose/face/manos `n_shape`; no NaN/Inf; no-all-zero. 
- DGI156 raw counts + `n_missing_from_train` breakdown. 
- Aprendo `n_frames`, `n_span`, `n_valid_retry`, `n_original_invalid`, `n_glosses`, `n_instances`, `n_available`, `n_missing`, `n_classes`, `n_total_per_gloss`, `n_available_per_gloss`. 
- `n_frames_annotated` + `n_frames_actual`. 
- `SRT` counts + `SRT` order + timestamp + label checks. 
- `Meta` XLSX + `format`. 
- PKL **range scan**: no NaN/Inf; out-of-range values **reported, not auto-rejected**. 
- `.partial`, invalid, checksum status. 

### Local datasets verified real
- `ASL_dynamic`, `SignAlphaSet`, `XXXX_LSP_peru1235_Keypoints`. 
- `data/downloads/SignAlphaSet`, `LSP_Aprendo`, `LSP_Sesiones`, `LSP_Diccionario`, `PUCP305`, `LSP_PUCP_DGI156`. 
- `Keypoints_retry`, `extracted_Keypoints_retry`. 
- No downloads in this readiness phase; no original changes. 

### Source URLs / licenses (from verified local evidence)
- SignAlphaSet https://data.mendeley.com/datasets/8fmvr9m98w/2 ; DOI https://doi.org/10.17632/8fmvr9m98w.2 ; paper https://pmc.ncbi.nlm.nih.gov/articles/PMC12173717/ ; CC BY 4.0. 
- LSP-DGI156 https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FOJYYYS&version=2.0 ; Handle https://hdl.handle.net/20.500.12534/OJYYYS ; PeruSIL https://www.sign-lang.uni-hamburg.de/lrec/pub/22013.html ; CC0. 
- Aprendo https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FHDOAGH&version=1.1 ; CC0. 
- LSP Sessions https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FPHTSWP&version=1.0 ; CC0. 
- PUCP305 https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FJU4OLG&version=1.2 ; CC BY-NC 4.0. 
- FAHXZY https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FFAHXZY&version=1.3 ; CC BY-NC 4.0. 
- `Keypoints_retry` source https://datos.pucp.edu.pe/api/access/datafile/14433 ; MD5. 

---

## 15. Recomendación final

1. **No iniciar `E1`–`E11` todavía.** 
2. **No iniciar full-vocabulary `E3`.** 
3. **Recomendar `E3a`**, LSP restricted isolated, como primer experimento científico **solo tras autorización expresa + revisión humana + `n_min` + split verificado + `n_classes` + `n_samples_per_class`**. 
4. Keep **ASL independent**; `E1/E2` only separately. 
5. Keep **`original_label`, ASL/LSP, DGI156/Aprendo, source/history, isolated/continuous separate.** 
6. Use **hands-only `BiLSTM`** baseline; `GRU/LSTM`; no automatic `Transformer`, `CNN-LSTM`, `EfficientNetV2`, `CTC`, `seq2seq`. 
7. **Repair + verify** `PUCP305`, `DGI156`, `Keypoints`, `SRT`, labels; no `.partial`. 
8. **No commercial** CC BY-NC; attribution CC BY; citation CC0. 
9. **No claim** `n_classes_final`, `n_signer`, `n_metric`, `conversation`, `translation`, `nonmanual`, `sentence`. 
10. **Stop.** Request explicit authorization for the next stage and scope. 

**Punto de control alcanzado. No se ha entrenado, implementado ni modificado nada. Espero revisión + autorización expresa.**