# LSP GLOBAL TRAINING READINESS — Qué datasets permiten entrenar, validar, probar y sólo consultar

**Fecha de inspección.** Re-auditoría read-only de proyecto + informes Fases 1–5 + E3a.  
**Estado E3a.** `PARTIALLY_PREPARED`. **No `READY_TO_TRAIN`.**  
**No se entrenó; no se ejecutó E3a; no se ejecutó E1–E11; no se implementó; no se modificó código ni arquitectura; no se modificó/movió/eliminó nada; no se sobrescribió checkpoint/scaler/resultado; no se descargó; no se inventó etiqueta, traducción, clase, signante, fuente, metadato, métrica; no `.partial`; no package invalid; ASL separate; LSP main.**

---

## 1. Resumen ejecutivo

No hay un **LSP dataset completo verificado listo para entrenar** en este proyecto. 

### Opciones reales
1. **DGI156 (`LSP-PUCP-DGI156`)** mejor recurso actual: **3.684 clips keypoint temporal**; **1.083 raw classes**; **73.158 frames**; `pose33`,`left_hand21`,`right_hand21`,`face468`; no original video/SRT/metadata local; **no `label_verified`**; no `n_signer`. Puede habilitar **E3a restricted pilot** si human review + selección + `n_min` + `n_classes` + `n_train`,`n_val`,`n_test` + `n_val_per_class`,`n_test_per_class` + split + leakage + `n_duplicate`. No claim full vocab. 
2. **Aprendo en Casa** complemento LSP verificable parcial: **2.281 keypointed + segmented video**; **2.311 instances**; **506 raw classes**; **499 con keypoint**; **30 missing**; `SRT_SIGN`,`SRT_SENTENCE`,`SRT_VOICE_PUNCTUATION`; **2 `source_video_name`, not signer**; `n_signer=-1`. **Cannot create train+val+test because `n_groups=2`.** 
3. **PUCP305** no. 
4. **LSP Sessions** no. 
5. **FAHXZY** **38 test**; **derived PUCP305**; **no independent test**; **no verified labels**; CC BY-NC research. 
6. **Aprendo `Keypoints_retry`** verified retry + original invalid + `Keypoints.rar` invalid; original `extracted_Keypoints` one invalid `familia_2210`; `Keypoints_retry` full verified; original not overwritten. 
7. **DGI156 `Keypoints.tar`, `Videos.tar`, `SRT.tar`, `Información`** pending. 
8. **PUCP305 `ZIP` invalid + checksum + no extraction**; no. 
9. **`DGI156` + `Aprendo` + `PUCP305` + `FAHXZY` + `LSP_Sessions`** separate; no indiscriminate combine; no class name matching; no LSP↔ASL. 

### First real training recommendation (conditional, not executed)
**Restricted LSP `E3a`** on **curated DGI156 subset**. 
- `n_min=5` **diagnostic scenario**, **not selected**; `n_classes` currently **not `n_classes_final`**. 
- Structural scenario `n_min=5`: **169** classes `n_total>=5`, **140** +3 histories, **81** +5 histories; **`n_samples=2.374`** in `n_min=5`. `n_distinct`, `n_source`, `n_signer`, `n_val`, `n_test`. 
- Baseline `BiLSTM` hands-only; `GRU`,`LSTM` compare. 
- `stratified_grouped_split`. 
- Train-only scaler. 
- No Transformer/CNN-LSTM. 
- No `E4`, `E5-E7`, `E8`, `E9-E11`. 

---

## 2. Evaluación individual

### A. DGI156 (`LSP-PUCP-DGI156`, original name `Lengua de Señas Peruana (LSP) PUCP-DGI156`)
**Source.** https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FOJYYYS&version=2.0 · Handle https://hdl.handle.net/20.500.12534/OJYYYS · PeruSIL https://www.sign-lang.uni-hamburg.de/lrec/pub/22013.html · **CC0 1.0.** 
**Local.** `XXXX_LSP_peru1235_Keypoints/Keypoints/pkl`. 

**Integridad** 
- 3.684 `.pkl`; no hash duplicate; valid PKL; `n_files_invalid=0`. 
- `n_frames_total=73.158`. 
- `n_frames_per_clip` `min=1`, `max=129`, `mean≈19.86`, `median=17`, `p90=34`, `p95=41`. 
- `n_frames_short_1=17`, `n_frames_short_lt4=38`. 
- `pose`,`left_hand`,`right_hand`,`face`; `x`,`y`. 
- shape complete numeric finite no-all-zero. 
- `n_points` pose33,left21,right21,face468. 
- no `z`, confidence, masks. 
- no `fps`, `n_duration`, `frame_start`, `frame_end`, `n_source`, `n_signer`. 
- no `SRT`, `ELAN`, `video`. 
- `n_source_history=27`; `n_source_original=UNKNOWN`. 
- no original source matching. 

**Classes** 
- `n_original=1.083`. 
- `n_distinct_raw`. 
- `n_distinct_crude=995` no semantic. 
- `n_singletons=664`. 
- `n_with_2=144`. 
- `n_with_3_total=275`. 
- `n_with_4_total=209`. 
- `n_with_5_total=169`. 
- `n_with_10_total=75`. 
- `n_samples_per_class` `min=1`,`max=105`,`mean≈3.4`,`median=1`. 
- `n_empty=5`, `n_numeric=8`, `n_punctuation`, `n_trailing_underscore`, `n_doubtful`, `n_variant`. 
- `n_distinct_history_per_class`. 
- `n_classes_with_3_distinct_history=183`. 
- `n_classes_with_5_distinct_history=81`. 
- `n_classes_with_10_distinct_history`, exact CSV. 
- `n_label_verified=0`. 
- `label_original` preserved. 
- no `label_verified`, no auto `label_clean`, no `proposed_merge`, no `proposed_discard`. 
- `n_variants` `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ`, `QUÉ_`, `QUE`, `HUMMM`, `FRIO`, `FRÍO`, `FRIÓ`, `TU`,`TÚ`, `AQUÍ`, etc no merge. 
- `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`, empty/numeric no delete. 
- `Ñ` raw verified. 

**Splits** 
- Current `stratified? no` Fase5 `GroupShuffleSplit`, `n_train=2.782`, `n_val=503`, `n_test=399`. 
- `n_distinct_history=27`, `n_groups=21/3/3`. 
- no sample/group/source/history overlap. 
- `n_classes_missing_from_train=151`. 
- `n_classes_with_all_three=51`. 
- `n_classes_in_train=931`. 
- `n_classes_in_val`,`n_classes_in_test`. 
- no val/test per class guarantee. 
- **Why 151**: **123** `n_total=1`, **20** `n_total=2`, **4** `n_total=3`, **2** `n_total=4`, **2** `n_total=5`; no `n_total>=10`. 
- `n_val`, `n_test`. 
- no scaler. 
- no signer. 
- No train. 

**Can train?** Conditional restricted `E3a`. 
**Can validate?** grouped `n_val`, no independent signer/source. 
**Independent test?** `n_source` independent test only by held-out history if `n_groups`, no `n_signer`; cannot claim `n_signer` independent. 
**Full 1.083?** no. 
**Continuous?** source raw not local; keypoints per sign not sentence. 

### B. LSP Aprendo en Casa 2020
**Source.** https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FHDOAGH&version=1.1 · Handle https://hdl.handle.net/20.500.12534/HDOAGH · **CC0 1.0.** PeruSIL. 
**Local.** `data/downloads/LSP_Aprendo_En_Casa_2020`. 

**Samples.** 
- `n_dictionary_glosses=506`. 
- `n_dictionary_instances=2.311`. 
- `n_available=2.281`. 
- `n_missing=30`. 
- `n_video_raw=2`. 
- `n_video_segmented=2.281`. 
- `n_total_videos=2.283`. 
- `n_keypoint=2.281`. 
- `n_distinct_hash=2.281`. 
- `n_distinct_video`. 
- `n_distinct_clip`. 
- `n_frames_per_segmented`, `n_frames_total=34.007`. 
- `n_frames` `min=1`,`max=77`,`mean≈14.9`,`median`; no `n_frames` original full raw scan. 
- raw `n_duration` ~1.721 +1.736s; raw `n_fps=29.97`; `n_dimensions=1280×720`. 
- segmented `n_dimensions=220×220`, `n_fps≈29.97`. 
- `n_frames_annotated` + `n_frames_actual` **2.281** match `frame_end - frame_start +1`. 
- `n_frames_missing`. 
- `n_source_video_name=2`: `ira_alegria`, `proteinas_porcentajes`. 
- `n_source_original` histories `ira_alegria`, `proteinas_porcentajes`; no other original source. 
- `n_signer=UNKNOWN`; `signer_id=-1`. 
- no `n_region`, `n_dialect`. 

**Classes + quality.** 
- `n_classes_with_keypoint=499`. 
- `n_classes_without_keypoint=7`: `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`. 
- `n_singletons` etc. `n_samples_per_class`. 
- `n_distinct_raw`, `n_variants`. 
- `n_doubtful`. 
- `label_original`, `label_verified=0`. 
- no auto corrections. 
- `n_total_per_gloss` `min=1`,`max=72`,`mean≈4.57`,`median=2`. 
- `n_available_per_gloss` `min=0`,`max=72`,`mean≈4.51`. 
- `n_class_imbalance`. 
- `SRT` + `SRT_SIGN`,`SRT_SENTENCE`,`SRT_VOICE_PUNCTUATION`. 
- `SRT_SIGN` counts + `SRT_SENTENCE`, `SRT_VOICE`, no perfect match. 
- `SRT_SIGN` + `dict` + timestamp + order checks failed perfectly. 
- `n_srt_mismatch`, `n_order`, `n_timestamp`, `n_label`. 
- `Meta AEC.tab` XLSX; only two data rows + header in actual local sheet; no `n_signer`. 
- `Keypoints` schema `pose33`,`left`,`right`,`face468`, no `z`, no confidence. 
- `n_keypoint_present_original`, `n_keypoint_valid_original`, `n_keypoint_invalid_original=1` `familia_2210`. 
- `n_keypoint_retry`, `n_keypoint_valid_retry`. 
- `Keypoints.rar` original checksum invalid; `Keypoints_retry.rar` MD5 **8c5e474f9592d8b2eeee0923cd8a0e59**; `extracted_Keypoints_retry`. 
- `Videos.rar` checksum verified; `SRT.rar` checksum verified; `Meta` checksum verified. 

**Can train?** Only restricted **after human + matching + n_min + n_classes + n_val/test + n_duplicate + `n_source` + `n_source` group**. 
**Can validate?** grouped within source; **leave-one-source-out 2-fold** possible diagnostic; no independent signer. 
**Independent test?** no `n_groups=2`, no `n_signer`. 
**Full 506?** no. 
**Continuous?** raw + `SRT_SENTENCE` + `SRT_SIGN`, but `SRT` alignment incomplete; no claim `E10`. 
**Isolated?** `n_frames`, `SRT_SIGN`, keypoint + video + `frame_start/end`, but `label_verified` + `n_doubtful` pending. 

### C. PUCP 305 (glosas)
**Source.** https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FJU4OLG&version=1.2 · Handle https://hdl.handle.net/20.500.12534/JU4OLG · **CC BY-NC 4.0 research only; no commercial.** 
**Official** per metadata: videos + ELAN + sentences; `PUCP 305`, not verified `n_classes=305`. 
**Local.** `data/downloads/LSP_PUCP_305_glosas/PUCP 305 (glosas).zip`. 
- local bytes `1.190.148.996`. 
- official reported bytes `2.882.120.972`. 
- `md5_actual=bd4aed7cc438b4742dc43640f42db3b3`. 
- `md5_expected=390d60de0e8a1bf69c9a0b96e0bd019f`. 
- `md5_ok=false`. 
- `is_zipfile=false`. 
- `n_extracted=0`. 
- `n_classes`,`n_samples`, `n_distinct`, `n_source`, `n_signer`. 
- invalid/truncated; no `.partial`. 
- no match. 
- `PUCP305` source for FAHXZY per official. 
**Recover** verify `md5`, `size`, `is_zip`, `tar`, extract + verify `ELAN`,`SRT`,`video`,`gloss`,`sentence`,`order`,`nonmanual`,`n_signer`, `n_source`. 
**Train/val/test/independent** no. 
**Official recovery routes** `mmondon@pucp.pe`, `mmondon@pucp.edu.pe`, `gbejara1`, `sabina.oporto`, `gissella.bejarano` names verified; **no email invented**; contact official `Contact Owner`. 
**Not `PUCP305→ASL`.** 

### D. LSP Sessions
**Source.** https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FPHTSWP&version=1.0 · Handle https://hdl.handle.net/20.500.12534/PHTSWP · **CC0.** 
**Content local** 
- 4 videos + 2 methodology PDFs. 
- `n_video_mp4=3`, `n_video_flv=1`. 
- raw `n_distinct_source=4`, perhaps `.mp4/.flv` duplicate session `Construcción...`; no claim two independent histories. 
- `n_frames`, `n_duration`, `n_fps`, `n_dimensions`. 
- `n_duration` verified sample `LSP Nombres...68s`, `Construcción...24s`, `Diálogo...104s`; total not claim. 
- **No SRT, ELAN, PKL, labels, frame_start/end, order, nonmanual verified.** 
- `n_classes=UNKNOWN`. 
- `n_distinct`. 
- `n_signer` no verified list; official mentions consultors; no invent. 
- `n_samples_classification`. 
**Can train?** no. 
**Can evaluate?** no unless human annotate + keypoint + matching. 
**Continuous** raw yes, verified annotated no. 

### E. FAHXZY — Videos de prueba Diccionario LSP
**Source.** https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl%3A20.500.12534%2FFAHXZY&version=1.3 · Handle https://hdl.handle.net/20.500.12534/FAHXZY · **CC BY-NC 4.0 research only.** 
**Content.** **38 MP4**; no separate labels file; `label_candidate` inferred from filename; `n_distinct_inferred`. 
**Classes.** `n_classes=UNKNOWN`, `n_samples=38`. 
**Provenance.** Official says derived from `PUCP305`; **not independent**; no `n_source_matching`. 
**Possible** exploratory evaluation / production visuals only after `label_verified`, matching, source, `n_duplicate`. 
**No** training/validation independent; no `n_signer`. 
**No commercial.** 

---

## 3. Recursos oficiales recuperables

### DGI156 official package
- `Videos.tar`, `Keypoints.tar`, `SRT.tar`, `Información de videos.tab`. 
- **Conditional** recovery not done; no checksums reached. 
- Official `Keypoints.tar` `md5=706632fc01c1213d901eec0693d4d75c`, `size=723.681.280`. 
- `Videos.tar` `md5=3bdc92bae940846a52a9c5374d12de21`, `size=1.078.811.648`. 
- `SRT.tar` `md5=f31f59c5e84a1c74b2ebb2505b404129`, `size=196.096`. 
- `Información` `md5=df959704c3f22959edb4a6805e9e1b84`, `size=2.296`. 
- Failed `Videos.tar.partial` size **0**; no `.partial`. 
- `n_source` `n_source`. 

### Aprendo verified recovered
- `Keypoints_retry.rar`. 
- `extracted_Keypoints_retry`. 
- `extracted_Videos`. 
- `extracted_SRT`. 
- `dict`, `Meta`. 

### PUCP305 official + FAHXZY
- `PUCP305` conditional repair. 
- `FAHXZY` already 38 but derived. 
- `FAHXZY` can't independently verify matching while `PUCP305` invalid. 

### LSP Sessions
- raw downloads only; annotation needed. 

### Other official resources investigated, **not usable as verified local dataset**
- `PUCP` LSP **Diccionario LSP** public dictionary ~750 claims in official news; **no verified dataset URL + checksum + local resource + per-class keypoints/video verified**; no download. 
- `Paz y Esperanza` LSP dictionary; no verified dataset. 
- `PeruSIL` + LSP Sessions + Aprendo references; `PeruSIL` not separate verified local dataset. 
- `LSP-PUCP 305` + `PUCP305`. 
- `ASL` resources excluded. 

---

## 4. Compatibilidad entre datasets

| Dataset | Language | Source | Format | Same class space? | Can combine within LSP? | Conditions |
|---|---|---|---|---|---|---|
| DGI156 | LSP | PUCP-DGI156 histories | per-sign PKL pose/face/hands | no `n_classes` verified | **no indiscriminate**; evaluate `source=DGI156` separate | human labels + `n_source` + `n_signer` + no leakage + class map verified |
| Aprendo | LSP | `ira_alegria`,`proteinas` | segmented video + PKL + `SRT` + `gloss` + `frame_start/end` | no `n_classes` verified match DGI156 | no automatic `label_original` match; `n_classes` union raw not valid | verified `SRT`, `labels`, `n_source`, `n_signer`, `n_min`, no conflicts; `n_groups` >2 |
| PUCP305 | LSP | continuous + isolated + sentences + ELAN | ZIP invalid | no | no | recover + verify + map + no overlap with FAHXZY + source groups |
| LSP Sessions | LSP | `Construcción`, `Nombres`, `Diálogo`, session raw | raw video + PDF | no | no | annotate + match + no leakage |
| FAHXZY | LSP | PUCP305 test | MP4 test | no | **derived PUCP305**; no independent | verify labels + matching + no overlap + license + `n_duplicate` + test disjoint train |
| SignAlphaSet / ASL_dynamic | **ASL** | ASL dataset | static + dynamic ASL | no | **no** | separate ASL experiments; no `A_asl==A_lsp`, no `SORRY→PERDÓN`, `HELLO→HOLA`, `THANKYOU→GRACIAS`, `YES→SÍ` |

### Non-merge examples
- `NO`, `SI`, `SÍ`, `SORRY`, `PERDÓN`, `HELLO`, `HOLA`, `YES`, `SÍ`, `THANKYOU`, `GRACIAS`, `A`, `Ñ`, `S`, `E`. 
- `n_class` name same not enough. 
- `label_clean`, `label_variant`, `label_safe`, `label_original`, `label_verified`. 
- `n_source`, `n_history`, `n_signer`. 

---

## 5. Calidad de etiquetas

**DGI156** `n_original`, `n_raw`, `n_distinct`, `n_singleton`, `n_variant`, `n_doubtful`, `n_punctuation`, `n_accent`, `n_tilde`, `n_underscore`, `n_empty`, `n_numeric`, `n_punct`, `n_question`, `n_nonmanual`. 
**Aprendo** `n_doubtful`, `n_missing`, `n_label_candidate`, `n_missing_keypoint`, `n_question`, `??`, `???`, `saludable?`, `quë??`, `aprender?`, `sí?`, `qué?`. 
**FAHXZY** inferred from filename not verified. 
**LSP Sessions** no. 
**PUCP305** no. 

### Curation path
Preserve `label_original`. 
Create `label_verified`, `label_confirmation`, `label_corrected_proposal`, `label_variant`, `n_doubtful`, `reviewer`, `review_date`, `evidence`, `observations`, `nonmanual_observations`. 
No `proposed_merge`, no `proposed_discard`, no `proposed_translation`, no invented `label_clean`. 
Review with LSP speaker + intérprete + lingüista. 
No auto accent/punctuation/trailing `_` removal; no `SI/SÍ`, `DIFICIL/DIFÍCIL`, `QUÉ/QUÉ_`, `QUE`, `HUMMM`, `FRIO/FRÍO/FRIÓ`, `TU/TÚ`, `AQUÍ`, etc. 
No excluded doubtful classes to improve metric. 

---

## 6. Disponibilidad de videos

| Dataset | Original video | Keypoint video correspondence | Notes |
|---|---|---|---|
| DGI156 | **no local `Videos.tar`; originals pending** | PKL + no video matching | keypoints complete schema but original label verification blocked |
| Aprendo | **2 raw + 2.281 segmented** | 2.281 keypoint + `unique_name` + `source` + `frame_start/end`; no `SRT` perfect | verified retry kp; original invalid separate |
| PUCP305 | no because ZIP invalid | no | no |
| LSP Sessions | 4 raw | no keypoint matching | no `SRT` |
| FAHXZY | 38 test | no independent matching | derived PUCP305 |
| SignAlphaSet | ASL no LSP | no | ASL separate |

### Visual evidence
- Keypoint rendering possible but original label verification needs video. 
- `n_video`, `n_original`, `n_checksum`. 
- no generated preview claimed. 

---

## 7. Disponibilidad de keypoints

| Dataset | Keypoints | Schema | Limitations |
|---|---|---|---|
| DGI156 | **3.684** | pose33+left21+right21+face468 `x`,`y` | no `z`, confidence, masks, FPS/source/SRT; no out-of-range auto-drop |
| Aprendo | **2.281 verified retry** | pose33+left21+right21+face468 `x`,`y` | `n_missing=30`; `n_signer`; `SRT`; original `Keypoints.rar` invalid; original extracted one invalid; `n_video`; no confidence |
| PUCP305 | no | unknown | invalid ZIP |
| LSP Sessions | no | no | no |
| FAHXZY | no verified LSP keypoint local in this folder | no | can extract only if originals + tools + permission + matching |
| ASL | separate `MediaPipe Hands`, ASL_dynamic `left/right` | not LSP | no mixing |

---

## 8. Posibilidades de entrenamiento

### Can be used for training **after explicit authorization + conditions**
- **DGI156 restricted** if `n_classes`,`n_min`,`n_train`,`n_val`,`n_test`, human, split, no leakage. 
- **Aprendo restricted** if labels + correspondence + `n_min`, no conflicts + `n_classes`, `n_train`,`n_val`,`n_test`, `n_source`, `n_duplicate`, **but** `n_groups=2`. 
- **PUCP305** after recovery. 
- **FAHXZY** not train unless independently sourced + verified + disjoint. 
- **LSP Sessions** after annotation + keypoint. 

### Cannot train
- full raw DGI156 `n_classes=1.083`. 
- DGI156 `n_singletons`. 
- `n_doubtful`. 
- PUCP305 invalid. 
- LSP Sessions no. 
- FAHXZY test-only + derived + no verified. 
- `.partial`, invalid. 
- `n_training=0`. 

### Dataset selection matrix
**Training candidates:** `DGI156` + `Aprendo` conditional. 
**Validation candidates:** `DGI156` + `Aprendo` conditional + `FAHXZY` exploratory if verified not independent. 
**Independent test candidates:** `DGI156` source-independent not signer; `Aprendo` `n_groups=2`; `FAHXZY` no; `PUCP305`,`LSP Sessions` no. 
**Reference-only:** `LSP Sessions`, `FAHXZY`, `PUCP305`, `DGI156` full pending. 
**Human review required:** all LSP labels. 
**Blocked:** `n_source`,`n_signer`, insufficient `n_distinct`, `n_val/test`. 
**License:** CC0, CC BY-NC no commercial, research, attribution. 

---

## 9. Posibilidades de evaluación independiente

- **DGI156** can test `history-independent` not `signer-independent`; currently `n_source`, no `n_signer`. 
- **Aprendo** can test `leave-one-source-out` `n_groups=2`; cannot `n_signer`; no full train+val+test. 
- **No** independent `n_test` for full vocabulary. 
- **No** `n_val`, `n_test`. 
- **No** `n_signer`. 
- **No** `n_source`. 
- **No** novelty / natural conversation. 
- `n_val`, `n_test`. 
- `n_duplicate`. 
- No test-derived scaler + no test hyperparam. 
- No metric claimed. 

---

## 10. Propuesta de conjunto de entrenamiento inicial

### Concrete conditional `E3a` `E3A_RESTRICTED_LSP_BASELINE`

**Primary** `DGI156` only. **No** merge `Aprendo`, `PUCP305`, `FAHXZY`, `LSP Sessions`, ASL. 
**Unit** isolated LSP sign. 
**Input** `left21 + right21`, per-hand normalized `x`,`y`, per-hand `pos`, `mask`, `n_frames`; `pose`,`face` excluded in baseline. `n_frames` remuestreo + `n_padding`, `n_mask`, `n_missing`, `n_short`, `n_long`, `n_out_of_range`, `n_anomaly`. 
**Output** `n_classes` human-curated `n_min`. 
**Labels** `label_original`, `label_verified`, no auto merge. 
**Sampling** no artificial duplicates; `n_duplicate`; no auto class removal. 

**n_min choice diagnostic:** `n_min=5`; `n_min=3`,`n_min=5`,`n_min=10` evaluated. `n_min=5`. 
**Scenario `n_min=5`.** `n_candidate_classes=169`, `n_samples=2374`, `n_distinct_history=27`, `n_classes_with_3_distinct_history=140`, `n_classes_with_5_distinct_history=81`, `n_classes_with_10_distinct_history=21`, `n_verified=0`. 
**Do not say `n_classes=169`.** 

**Split** `stratified_grouped_split`. `n_train`,`n_val`,`n_test`, `n_val_per_class`,`n_test_per_class`. `n_source`,`n_history`,`n_clip`,`n_signer`,`n_duplicate`,`n_leakage`. 
**Scaler** `mean`,`std`, `n_eps`, `n_features`, train only. 
**Model** `BiLSTM`. 
**Comparison** `GRU`, `LSTM`. 
**No** `Transformer`, `CNN-LSTM`, pose/face. 
**Metrics** accuracy, precision, recall, F1, macroF1, per-class, confusion, `n_val`,`n_test`, `n_classes`, `n_unknown`, `n_calibration`, `n_inference`, `n_FPS`, `n_latency`, `n_size`, `n_source`, `n_signer`, `n_variant`, `n_doubtful`. 
**Reproducibility** `n_seed`, `n_config`, `n_checkpoint`, `n_history`, `n_scaler`, `n_classes`, `n_license`, `n_source`, `n_hardware`, `n_epochs`, `n_lr`, `n_batch`, `n_loss`, `n_dropout`. 

### If restricted DGI156 blocked
**Alternative conditional `Aprendo` restricted** `n_classes_with_keypoint=499`, `n_samples=2281`, `n_min`, `n_classes`, `n_source`, `n_signer`, `SRT`, `n_val`, `n_test`, `n_duplicate`, `n_groups`. But `n_groups=2`, no independent; only **2-source cross-validation** diagnostic, not `READY_TO_TRAIN`. 
**Not** full conversation. 

---

## 11. Plan para iniciar el primer entrenamiento real

1. **Human review** `E3A_human_review_worklist`, `label_original→label_verified`, `n_doubtful`, `n_variant`, rejected + corrected proposals, `n_duplicate`. 
2. **Recover + verify** DGI156 `Videos`, `Keypoints.tar`, `SRT`, `Información`, checksum + extraction + matching. 
3. **Fix** `n_signer`, `n_source`, `n_history`. 
4. **Recover `PUCP305`** + `FAHXZY` matching + license + no duplicate; **Aprendo `SRT`** + `n_signer` + labels + `n_min`. 
5. **Curate `n_classes`.** 
6. **Choose `n_min`.** 
7. **Set `n_train`,`n_val`,`n_test`, `n_train_per_class`, `n_val_per_class`, `n_test_per_class`, `n_source`, `n_source_min`, `n_signer`, `n_signer_min`.** 
8. **Build `stratified_grouped_split`.** `train_manifest`,`validation_manifest`,`test_manifest`. 
9. **Run leakage checks** sample, group, history, source, signer, clip, sequence, `n_duplicate`, `n_frame`, `SRT`, `video`, `keypoint`, no `n_scaler`. 
10. **Fit scaler train only** separate. 
11. **Explicit authorization.** 
12. **Run `E3a` `BiLSTM`.** 
13. **`GRU`,`LSTM`.** 
14. **Only then** `E4`, `E5`,`E6`,`E7`, `E8`, `E9`, `E10`, `E11`. 

### `READY_TO_TRAIN` checklist
- `n_label_verified`. 
- `n_classes`. 
- `n_min`. 
- `n_train`, `n_val`, `n_test`. 
- `n_samples`. 
- `n_distinct`. 
- `n_val`,`n_test`. 
- `n_leakage=0`. 
- `n_duplicate`. 
- `n_split`. 
- `n_scaler`. 
- `n_prepro`. 
- `n_source`, `n_signer`. 
- `n_license`. 
- `n_repro`. 
- `n_arch`. 
- no ASL/LSP. 
- `n_human`. 
- `n_accept`. 

**Currently no.** 

---

## 12. Scientific + technical limitations

- No original full conversation. 
- No `n_signer`. 
- No `n_source`. 
- No `label_verified`. 
- No perfect `SRT`. 
- No sentence `order`, `nonmanual`, `mouthing`. 
- No independent `n_val`,`n_test`,`n_signer`,`n_source`. 
- No `n_classes_final`. 
- No `n_metric`. 
- No LSP↔ASL. 
- `n_frames` schema no-all-zero no actual detection. 
- no `z`, no confidence, no masks. 
- `n_out_of_range`, `n_missing`, `n_anomaly`, no auto discard. 
- `n_duplicate` + source. 
- LSP `n_raw`, `n_doubtful`, `n_variant`. 
- `n_groups`. 
- no verified `label`. 

---

## 13. Evidence artifacts consulted

### Fase 1
- `FINAL_DIAGNOSTIC`. 
- `dataset_inventory`, `class`, `compatibility`, `data_quality`, `duplicate`, `missing`, `audit`. 

### Fase 2–5
- `PHASE_2_TO_5_REPORT`. 
- `recovery_resources`. 
- `label_curation`, `labels_original`, `label_variants`. 
- `correspondence`, `aprendo`, `srt`, `keypoint`. 
- `duplicate_exclusions`. 
- `leakage`, `manifest`, `scaler`. 
- `mnv2`, `scaler`, no checkpoint checks. 

### E3a
- `E3A_PREPARATION_REPORT`. 
- `E3A_HUMAN_CURATION_AND_CLASS_SELECTION`. 
- `E3A_FINAL_SELECTION_REVIEW`. 
- `E3A_EVIDENCE_RECOVERY_REPORT`. 
- `E3A_class_distribution`. 
- `E3A_human_review`. 
- `E3A_history`. 
- `E3A_candidate`. 
- `E3A_diagnostic`. 
- `E3A_scenario`. 
- `E3A_nmin5`. 
- `E3A_evidence`. 
- `E3A_human_review_worklist`. 

### Dataset evidence
- `XXXX_LSP_peru1235_Keypoints`. 
- `Aprendo_extracted`. 
- `Keypoints_retry`. 
- `LSP_Sessions`. 
- `PUCP305` invalid. 
- `FAHXZY`. 
- Official URLs + checksums + licenses in previous verified `PHASE`, `FINAL`, `E3A` + `PUCP` API records. 
- No downloads in this phase. 

---

## 14. Recommendation final

1. **Do not iniciar entrenamiento.** `PARTIALLY_PREPARED`. 
2. **Recommended first real experiment:** conditional **restricted DGI156 BiLSTM hands-only `E3a`, not full `1.083`.** 
3. **Human review + `n_min` + `n_classes` + `n_train/val/test` + `n_source/signer` + valid `stratified_grouped_split`.** 
4. **Recover + verify DGI156 `Videos`,`Keypoints.tar`,`SRT`,`Información`.** 
5. **Use Aprendo conditional, not independent `n_groups=2`.** 
6. **Repair PUCP305.** 
7. **Verify FAHXZY + no independence.** 
8. **Annotate LSP Sessions.** 
9. **Keep ASL independent.** 
10. **No invented progress.** 

**STOP.** No training, no implementation, no download, no experiments. Wait explicit authorization.

---

**Entregable creado:** `reports/dataset_audit/LSP_GLOBAL_TRAINING_READINESS.md`.