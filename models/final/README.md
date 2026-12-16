# LSP CONECTA — modelos congelados (M17)

Congelación de los mejores checkpoints de M14–M16. Los checkpoints originales
se conservan intactos en sus fases; aquí hay copias byte a byte (`model.pt`)
con `checkpoint_metadata.json` (hashes SHA256) y `MANIFEST.sha256` global.

- `lsp/dgi156/` — TCN bodyrel90 (M16 fine-tune), 184 clases
- `lsp/aprendo/` — TCN bodyrel90 focal transferido (M16), 117 clases
- `asl/signalphaset/` — CNN imágenes (M14), 26 letras ASL (rama independiente)

Interfaz unificada: `reports/experiments/M17_CLOSURE/src/unified_inference.py`
(`load_model`, `predict`, `predict_proba`, `predict_with_abstention`,
`get_vocabulary`, `get_model_metadata`).

Arquitectura futura (interfaces preparadas, módulos **no** entrenados aún):
LSP→español: cámara → MediaPipe → keypoints → reconocedor aislado (este freeze)
→ reconocimiento secuencial futuro → glosas → representación lingüística → traducción → texto/voz.
Español→LSP: texto/voz → lingüístico → semántico → planificador → avatar/vídeos validados.
Ningún módulo lingüístico ni de generación está entrenado en M17.
