# LSP Connect V6.0 — Informe final ASL-only (dos datasets)

APK: `android/LSPConnect-v6.0-debug.apk` (197.459.455 B), SHA-256
`2CABAD58E154A6FE698E9B24ADB8498AC50B4071D3FE66E24994DDF7BF9086DC`, versionName 6.0 / code 20.
La app trabaja **solo con ASL · EE. UU.** (decisión del usuario, V6.0). Los demás datasets
fueron eliminados del disco y del APK (detalle de la limpieza en `reports/V5_9`).

## Datasets de la app (los únicos dos)

### 1. SignAlphaSet (ASL · EE. UU., CC BY 4.0 según auditoría del proyecto)
- 26.000 imágenes en workspace (`data/downloads/SignAlphaSet`); **26 imágenes** embarcadas
  (una por letra, `assets/asl_letters/`), usadas como respaldo visual del deletreo.
- Modelo embarcado `asl-signalpha-robust` (extraído estático 32×32): test F1 tight 0,9992 /
  loose-sim 0,9895 (M19, split del dataset; no es generalización a personas verificada).
- Rol en la app: reconocimiento estático letra a letra (primer plano) y respaldo de imagen
  cuando una clase no tiene clip.

### 2. ASL_dynamic (ASL · EE. UU., Mendeley según ficha M18)
- 297 clips únicos tras deduplicación SHA-256 (M18); frames originales en
  `data/raw/ASL_dynamic` por clase (26 letras + HELLO, NO, SORRY, THANKYOU, YES).
- Modelo embarcado `asl-dynamic-tcn` (bodyrel90 32×90, 31 clases): test F1 0,9667 (M18,
  split aleatorio).
- Rol en la app:
  - **Reconocimiento dinámico** de la seña completa (secundario/desempate frente al estático).
  - **Producción Español→ASL con movimiento**: 31 clips MP4 recodificados desde los frames
    originales (320×240, ~1,08 MB en total, `assets/asl_clips/`), uno por clase. La pantalla
    Voz→Señas mapea palabras completas (HOLA→HELLO, GRACIAS→THANKYOU, SÍ→YES, NO, PERDÓN→SORRY)
    y deletrea el resto letra a letra, reproduciendo los clips en secuencia (con modo
    pantalla completa) y usando las imágenes de SignAlphaSet como respaldo.
  - 31 secuencias de referencia bodyrel90 para reconstrucción en Biblioteca (únicas
    referencias embarcadas desde V6.0).

## Fusión de reconocimiento en la app
Si el modelo estático (imagen) y el dinámico (landmarks) discrepan, la burbuja lo muestra
(«Imagen: X · Movimiento: Y»), confirma el dinámico al terminar la seña y usa el estático
solo si el dinámico se abstiene (verificado en teléfono real: la C hecha con la mano salía
como F en imagen y C en dinámico; desde V5.7/V6.0 el resultado confirmado es la C del
dinámico, con su confianza real).

## Qué se eliminó en V6.0
- Del APK: modelos, biblioteca, clips, miniaturas, diccionario y referencias de los datasets
  salientes; el catálogo y el registro embarcados listan únicamente SignAlphaSet y
  ASL_dynamic (verificado en emulador: Biblioteca muestra solo esas dos tarjetas y
  «Clases en biblioteca: 31»).
- Del disco: las carpetas de datos de los datasets salientes y sus pesos finales
  (los informes históricos se conservan como archivo en `reports/`).
- De la interfaz: selector de lengua (Inicio presenta ASL como única lengua, sin botones
  duplicados) y ajuste de idioma en Configuración.

## Verificación V6.0
- Build + tests unitarios en verde; instalación `Success` en teléfono físico y emulador.
- Emulador (UIAutomator): Inicio ASL-only sin elementos LSP; Voz→Señas con pill ASL,
  botón Pantalla completa y, al procesar «hola», activación del clip HELLO (la franja vacía
  desaparece y entra la rama de clip, sin crash); Biblioteca solo con SignAlphaSet/ASL_dynamic.
- Teléfono físico: misma instalación; reconocimiento ASL en vivo ya verificado en V5.7
  (C del dinámico sobre la F de imagen).

## Límites (sin cambios)
- ASL_dynamic/SignAlphaSet con splits aleatorios: las métricas no prueban generalización a
  personas nuevas sin verificación independiente.
- Español→ASL por clips/deletreo: no es traducción gramatical de frases; solo las 5 palabras
  completas + abecedario.
- Holistic ~5–12 FPS en el teléfono limita la inmediatez del reconocimiento en vivo.
