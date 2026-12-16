# LSP Connect — APK Android

Aplicación Android (Kotlin + Jetpack Compose + CameraX + MediaPipe Holistic + ONNX Runtime)
para comunicación bidireccional LSP ↔ español, con rama ASL independiente.

## Pantallas (exactamente las pedidas)

1. **Inicio** — tarjetas “Señas a español” (azul oscuro) y “Español a señas” (turquesa), sin registro.
2. **Señas → español** — cámara real con esqueleto en vivo (manos/pose/rostro), predicción
   continua sin clics, tarjeta RESULTADO con confianza **calibrada** y abstención honesta
   (“No hemos podido reconocer esta seña. Inténtalo nuevamente”), botones Iniciar/Pausar,
   Limpiar y Escuchar (TTS), selector de cámara.
3. **Español → señas** — texto (o voz con `RecognizerIntent` es-PE), botón Procesar,
   planificación por diccionario verificado desde corpus paralelo y **reproducción de clips
   reales del dataset** en secuencia (play/pause/repetir/velocidad). Lo que no existe se
   reporta como “Esta seña todavía no está disponible” (sin sustituciones silenciosas).

Configuración (diálogo secundario desde el engranaje): idioma de señas (LSP/ASL),
cámara frontal/trasera, velocidad de reproducción y de voz, tamaño de texto, acceso a
**Historial** (Room local, sin vídeos) e información de la app.

## Modelos (sin modificar pesos originales)

| Archivo en assets | Modelo | Vocabulario | Notas |
|---|---|---|---|
| `models/dgi156.onnx` | TCN fine-tuned M16 congelado M17 | 184 glosas DGI | scaler/temp/umbral de su config |
| `models/aprendo.onnx` | TCN focal transferido M16 congelado M17 | 117 glosas Aprendo | idem |
| `models/asl_robust.onnx` | CNN robusta M19 (entrenada con recortes tipo webcam) | 26 letras ASL | rama ASL independiente |
| `holistic_landmarker.task` | MediaPipe Holistic (copia del repo) | — | detección en vivo |

Las predicciones LSP y ASL **nunca se mezclan**: cada modelo conserva su vocabulario y
su scaler. La inferencia corre fuera del hilo UI (executor/CameraX analyzer) y la cámara/micrófono
se liberan al salir de cada pantalla (`DisposableEffect`).

## Compilación

Requisitos: JDK 17+, Android SDK (compileSdk 35, minSdk 28 por MediaPipe 1.4.0).

```powershell
# En Windows, si la ruta del proyecto tiene caracteres no-ASCII (p. ej. "ñ"),
# compila vía un junction en ruta ASCII (los archivos quedan en el repo):
cmd /c mklink /J C:\lspbuild "G:\misProyectos\lenguaje de señas\android"
cd C:\lspbuild
.\gradlew.bat assembleDebug
# APK: app\build\outputs\apk\debug\app-debug.apk  (copia entregada: android\LSPConnect-debug.apk)
```

Notas de entorno: `gradle.properties` incluye `android.overridePathCheck=true`;
`local.properties` debe llevar `sdk.dir` con forward slashes. Dependencias fijadas en
`app/build.gradle.kts` (Compose BOM 2024.10.01, CameraX 1.4.1,
`com.google.mediapipe:tasks-vision:1.4.0`, ONNX Runtime Android 1.19.2, Room 2.6.1).

## Instalación

```powershell
adb install android\LSPConnect-debug.apk
# o copia el APK al teléfono y ábrelo (permitir instalación desde esta fuente)
```

## Pruebas realizadas (honestas)

- ✅ `assembleDebug` exitoso · APK debug generado (196 MB, incluye nativos de todos los ABI).
- ✅ Tests unitarios JVM (`testDebugUnitTest`): remuestreo 32 frames e identidad bodyrel.
- ✅ En emulador (AVD vibegrab_api34, x86_64): instalación OK, permisos cámara/micrófono,
  pantalla principal compuesta (verificada por jerarquía UIAutomator), navegación a
  “Señas a español” sin crash (MediaPipe 1.4.0 trae binario x86_64; la 0.10.14 no).
- ⚠️ Las capturas de pantalla headless del emulador salen **negras** (render swiftshader
  sin ventana): la verificación visual en dispositivo real queda pendiente por tu lado.
- ⚠️ La cámara del emulador es una escena virtual sin manos: la inferencia en vivo con
  manos reales debe probarse en tu teléfono.

## Limitaciones conocidas (sin maquillar)

- **Los modelos LSP son experimentales** (F1 test independiente ≈ 0.05/0.03): en señas
  nuevas se abstendrán mucho o fallarán; no es traducción continua ni capacidad validada.
- La dirección español→señas muestra **clips existentes del dataset** (etiquetas provisionales),
  no un avatar ni generación validada; palabras sin seña se listan como no disponibles.
- El abecedario ASL es la rama independiente (no evidencia de rendimiento LSP).
- Sin APK de release firmado: este es un APK **debug** instalable para pruebas.

## Regenerar assets (modelos → ONNX)

Desde la raíz del repo: `python android\tools\export_assets.py`
(exporta los congelados de `models/final/` a `android/app/src/main/assets/`).
