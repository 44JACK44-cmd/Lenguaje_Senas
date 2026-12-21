# LSP Connect V6.12 — Informe técnico (detección de manos y reconocimiento en Conversación/Reconocer)

APK: `android/LSPConnect-v6.12-debug.apk`, SHA-256
`E95E3624821A6E156E09D2520027DE90CBF7830294DA0B5C3910C5758E10A269`, versionName 6.12 / code 32.
Base: V6.11 ASL-only.

## Reporte
«En conversación continua y señas a español no reconoce muy bien; el esqueleto debe funcionar
al 100 %; demora en identificar una mano y detecta mal.»

## Causas encontradas y correcciones
1. **Bug de preservación de predicciones**: cada clasificación por spans llamaba a `onPredict`
   con el slot estático en `null`, y la UI lo asignaba sin preservar (`predAsl = s`), borrando la
   predicción estática anterior y reiniciando la estabilidad de la letra confirmable en ambas
   pantallas. Ahora los cuatro slots se preservan (`s ?: predAsl`, etc.) y la estabilidad se
   calcula sobre los estados preservados.
2. **Umbrales de detección de MediaPipe**: se bajan a los setters reales de tasks-vision 1.4.0
   (`setMinHandLandmarksConfidence(0,35)`, pose presencia/detección 0,4) frente a los de fábrica
   (0,5): se detectan más manos en campo, con más falsos positivos que la fusión descarta.
3. **Respaldo del dinámico con buffer más limpio**: la clasificación periódica sin movimiento
   ahora usa solo los últimos 20 frames (antes 90 en rodante mezclando señas anteriores),
   mejorando la confianza del dinámico en letras sostenidas.
4. **Esqueleto que no parpadea**: retención visual y de diagnóstico de 900 → **1500 ms**.
5. **Guía de encuadre**: sin manos detectadas, Reconocer muestra «Muestra tu mano en el centro
   del cuadro, con luz frontal» y Conversación el equivalente en su estado.

## Verificación
- Build + tests en verde; instalación `Success` en teléfono físico y emulador.
- Emulador: Reconocer abre con burbuja RESULTADO y botón Capturar, 0 FATAL. La escena virtual
  del emulador produce detecciones espurias, por lo que la rama de guía no se disparó ahí: su
  verificación en vivo queda para el teléfono del usuario.
- Teléfono físico: en el momento de la prueba estaba bloqueado (sin volcados); la instalación
  quedó hecha y el proceso vivo sin FATAL.

## Límite honesto (no se promete 100 %)
Ningún detector basado en cámara garantiza 100 %: MediaPipe sigue dependiendo de luz frontal,
distancia, fondo y que la mano esté en cuadro (~119–153 ms/appor frame medidos). Lo que sí se
garantiza en esta versión: cuando MediaPipe ve la mano, el mapeo no se borra al primer frame
perdido, la predicción no se descarta entre clasificaciones y el dinámico se evalúa sobre frames
recientes de la seña actual.
