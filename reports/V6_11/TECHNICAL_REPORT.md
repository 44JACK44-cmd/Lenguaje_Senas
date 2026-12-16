# LSP Connect V6.11 — Informe técnico (iconos de navegación dibujados, sin archivos de terceros)

APK: `android/LSPConnect-v6.11-debug.apk` (197.557.747 B), SHA-256
`2878C0BC587509FA625FA7E402403E0A987782396D6FE8354BA5BCA80088E941`, versionName 6.11 / code 31.
Base: V6.10 ASL-only.

## Iconos tipo Flaticon/icon-icons, implementados como glifos propios
El usuario pidió iconos de icon-icons.com (casita, dos personitas, libro…). Se revisó la
página: muestra **previews de packs** y empuja el plan Pro para uso comercial/descargas
ilimitadas; los PNG individuales provienen de Flaticon con licencia/atribución por icono.
Redistribuirlos dentro del APK sin esa licencia pondría en riesgo el proyecto, así que se
dibujaron **equivalentes propios con Canvas** (mismo significado, cero archivos de terceros):

- `HomeMark` — casita (techo + paredes + puerta)
- `PeopleMark` — dos personitas (principal + secundaria translúcida)
- `BookMark` — libro abierto
- `HistoryMark` — reloj con flecha de retorno
- `ChartMark` — barras (registro de modelos)
- `HandMark` reutilizado — Practicar / Reconocer

Aplicados en:
- **Barra inferior**: Inicio(casita) · Conversación(personitas) · Biblioteca(libro) ·
  Practicar(mano) · Historial(reloj), con tinte blanco en la activa y gris en reposo,
  conservando la etiqueta corta debajo para no perder claridad.
- **Tarjetas de Inicio**: personitas en “Conversación continua”, libro en “Biblioteca”,
  mano en “Practicar”.
- **Registro de modelos**: icono de barras junto al enlace.

## Verificación
- Build + tests en verde; instalación `Success` en el teléfono físico.
- Captura en el teléfono (Inicio): barra inferior con los cinco iconos visibles
  (casita activa en blanco, personitas, libro, mano y reloj en gris) y la tarjeta
  “Conversación continua” con el icono de personitas en su caja superior.

## Nota sobre archivos de icon-icons/Flaticon
Si en el futuro se descargan iconos concretos **con su licencia** (p. ej. gratuitos con
atribución) y se dejan los archivos en el workspace, se pueden embeber como imágenes con
su crédito en Ajustes. A fecha de V6.11 no se incluyó ningún archivo de terceros: todos los
iconos de la app son dibujos propios (Canvas) o del set básico de Material.
