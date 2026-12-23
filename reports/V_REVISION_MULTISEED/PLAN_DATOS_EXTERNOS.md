# Plan de datos externos y alcance multilingüe (respuesta a la revisión)

Fecha: 2026-12-23. Este documento no reporta resultados nuevos; define la ruta
legal/metodológica para una validación externa y una eventual extensión
multilingüe, en sustitución de “extraer vídeos de la web” sin licencia.

## 1. Por qué no se raspan vídeos web arbitrarios

- Los vídeos públicos (YouTube, páginas de diccionarios de señas) tienen
  derechos de autor y condiciones de uso: descargarlos/redistribuirlos para
  entrenar sin licencia verificada expone al proyecto y contamina el
  manuscrito (el revisor exige verificar licencias de datasets y clips).
- La etiqueta de un vídeo web no está verificada (puede ser otra lengua de
  señas, una variante regional o una descripción incorrecta); entrenar con
  esas etiquetas propagaría el error que la revisión ya señala
  (`label_verified=false`).
- No existen metadatos de signante: sin identidad del signante no se puede
  hacer partición por persona, que es justo la validación que falta.

## 2. Por qué no existe un “modelo de lengua de señas internacional” único

- Cada lengua de señas es una lengua natural distinta (ASL ≠ LSM ≠ LSE ≠
  BISINDO…): el mismo concepto puede realizarse con configuraciones de mano
  distintas y una misma forma manual puede significar otra cosa en otra
  lengua. Fusionarlas en un solo clasificador sin identificador de lengua
  produciría colisiones de etiquetas.
- La *International Sign* (IS) es un sistema de contacto usado en contextos
  internacionales, no una lengua única ni un superconjunto de las demás;
  tampoco es ASL.
- Ruta correcta si se amplía: modelos o cabezas **por lengua** (etiqueta de
  lengua explícita en la entrada/salida), evaluados por separado.

## 3. Datasets externos reutilizables identificados (con condiciones)

| Dataset | Lengua | Licencia / acceso | Uso propuesto |
|---|---|---|---|
| MS-ASL (Microsoft) | ASL | Descarga oficial (Microsoft Download Center); términos de la ficha oficial — verificar antes de redistribuir; los vídeos se referencian por URL/fuente | **Validación externa** de las clases solapadas (HELLO, THANK YOU, YES, NO, SORRY…) con signantes del dataset, sin reentrenar el modelo embarcado |
| WLASL (Li et al., WACV 2020) | ASL | C-UDA 1.0 (uso académico/computacional, no comercial); vídeos desde fuentes/YouTube vía su repo, con proceso de solicitud para faltantes | Validación externa ampliada y, solo bajo C-UDA, estudio de transferencia; no redistribuir vídeos en la APK |
| How2Sign | ASL (continua) | CC BY-NC 4.0 (no comercial); ~290 GB train — inviable aquí | Referencia de estado del arte; no descargar en este ciclo |
| LSFB, AzSLD, BISINDO, FSL (Zenodo/Mendeley) | Otras lenguas de señas | CC BY / CC BY-NC según ficha | Solo ilustran la ruta multilingüe por lengua; no se mezclan con ASL |

## 4. Protocolo propuesto (cuando se autorice el acceso)

1. Descargar MS-ASL/WLASL por sus canales oficiales, registrar versión,
   fecha de descarga, licencia y conteo de vídeos efectivamente obtenidos
   (los enlaces caducan: reportar faltantes).
2. Filtrar solo clases solapadas con nuestro vocabulario (31 gestos) y
   aplicar exactamente el mismo preprocesamiento (MediaPipe Holistic →
   bodyrel90 32 pasos; recorte 32×32 para CNN).
3. Evaluar el modelo **ya embarcado, sin reentrenar**, con partición por
   signante/fuente cuando el dataset lo permita; reportar F1/acc por clase,
   soporte e IC, sin afirmar generalización más allá de ese protocolo.
4. Si se entrena con datos externos: nueva versión del modelo con etiqueta
   de lengua, selección solo por validación, test bloqueado, ≥5 semillas y
   registro de hashes/licencias. Nunca redistribuir vídeos WLASL/MS-ASL
   dentro de la APK salvo que la licencia lo permita expresamente.

Conclusión: la vía web correcta no es “raspar vídeos”, sino MS-ASL/WLASL
por sus canales oficiales y bajo sus términos — y el resultado sería un
sistema ASL validado externamente, no un “lenguaje internacional”.
