# Guión de exposición — 10 minutos

**Proyecto:** Reconocimiento y producción bidireccional de ASL en Android mediante fusión estático+dinámico  
**Autor:** Jack Aymara Enciso — Universidad Nacional Micaela Bastidas de Apurímac  
**Ritmo:** ~150 palabras/min · total **10:00**. En el PPTX, este mismo texto va en las **notas del expositor** de cada diapositiva (Vista → Panel de notas).

| # | Diapositiva | Tiempo |
|---:|---|---:|
| 1 | Portada | 0:00–0:30 |
| 2 | Resumen ejecutivo | 0:30–1:05 |
| 3 | El problema (caso C/F) | 1:05–1:45 |
| 4 | Objetivos OE1–OE5 | 1:45–2:10 |
| 5 | Separador “Los datos” | 2:10–2:15 |
| 6 | Dataset A — SignAlphaSet | 2:15–3:00 |
| 7 | Dataset B — ASL_dynamic | 3:00–3:40 |
| 8 | Hasta dónde llegaron los creadores | 3:40–4:15 |
| 9 | Dónde se quedaron | 4:15–4:45 |
| 10 | Nuestro aporte | 4:45–5:20 |
| 11 | Separador “Los modelos” | 5:20–5:25 |
| 12 | Flujo de trabajo | 5:25–6:05 |
| 13 | Pipeline por modalidad | 6:05–6:30 |
| 14 | Arquitecturas | 6:30–6:55 |
| 15 | Entrenamiento reproducible | 6:55–7:25 |
| 16 | Resultados finales | 7:25–7:55 |
| 17 | Curvas y confusiones | 7:55–8:20 |
| 18 | Grad-CAM y casos límite | 8:20–8:40 |
| 19 | Fusión: caso C en mano real | 8:40–9:05 |
| 20 | La aplicación, todas las ventanas | 9:05–9:25 |
| 21 | Práctica con semáforo | 9:25–9:40 |
| 22 | Limitaciones y pendiente | 9:40–9:50 |
| 23 | Detalle de datos, semillas y elección | 9:50–9:55 |
| 24 | Conclusiones y entrega | 9:55–10:00 |

## Texto por diapositiva

**1 · Portada (0:30)**  
“Buenas tardes. Soy Jack Aymara Enciso, de la Universidad Nacional Micaela Bastidas de Apurímac. Presentaré el proyecto de reconocimiento y producción bidireccional de lengua de señas americana en Android, construido únicamente con SignAlphaSet y ASL_dynamic.”

**2 · Resumen ejecutivo (0:35)**  
“En una frase: entrené dos modelos —uno de imagen y uno de movimiento—, los fusioné en una app y los verifiqué en un teléfono real. La CNN estática llega a F1 0,9992 en recorte ajustado y 0,9895 en simulación holgada; la TCN dinámica, 0,9667. Todo corre offline en el teléfono.”

**3 · El problema (0:40)**  
“El punto de partida fue un error real: haciendo la letra C, el modelo de imagen decía F. El modelo dinámico, que mira el movimiento por landmarks, decía C con 87 %. Ahí nació la pregunta: ¿la fusión puede superar en campo al mejor modelo de laboratorio?”

**4 · Objetivos (0:25)**  
“Planteé cinco objetivos: auditar ambos datasets, entrenar y seleccionar modelos por validación, fusionarlos en Android, producir señas desde español y personalizar en el dispositivo sin subir datos.”

**5 · Separador datos (0:05)**  
“Primero, los datos: dos modalidades de una misma publicación.”

**6 · Dataset A (0:45)**  
“El Dataset A, SignAlphaSet, son 26.000 fotos del abecedario tomadas con iPhone, fondo negro y tres participantes. Su finalidad en mi proyecto es la modalidad estática: clasificar la postura de la mano en un instante y respaldar visualmente el deletreo.”

**7 · Dataset B (0:40)**  
“El Dataset B, ASL_dynamic, son 300 vídeos de 2 a 3 segundos, 31 gestos por 10 vídeos. Tras deduplicar por SHA-256 quedan 297 clips únicos. Su finalidad es la contraria: reconocer la seña como secuencia y producir el movimiento real en el sentido español→señas.”

**8 · Hasta dónde llegaron (0:35)**  
“Los creadores, Garg y colaboradores, publicaron datasets y benchmarks: MobileNetV2 llegó a 99,60 % sobre lo estático, con validación cruzada de 98,8 %. Es un trabajo de datos muy sólido y bien documentado; los tres benchmarks son solo de imágenes estáticas.”

**9 · Dónde se quedaron (0:30)**  
“Pero lo dejaron escrito: el modelado dinámico quedaba como trabajo futuro. No hay modelo temporal entrenado, ni fusión, ni app móvil, ni prueba con manos fuera del fondo negro controlado.”

**10 · Nuestro aporte (0:35)**  
“Ahí aportamos nosotros: entrenamos el dinámico que faltaba, reentrenamos el estático para que no colapse con recortes holgados, fusionamos ambos con corrección en vivo, y construimos la app bidireccional en el alcance implementado —reconocer, conversar por turnos, producir y practicar—, aunque la conversación continua aún no está terminada al cien por ciento, como se declara en limitaciones.”

**11 · Separador modelos (0:05)**  
“Ahora, cómo se entrenó todo esto.”

**12 · Flujo de trabajo (0:40)**  
“El flujo tuvo ocho etapas verificables: búsqueda del DOI, limpieza y auditoría, preprocesamiento por modalidad, entrenamiento con selección por validación, test una sola vez, exportación ONNX, integración con fusión y pruebas en teléfono. Si una etapa no validaba, el modelo no se embarcaba: así cayó, por ejemplo, un modelo combinado que entrené después.”

**13 · Pipeline (0:25)**  
“Por un lado, la imagen se recorta alrededor de la mano y entra en gris 32×32. Por otro, MediaPipe extrae landmarks, los normalizo respecto de los hombros en bodyrel90 y remuestreo a 32 pasos para la TCN. El escalador se ajustó solo con entrenamiento.”

**14 · Arquitecturas (0:25)**  
“La CNN tiene 623.898 parámetros y tres bloques conv-pool. La TCN, 90.592, con convoluciones temporales dilatadas. Ambas terminan en softmax: 26 letras la una, 31 gestos la otra.”

**15 · Entrenamiento reproducible (0:30)**  
“Si el docente quiere reejecutarlo, son estos tres comandos: el script M19 para la CNN —20 épocas, unos 12 minutos en CPU—; el script M18 para la TCN —segundos, porque son 297 clips—; y el notebook de evaluación con papermill, que reproduce curvas, confusiones y Grad-CAM en un minuto. Los modelos finales usan una semilla única (4242); la evaluación reproducible usa SEED=42 para los splits deterministas.”

**16 · Resultados (0:30)**  
“Los números finales: CNN 0,9992 en recorte exacto y 0,9895 simulando webcam holgada —frente a 0,4747 del modelo anterior ahí—; TCN 0,9667 en su test. Lo digo con cautela: son techos de laboratorio, no prueba de generalización. El modelo combinado que entrené después quedó descartado: F1 val 0,0253 · test 0,0151. Semilla única 4242 (modelos finales) · SEED=42 (eval reproducible); mejor época: CNN 7 · TCN 12. Tabla del mejor modelo: M19 CNN robust (input 32×32 gris, 623.898 parámetros, 26 letras, F1 test 0,9992 ajustado / 0,9895 loose-sim); M18 TCN (input secuencia 32×90, 90.592 parámetros, 31 gestos, F1 test 0,9667, n=62).”

**17 · Curvas y confusiones (0:25)**  
“Estas son las curvas reales y las matrices de confusión del notebook ejecutado. La diagonal domina: en lo estático solo hay 3 errores en 3.900 imágenes.”

**18 · Grad-CAM y fallos (0:20)**  
“El mapa de calor confirma que la CNN mira la mano —dedos y palma— en A, C y F. Y estos son los casos de menor confianza: el margen donde la fusión evita el error.”

**19 · Fusión, caso C (0:25)**  
“Esta es la captura en mi teléfono: la C quedó confirmada al 87 % por el dinámico, con la secuencia ya registrada. La regla es simple: si el dinámico discrepa con confianza mayor o igual a 0,30, manda él y corrige en vivo; la burbuja muestra ambos porcentajes, sin ocultar nada.”

**20 · La aplicación (0:20)**  
“En la app todo está con iconos: reconocer, conversar por turnos, producir señas desde texto o voz, biblioteca de 31 clases y práctica. Y en el sentido inverso, el español se convierte en clips reales: hola sale como HELLO, gracias como THANKYOU.”

**21 · Práctica (0:15)**  
“En práctica, el semáforo dice en vivo si vas bien —verde— o muy bajo —rojo— contra la seña meta; y tus ejemplos guardados se pueden ver con su esqueleto, su fecha y sus distancias, y borrar si salieron mal.”

**22 · Limitaciones (0:10)**  
“Y lo digo claro: la conversación continua todavía no está terminada al cien por ciento: funciona por turnos, pero su reconocimiento en vivo sigue en validación con mano real. Lo que no afirmo: hay solo tres signantes de origen y splits aleatorios, así que falta validación con personas nuevas; las etiquetas no fueron verificadas por humanos y la cadena corre a unos 6 FPS.”

**23 · Detalle de datos, semillas y elección (0:05)**  
“Esta diapositiva resume datos, semillas y el detalle del mejor modelo (en tarjetas): splits estático 18.200/3.900/3.900 y dinámico 206/29/62; semilla única 4242 (modelos finales) y SEED=42 (eval reproducible); mejores épocas CNN 7 y TCN 12; M19 CNN robust (input 32×32 gris, 623.898 parámetros, 26 letras, F1 test 0,9992 ajustado / 0,9895 loose-sim) y M18 TCN (input secuencia 32×90, 90.592 parámetros, 31 gestos, F1 test 0,9667, n=62); el combinado se descartó (F1 val 0,0253 · test 0,0151).”

**24 · Conclusiones y entrega (0:10)**  
“Cerramos el hueco que los creadores dejaron abierto, del benchmark estático a un sistema bidireccional en el teléfono, con cada cifra trazable a un manifiesto o una captura. Entregables: APK V6.12, informe SAI, notebook ejecutado y código en GitHub: github.com/44JACK44-cmd/Lenguaje_Senas. El proyecto está en GitHub (github.com/44JACK44-cmd/Lenguaje_Senas): rutas reports\experiments\…, models\final\…, reports\V6_11\notebooks\…. Gracias; quedo atento a sus preguntas.”

## Preguntas probables del docente (respuestas cortas)

- **¿Dónde lo entrenaste?** En CPU con PyTorch: CNN M19 (20 épocas, ~12 min) y TCN M18 (segundos). Comandos exactos en la diapositiva 15.
- **¿Cuál es el mejor modelo?** Por modalidad: CNN robusta M19 en estático y TCN M18 en dinámico. En uso real manda el dinámico ≥0,30 (verificado con la C).
- **¿Y el notebook?** El ejecutable que sí corre sin artefactos borrados es `evaluate_models_reproducible.ipynb`; el ejecutado histórico es evidencia de las corridas originales.
- **¿Por qué solo 2 datasets?** Porque son las dos modalidades de la misma publicación; el resto no aportó modelos embarcables y fue eliminado tras medirlo.
- **¿Esto es traducción automática?** No: es reconocimiento de 31 gestos aislados + producción por clips/deletreo. La traducción gramatical continua queda fuera de alcance y así se declara.
- **¿Similitud/plagio?** Verificación local tipo Turnitin: 0,15 % contra fuentes externas (ver Apéndice D); el % oficial lo emite Turnitin institucional.
