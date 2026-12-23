# Guión de exposición — 10 minutos

**Proyecto:** Reconocimiento de ASL y reproducción de señas en Android mediante fusión estático+dinámico  
**Autor:** Jack Aymara Enciso — Universidad Nacional Micaela Bastidas de Apurímac  
**Ritmo:** ~150 palabras/min · total **10:00**. En el PPTX, este mismo texto va en las **notas del expositor** de cada diapositiva (Vista → Panel de notas).

| # | Diapositiva | Tiempo |
|---:|---|---:|
| 1 | Portada | 0:00–0:25 |
| 2 | Resumen ejecutivo | 0:25–0:55 |
| 3 | El problema (caso C/F) | 0:55–1:30 |
| 4 | Objetivos OE1–OE5 | 1:30–1:55 |
| 5 | Separador “Los datos” | 1:55–2:00 |
| 6 | Dataset A — SignAlphaSet | 2:00–2:35 |
| 7 | Dataset B — ASL_dynamic | 2:35–3:10 |
| 8 | Hasta dónde llegaron los creadores | 3:10–3:40 |
| 9 | Dónde se quedaron | 3:40–4:05 |
| 10 | Nuestro aporte | 4:05–4:35 |
| 11 | Separador “Los modelos” | 4:35–4:40 |
| 12 | Flujo de trabajo | 4:40–5:10 |
| 13 | Arquitecturas | 5:10–5:35 |
| 14 | Entrenamiento reproducible | 5:35–6:00 |
| 15 | Configuración del entrenamiento | 6:00–6:25 |
| 16 | Resultados finales | 6:25–6:55 |
| 17 | Nuestros modelos y el mejor modelo | 6:55–7:25 |
| 18 | Curvas y confusiones | 7:25–7:50 |
| 19 | Grad-CAM y casos límite | 7:50–8:10 |
| 20 | Separador “La aplicación” | 8:10–8:15 |
| 21 | Fusión: caso C en mano real | 8:10–8:35 |
| 22 | La aplicación, todas las ventanas | 8:35–8:55 |
| 23 | Práctica con semáforo | 8:55–9:15 |
| 24 | Limitaciones y pendiente | 9:15–9:40 |
| 25 | Conclusiones y entrega | 9:40–10:00 |

## Texto por diapositiva

**1 · Portada (0:25)**  
“Buenas tardes. Soy Jack Aymara Enciso, de la Universidad Nacional Micaela Bastidas de Apurímac. Presentaré el proyecto de reconocimiento de ASL y reproducción de señas en Android, construido únicamente con SignAlphaSet y ASL_dynamic.”

**2 · Resumen ejecutivo (0:30)**  
“En una frase: entrené dos modelos —uno de imagen y uno de movimiento—, los fusioné en una app y los verifiqué en un teléfono real. La CNN estática llega a F1 0,9992 en recorte ajustado y 0,9895 en simulación holgada; la TCN dinámica, 0,9667. Todo corre offline en el teléfono.”

**3 · El problema (0:35)**  
“El punto de partida fue un error real: haciendo la letra C, el modelo de imagen decía F. El modelo dinámico, que mira el movimiento por landmarks, decía C con 87 %. Ahí nació la pregunta: ¿la fusión puede superar en campo al mejor modelo de laboratorio?”

**4 · Objetivos (0:25)**  
“Planteé cinco objetivos: auditar ambos datasets, entrenar y seleccionar modelos por validación, fusionarlos en Android, producir señas desde español y personalizar en el dispositivo sin subir datos.”

**5 · Separador datos (0:05)**  
“Primero, los datos: dos modalidades de una misma publicación.”

**6 · Dataset A (0:35)**  
“El Dataset A, SignAlphaSet, son 26.000 fotos del abecedario tomadas con iPhone, fondo negro y tres participantes. Su finalidad en mi proyecto es la modalidad estática: clasificar la postura de la mano en un instante y respaldar visualmente el deletreo.”

**7 · Dataset B (0:35)**  
“El Dataset B, ASL_dynamic, son 300 vídeos de 2 a 3 segundos, 31 gestos por 10 vídeos. Tras deduplicar por SHA-256 quedan 297 clips únicos. Su finalidad es la contraria: reconocer la seña como secuencia y producir el movimiento real en el sentido español→señas.”

**8 · Hasta dónde llegaron (0:30)**  
“Los creadores, Garg y colaboradores, publicaron datasets y benchmarks: MobileNetV2 llegó a 99,60 % sobre lo estático, con validación cruzada de 98,8 %. Es un trabajo de datos muy sólido y bien documentado; los tres benchmarks son solo de imágenes estáticas.”

**9 · Dónde se quedaron (0:25)**  
“Pero lo dejaron escrito: el modelado dinámico quedaba como trabajo futuro. No hay modelo temporal entrenado, ni fusión, ni app móvil, ni prueba con manos fuera del fondo negro controlado.”

**10 · Nuestro aporte (0:30)**  
“Ahí aportamos nosotros: entrenamos el dinámico que faltaba, reentrenamos el estático para que no colapse con recortes holgados, fusionamos ambos con corrección en vivo, y construimos la app de reconocimiento y reproducción en el alcance implementado —reconocer, conversar por turnos, reproducir clips/deletreo y practicar—, aunque la conversación continua aún no está terminada al cien por ciento, como se declara en limitaciones.”

**11 · Separador modelos (0:05)**  
“Ahora, cómo se entrenó todo esto.”

**12 · Flujo de trabajo (0:30)**  
“El flujo tuvo ocho etapas verificables: búsqueda del DOI, limpieza y auditoría, preprocesamiento por modalidad, entrenamiento con selección por validación, test una sola vez, exportación ONNX, integración con fusión y pruebas en teléfono. Si una etapa no validaba, el modelo no se embarcaba: así cayó, por ejemplo, un modelo combinado que entrené después.”

**13 · Pipeline (0:25)**  
“Por un lado, la imagen se recorta alrededor de la mano y entra en gris 32×32. Por otro, MediaPipe extrae landmarks, los normalizo respecto de los hombros en bodyrel90 y remuestreo a 32 pasos para la TCN. El escalador se ajustó solo con entrenamiento.”

**14 · Arquitecturas (0:25)**  
“La CNN tiene 623.898 parámetros y tres bloques conv-pool. La TCN, 90.592, con convoluciones temporales dilatadas. Ambas terminan en softmax: 26 letras la una, 31 gestos la otra.”

**15 · Entrenamiento reproducible (0:25)**  
“Si el docente quiere reejecutarlo, son estos tres comandos: el script M19 para la CNN —20 épocas, unos 12 minutos en CPU—; el script M18 para la TCN —segundos, porque son 297 clips—; y el notebook de evaluación con papermill, que reproduce curvas, confusiones y Grad-CAM en un minuto.”

**16 · Configuración del entrenamiento (0:25)**  
“Aquí el detalle: la CNN se entrenó con 20 épocas y su mejor época fue la 7; la TCN con 60 épocas y su mejor época fue la 12. Entrené 5 semillas (4242, 42, 123, 2024, 7) con la configuración congelada y el modelo embarcado sigue siendo el seleccionado por validación; para la evaluación reproducible usé SEED=42 en los splits. División: estático 18.200/3.900/3.900 y dinámico 206/29/62. Tiempos: CNN 735 segundos, TCN 13 segundos en CPU.”

**17 · Resultados (0:30)**  
“Los números finales: CNN 0,9992 en recorte exacto y 0,9895 simulando webcam holgada —frente a 0,4747 del modelo anterior ahí—; TCN 0,9667 en su test. Lo digo con cautela: son techos de laboratorio, no prueba de generalización. El modelo combinado que entrené después quedó descartado: F1 val 0,0253 · test 0,0151.”

**18 · Nuestros modelos y el mejor modelo (0:30)**  
“Nuestros modelos finales son dos. El mejor estático es M19 CNN robusta: entrada 32×32 en gris, 623.898 parámetros, 26 letras; F1 0,9992 ajustado y 0,9895 en recorte holgado. Se eligió por mejor F1 de validación y porque aguanta recortes flojos, donde el anterior colapsaba. El mejor dinámico es M18 TCN: entrada 32×90 de landmarks, 90.592 parámetros, 31 gestos; F1 0,9667 en test (n=62). Se eligió porque modela el movimiento —el hueco que los creadores dejaron— y corrige al estático en vivo. El criterio: selección solo por validación, test una sola vez por familia.”

**19 · Curvas y confusiones (0:25)**  
“Estas son las curvas reales y las matrices de confusión del notebook ejecutado. La diagonal domina: en lo estático solo hay 3 errores en 3.900 imágenes.”

**20 · Grad-CAM y casos límite (0:20)**  
“El mapa de calor confirma que la CNN mira la mano —dedos y palma— en A, C y F. Y estos son los casos de menor confianza: el margen donde la fusión evita el error.”

**21 · Fusión, caso C (0:25)**  
“Esta es la captura en mi teléfono: la C quedó confirmada al 87 % por el dinámico, con la secuencia ya registrada. La regla es simple: si el dinámico discrepa con confianza mayor o igual a 0,30, manda él y corrige en vivo; la burbuja muestra ambos porcentajes, sin ocultar nada.”

**22 · La aplicación (0:20)**  
“En la app todo está con iconos: reconocer, conversar por turnos, producir señas desde texto o voz, biblioteca de 31 clases y práctica. Y en el sentido inverso, el español se convierte en clips reales: hola sale como HELLO, gracias como THANKYOU.”

**23 · Práctica (0:20)**  
“En práctica, el semáforo dice en vivo si vas bien —verde— o muy bajo —rojo— contra la seña meta; y tus ejemplos guardados se pueden ver con su esqueleto, su fecha y sus distancias, y borrar si salieron mal.”

**24 · Limitaciones (0:25)**  
“Y lo digo claro: la conversación continua todavía no está terminada al cien por ciento: funciona por turnos, pero su reconocimiento en vivo sigue en validación con mano real. Lo que no afirmo: hay solo tres signantes de origen y splits aleatorios, así que falta validación con personas nuevas; las etiquetas no fueron verificadas por humanos y la cadena corre a unos 6 FPS.”

**25 · Conclusiones y entrega (0:20)**  
“Cerramos el hueco que los creadores dejaron abierto, del benchmark estático a una aplicación móvil de reconocimiento y reproducción en el teléfono, en el alcance implementado, con cada cifra trazable a un manifiesto o una captura. Entregables: APK V6.13, informe SAI, notebook ejecutado y código en GitHub: github.com/44JACK44-cmd/Lenguaje_Senas. El proyecto está en GitHub (github.com/44JACK44-cmd/Lenguaje_Senas): rutas reports\experiments\…, models\final\…, reports\V6_11\notebooks\…. Gracias; quedo atento a sus preguntas.”
