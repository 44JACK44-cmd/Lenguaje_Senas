from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

FIG = Path("reports/V6_11/figures")
TMP = Path(r"C:\Users\USER\AppData\Local\Temp\opencode")
OUT = Path("reports/V6_11/PRESENTACION_ASL_Jack_Aymara_Enciso.pptx")

NAVY = RGBColor(0x14, 0x32, 0x4F)
TEAL = RGBColor(0x12, 0xA5, 0x94)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x10, 0x20, 0x2E)
GREY = RGBColor(0x5B, 0x71, 0x86)
LIGHT = RGBColor(0xEA, 0xF1, 0xF6)
ORANGE = RGBColor(0xEF, 0x8F, 0x2D)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
slide_no = 0


def _rect(slide, x, y, w, h, fill, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(1.2)
    shp.shadow.inherit = False
    return shp


def _text(slide, x, y, w, h, text, size=16, bold=False, color=DARK, align=PP_ALIGN.LEFT, italic=False):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    p = tx.text_frame.paragraphs[0]
    p.alignment = align
    r = p.add_run(); r.text = text; r.font.size = Pt(size); r.bold = bold; r.italic = italic
    r.font.color.rgb = color; r.font.name = "Calibri"
    tx.text_frame.word_wrap = True
    return tx


def _oval(slide, x, y, d, fill):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill; shp.line.fill.background(); shp.shadow.inherit = False
    return shp


def header(slide, title, kicker=None):
    global slide_no
    slide_no += 1
    # Fondo agradable: lienzo claro + círculos decorativos semitransparentes
    _rect(slide, 0, 0, 13.333, 7.5, RGBColor(0xEE, 0xF3, 0xF8))
    _oval(slide, 11.3, -1.5, 3.1, RGBColor(0xCF, 0xE6, 0xDD))
    _oval(slide, 12.15, -0.75, 1.9, RGBColor(0xB9, 0xDC, 0xE4))
    _oval(slide, -0.9, 6.35, 2.1, RGBColor(0xDB, 0xE7, 0xF2))
    # Banda de título en píldora navy con acento teal
    bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(0.32), Inches(9.6), Inches(0.92))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background(); bar.shadow.inherit = False
    _rect(slide, 0.45, 1.24, 9.6, 0.07, TEAL)
    _oval(slide, 10.35, 0.42, 0.62, TEAL)
    tx = slide.shapes.add_textbox(Inches(0.75), Inches(0.42), Inches(9.1), Inches(0.5))
    p = tx.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title; r.font.size = Pt(26); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
    if kicker:
        tx2 = slide.shapes.add_textbox(Inches(0.77), Inches(0.92), Inches(9.1), Inches(0.3))
        p2 = tx2.text_frame.paragraphs[0]
        r2 = p2.add_run(); r2.text = kicker; r2.font.size = Pt(12); r2.font.color.rgb = RGBColor(0x9F, 0xE8, 0xDC); r2.font.name = "Calibri"
    _text(slide, 0.55, 7.08, 8.0, 0.3, "LSP Connect ASL-only  •  Jack Aymara Enciso  •  UNAMBA", size=11, color=GREY)
    _text(slide, 12.35, 7.08, 0.55, 0.3, str(slide_no), size=11, color=GREY, align=PP_ALIGN.RIGHT)


def bullets(slide, items, x=0.65, y=1.45, w=7.2, h=5.3, size=17, gap=10):
    """Cada punto se dibuja como tarjeta blanca redondeada con número/icono y barra de color."""
    accents = [NAVY, TEAL, ORANGE, TEAL, NAVY, ORANGE, TEAL, NAVY]
    icons = ["1", "2", "3", "4", "5", "6", "7", "8"]
    cy = y
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            bold, rest = item
            full = bold + rest
        else:
            full = item
        # alto estimado según longitud (dos líneas si es largo)
        lines = max(1, (len(full) // max(18, int(w * 9))) + 1)
        ch = 0.28 + lines * (size / 58.0) + 0.12
        accent = accents[i % len(accents)]
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(cy), Inches(w), Inches(ch))
        card.fill.solid(); card.fill.fore_color.rgb = WHITE
        card.line.color.rgb = RGBColor(0xD5, 0xDE, 0xE8); card.line.width = Pt(1.1)
        card.shadow.inherit = False
        _rect(slide, x, cy, 0.14, ch, accent)
        chip = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.22), Inches(cy + ch / 2 - 0.21), Inches(0.42), Inches(0.42))
        chip.fill.solid(); chip.fill.fore_color.rgb = accent; chip.line.fill.background(); chip.shadow.inherit = False
        ctf = chip.text_frame; ctf.word_wrap = False
        cp = ctf.paragraphs[0]; cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run(); cr.text = icons[i % len(icons)]; cr.font.size = Pt(13); cr.bold = True
        cr.font.color.rgb = WHITE; cr.font.name = "Calibri"
        tx = slide.shapes.add_textbox(Inches(x + 0.82), Inches(cy + 0.06), Inches(w - 1.0), Inches(ch - 0.1))
        tf = tx.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.line_spacing = 1.02
        if isinstance(item, tuple):
            r = p.add_run(); r.text = bold; r.bold = True; r.font.size = Pt(size); r.font.color.rgb = NAVY; r.font.name = "Calibri"
            r2 = p.add_run(); r2.text = rest; r2.font.size = Pt(size); r2.font.color.rgb = DARK; r2.font.name = "Calibri"
        else:
            r = p.add_run(); r.text = item; r.font.size = Pt(size); r.font.color.rgb = DARK; r.font.name = "Calibri"
        cy += ch + 0.16
    return None


def pic(slide, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def kpi(slide, x, y, w, big, label, color=NAVY):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.55))
    shp.fill.solid(); shp.fill.fore_color.rgb = color; shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = big; r.font.size = Pt(30); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = label; r2.font.size = Pt(12.5); r2.font.color.rgb = WHITE; r2.font.name = "Calibri"


def code_block(slide, x, y, w, h, lines):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor(0x0B, 0x14, 0x1C); shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = False
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = ln; r.font.size = Pt(13); r.font.name = "Consolas"; r.font.color.rgb = RGBColor(0x9F, 0xE8, 0xDC)
    return shp


# ============ 1 PORTADA ============
slide_no += 1
s = prs.slides.add_slide(BLANK)
_rect(s, 0, 0, 13.333, 7.5, NAVY)
_oval(s, 7.6, -1.6, 3.4, RGBColor(0x1B, 0x4F, 0x6E))
_oval(s, -1.2, 5.6, 2.6, RGBColor(0x0E, 0x5A, 0x4C))
_oval(s, 6.9, 5.9, 1.4, TEAL)
_rect(s, 0, 5.95, 13.333, 0.09, TEAL)
pic(s, TMP / "v67_home.png", 8.55, 0.55, h=6.3)
_text(s, 0.7, 0.65, 7.4, 0.5, "PROYECTO DE INVESTIGACIÓN APLICADA", size=15, bold=True, color=TEAL)
tx = s.shapes.add_textbox(Inches(0.7), Inches(1.25), Inches(7.6), Inches(2.6))
tf = tx.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Reconocimiento y producción bidireccional de lengua de señas americana (ASL) en Android"
r.font.size = Pt(36); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
_text(s, 0.7, 3.75, 7.4, 0.9, "Fusión de modelos estático y dinámico sobre SignAlphaSet + ASL_dynamic", size=19, color=RGBColor(0xC7, 0xD5, 0xE4))
_text(s, 0.7, 4.95, 7.4, 1.1, "Jack Aymara Enciso\nUniversidad Nacional Micaela Bastidas de Apurímac · Perú", size=17, color=WHITE)
_text(s, 0.7, 6.35, 7.4, 0.6, "Informe completo (formato SAI/IJACSA)  •  APK V6.11  •  Código en GitHub: 44JACK44-cmd/Lenguaje_Senas", size=13, color=RGBColor(0x9F, 0xB6, 0xCC))

# ============ 2 RESUMEN EJECUTIVO ============
s = prs.slides.add_slide(BLANK); header(s, "Resumen ejecutivo", "Lo que se construyó y se verificó hasta hoy")
kpi(s, 0.65, 1.5, 2.95, "0,9992", "F1 test CNN estática (ajustado)", NAVY)
kpi(s, 3.85, 1.5, 2.95, "0,9895", "F1 loose-sim (recorte holgado)", TEAL)
kpi(s, 7.05, 1.5, 2.95, "0,9667", "F1 test TCN dinámica (n=62)", ORANGE)
kpi(s, 10.25, 1.5, 2.95, "0,15 %", "similitud externa (check local)", NAVY)
bullets(s, [
    ("App Android ASL-only (V6.11): ", "reconocer, conversar, producir señas y practicar con semáforo."),
    ("Solo 2 datasets: ", "SignAlphaSet (imágenes) + ASL_dynamic (vídeos), auditados y reproducidos."),
    ("Aporte central: ", "el modelo dinámico que los creadores dejaron como trabajo futuro, fusionado con el estático."),
    ("Evidencia: ", "notebook ejecutado, capturas en teléfono real (caso C/F) y diagnóstico en vivo."),
], y=3.5, w=12.0, size=18)

# ============ 3 PROBLEMA / OBJETIVOS ============
s = prs.slides.add_slide(BLANK); header(s, "Problema, pregunta y objetivos", "IMRDC · Introducción")
bullets(s, [
    ("Problema: ", "no existía modelo secuencial entrenado sobre la modalidad dinámica ni app móvil bidireccional con fusión verificada."),
    ("En campo: ", "la imagen confunde la C con F en mano real; el dinámico acierta pero quedaba relegado."),
    ("Pregunta: ", "¿puede la fusión estático+dinámico superar en uso real al mejor modelo individual?"),
    ("Hipótesis: ", "el dinámico (landmarks) es más robusto a fondo/luz/distancia que la imagen."),
])
pic(s, FIG / "fig5_linea_tiempo.png", 8.35, 1.35, w=4.3)
_text(s, 8.35, 6.55, 4.3, 0.4, "OE1 auditar · OE2 entrenar · OE3 fusionar · OE4 producir · OE5 personalizar", size=12, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 4 DATASET A ============
s = prs.slides.add_slide(BLANK); header(s, "Dataset A — SignAlphaSet (imágenes estáticas)", "Finalidad: clasificar la postura de la mano en un instante")
bullets(s, [
    ("Origen: ", "Garg, Kasar, Kashyap et al. — Mendeley Data 2025 (DOI 10.17632/8fmvr9m98w, CC BY 4.0) + Data in Brief 61:111703."),
    ("Volumen: ", "26.000 imágenes, 1.000 por letra (750 mano derecha + 250 izquierda)."),
    ("Captura: ", "iPhone 15 Pro Max, fondo negro, 3 participantes (18–50 años), ángulos e iluminación variados."),
    ("Uso en la app: ", "CNN robusta 32×32 + 26 imágenes de respaldo del deletreo."),
], w=6.6)
pic(s, FIG / "fig4_mapa_procedencia.png", 7.6, 1.4, w=5.1)
pic(s, FIG / "fig_dataset_samples.png", 0.65, 4.55, w=12.0)

# ============ 5 DATASET B ============
s = prs.slides.add_slide(BLANK); header(s, "Dataset B — ASL_dynamic (vídeos)", "Finalidad: reconocer la seña como secuencia y producir movimiento real")
bullets(s, [
    ("Contenido: ", "300 vídeos (~2–3 s, 30 fps) en 31 carpetas: 26 letras + HELLO, THANK YOU, SORRY, YES, NO (10 por gesto)."),
    ("Auditoría propia: ", "deduplicación SHA-256 → 297 clips únicos; frames extraídos por clip (la S viene en .avi)."),
    ("Uso en la app: ", "TCN sobre landmarks bodyrel90 + 31 clips MP4 recodificados para Español→Señas."),
    ("Categorías: ", "modalidad dinámica (secuencias temporales), a diferencia de la postura estática del Dataset A."),
], w=6.6)
pic(s, FIG / "fig_es_clips.png", 7.5, 1.6, w=5.2)
_text(s, 7.5, 5.1, 5.2, 0.9, "Frames reales recodificados: hola→HELLO · letra C · gracias→THANKYOU (los mismos MP4 que reproduce la app).", size=13, italic=True, color=GREY)

# ============ 6 HASTA DÓNDE LLEGARON ============
s = prs.slides.add_slide(BLANK); header(s, "Hasta dónde llegaron los creadores…", "Benchmarks publicados sobre el Dataset A [Garg et al. 2025]")
bullets(s, [
    ("MobileNetV2: ", "99,60 % precisión post-entrenamiento · CV 98,8 ± 0,5 %."),
    ("EfficientNetV2: ", "96,88 % · CV 95,2 ± 0,8 %."),
    ("LSTM: ", "88,56 % · CV 96,4 ± 0,6 %."),
    ("Grad-CAM: ", "el modelo mira la mano (dedos/palma), no el fondo."),
    ("Protocolo cuidado: ", "3 participantes, fondo negro, aumentación documentada, metadatos de landmarks."),
], w=6.9)
pic(s, FIG / "fig3_resultados.png", 7.75, 1.5, w=5.0)

# ============ 7 Y DÓNDE SE QUEDARON ============
s = prs.slides.add_slide(BLANK); header(s, "…y dónde se quedaron", "El hueco que esta investigación ocupó")
bullets(s, [
    ("Sin modelo dinámico: ", "el modelado secuencial LSTM/RNN quedó declarado como trabajo futuro."),
    ("Sin app móvil: ", "no publican aplicación, fusión de modalidades ni producción texto→seña."),
    ("Sin validación en mano real diversa: ", "solo 3 participantes y fondo controlado; el riesgo C/F en campo quedó sin tratar."),
    ("Nuestro punto de partida: ", "completar justo eso, con selección por validación y test único."),
], w=11.9, size=19)

# ============ 8 NUESTRO APORTE ============
s = prs.slides.add_slide(BLANK); header(s, "Nuestro aporte", "Lo que no existía y se construyó aquí")
bullets(s, [
    ("1 · Modelo dinámico entrenado: ", "TCN sobre bodyrel90 (el “trabajo futuro” de los creadores), test F1 0,9667."),
    ("2 · Robustez al encuadre: ", "CNN reentrenada con jitter de recorte/fondo — loose-sim 0,9895 frente a 0,4747 del incumbente."),
    ("3 · Fusión verificada: ", "manda el dinámico (≥0,30), corrige en vivo y muestra ambos porcentajes (caso C/F en teléfono)."),
    ("4 · Bidireccionalidad: ", "31 clips reales de producción + modelo personal DTW en el dispositivo, offline."),
    ("5 · Trazabilidad: ", "manifiestos, hashes, notebook ejecutado e informe completo."),
], w=12.0, size=18)

# ============ 9 FLUJO DE TRABAJO ============
s = prs.slides.add_slide(BLANK); header(s, "Flujo de trabajo (sin inventar pasos)", "Cada etapa termina en un artefacto verificable")
bullets(s, [
    ("1 Buscar: ", "DOI en Mendeley → ficha registrada."),
    ("2 Limpiar: ", "conteos + SHA-256 → 297 únicos."),
    ("3 Preprocesar: ", "cachés 96px (A) y bodyrel90 (B)."),
    ("4 Entrenar: ", "selección solo por validación."),
    ("5 Test único → 6 ONNX: ", "exportar y verificar contrato/hash."),
    ("7 Integrar: ", "fusión en la app + clips."),
    ("8 Probar: ", "emulador + teléfono real."),
], w=6.4, size=16)
pic(s, FIG / "fig1_pipeline.png", 7.6, 1.25, h=5.5)

# ============ 10 PIPELINE TÉCNICO ============
s = prs.slides.add_slide(BLANK); header(s, "Pipeline técnico por modalidad", "Lo que entra, lo que se transforma y lo que sale")
bullets(s, [
    ("A · Imagen: ", "recorte cuadrado de la mano desde landmarks → gris 32×32 → /255 → CNN → letra."),
    ("B · Secuencia: ", "MediaPipe Holistic → 90 dims relativas a hombros → remuestreo a 32 pasos → TCN → gesto."),
    ("Escalador: ", "ajustado solo con train (sin fuga de test)."),
    ("Segmentación: ", "energía de movimiento; spans acotados y limpios de frames sin mano."),
    ("En el teléfono: ", "MediaPipe ~119–153 ms/frame; cadena completa a ~5–6 FPS."),
], w=12.0, size=18)

# ============ 11 ARQUITECTURAS ============
s = prs.slides.add_slide(BLANK); header(s, "Arquitecturas utilizadas", "Dos modelos embarcados, dos modalidades")
pic(s, FIG / "fig2_arquitecturas.png", 1.4, 1.35, w=10.5)
_text(s, 1.4, 6.55, 10.5, 0.5, "CNN robusta: 623.898 parámetros  ·  TCN temporal: 90.592 parámetros  ·  MediaPipe Holistic aporta los landmarks.", size=14, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 12 MATERIALES ============
s = prs.slides.add_slide(BLANK); header(s, "Materiales, equipos y software", "Un icono por material")
pic(s, FIG / "fig_materiales.png", 2.2, 1.3, w=8.9)
bullets(s, ["Xiaomi 24117RN76L + emulador Android 34 · PyTorch CPU · Kotlin/Compose/CameraX · MediaPipe + ONNX · FFmpeg (clips)."], y=6.15, w=12.0, size=15)

# ============ 13 ENTRENAMIENTO ============
s = prs.slides.add_slide(BLANK); header(s, "Entrenamiento reproducible (en clase)", "Los comandos exactos registrados — semilla y splits fijos")
code_block(s, 0.65, 1.5, 12.0, 3.1, [
    "# 1) CNN estatica robusta (Dataset A) — 20 epocas, batch 128, lr 0.002, ~12 min CPU",
    "python reports\\experiments\\M19_MASTER_TRAINING\\training\\train_asl_robust_m19.py",
    "",
    "# 2) TCN dinamica (Dataset B) — 60 epocas estandar, segundos (297 clips)",
    "python reports\\experiments\\M18_MASTER\\training\\train_isolated_m18.py \\",
    "  --dataset asl_dynamic --arch tcn --profile standard --seed 4242 --exp m18_asl_dynamic_tcn",
    "",
    "# 3) Evaluacion ejecutable (curvas, confusiones, Grad-CAM) — ~1 min",
    "python -m papermill reports\\V6_11\\notebooks\\evaluate_models_reproducible.ipynb \\",
    "  reports\\V6_11\\notebooks\\evaluate_models_reproducible_executed.ipynb --kernel python3",
])
bullets(s, [
    ("Selección: ", "solo validación (macro-F1) · test una sola vez por familia."),
    ("Salidas: ", "checkpoint_best.pt + metrics.json por experimento; ONNX final embarcado con SHA-256."),
], y=4.95, w=12.0, size=16)

# ============ 14 RESULTADOS PROPIOS ============
s = prs.slides.add_slide(BLANK); header(s, "Resultados de nuestros modelos finales", "Tablas reales de los manifiestos M18/M19")
kpi(s, 0.65, 1.45, 3.9, "0,9992", "CNN test F1 (ajustado)", NAVY)
kpi(s, 4.75, 1.45, 3.9, "0,9895", "CNN loose-sim F1", TEAL)
kpi(s, 8.85, 1.45, 3.9, "0,9667", "TCN test F1 (n=62)", ORANGE)
bullets(s, [
    ("Splits: ", "estático 18.200/3.900/3.900 (70/15/15) · dinámico 206/29/62 estratificado."),
    ("Mejor época: ", "CNN 7 · TCN 12."),
    ("Lectura honesta: ", "techos de laboratorio sobre splits aleatorios — no prueban generalización a personas nuevas."),
], y=3.45, w=7.4, size=16)
pic(s, FIG / "fig3_resultados.png", 8.35, 3.3, w=4.35)

# ============ 15 CURVAS ============
s = prs.slides.add_slide(BLANK); header(s, "Notebook ejecutado: curvas de entrenamiento", "Historiales reales M19 (robusta) y M18 (dinámica)")
pic(s, FIG / "fig6_training_curves.png", 1.1, 1.45, w=11.1)
bullets(s, ["Las curvas salen del notebook `evaluate_models_executed.ipynb` (papermill, 0 errores): la CNN converge en la época 7 y la TCN en la 12."], y=5.9, w=12.0, size=15)

# ============ 16 CONFUSIONES / PRECISIÓN ============
s = prs.slides.add_slide(BLANK); header(s, "Mapas de precisión: confusiones y por clase", "Diagonal dominante en ambos modelos")
pic(s, FIG / "fig7_confusion_static.png", 0.5, 1.45, w=6.1)
pic(s, FIG / "fig9_confusion_dynamic.png", 6.85, 1.45, w=6.0)
_text(s, 0.5, 6.45, 12.3, 0.5, "Estático: solo 3 errores en 3.900 (tight). Dinámico: precisión por clase visible en el panel derecho.", size=14, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 17 GRADCAM / FALLOS ============
s = prs.slides.add_slide(BLANK); header(s, "Mapas de calor y casos límite", "Grad-CAM + muestras de menor confianza")
pic(s, FIG / "fig8_gradcam.png", 0.6, 1.5, w=6.1)
pic(s, FIG / "fig10_failures_static.png", 6.85, 1.45, w=6.0)
_text(s, 0.6, 6.3, 12.2, 0.6, "El calor se concentra en la mano (dedos/palma) en A, C y F; los casos límite son donde la fusión con el dinámico evita el error.", size=14, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 18 FUSIÓN ============
s = prs.slides.add_slide(BLANK); header(s, "Fusión: el dinámico manda (con evidencia)", "Regla verificada en mano real, caso C/F")
pic(s, FIG / "fig_fusion.png", 0.7, 1.3, h=5.45)
pic(s, TMP / "v63_sign.png", 7.4, 1.3, h=5.45)
_text(s, 7.4, 6.85, 5.2, 0.35, "C confirmada 87 % en el teléfono (ASL-dyn 87 %)", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 19 APP: VENTANAS ============
s = prs.slides.add_slide(BLANK); header(s, "La aplicación: todas las ventanas", "Iconos en cada botón principal (V6.11)")
pic(s, TMP / "v67_home.png", 0.85, 1.35, h=5.35)
pic(s, TMP / "v51_home.png", 4.55, 1.35, h=5.35)
pic(s, FIG / "fig_es_clips.png", 8.35, 1.9, w=4.35)
_text(s, 0.85, 6.85, 3.8, 0.35, "Inicio", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
_text(s, 4.55, 6.85, 3.8, 0.35, "Conversación", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
_text(s, 8.35, 5.15, 4.35, 0.4, "Producción por clips", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 20 PRÁCTICA ============
s = prs.slides.add_slide(BLANK); header(s, "Práctica: semáforo en vivo y ejemplos guardados", "Precisión contra tu propia ejecución")
# cajas semáforo (esquema de la UI real, no captura)
sem_items = [
    (RGBColor(0x00, 0xC8, 0x53), "✓ CORRECTO — C (87 %)"),
    (RGBColor(0xC6, 0x28, 0x28), "✗ Muy bajo — predicción: F (42 %) · meta: C"),
    (RGBColor(0x60, 0x7D, 0x8B), "● Esperando tu seña — meta: A"),
]
for k, (color, txt) in enumerate(sem_items):
    y0 = 1.55 + k * 0.95
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(y0), Inches(5.4), Inches(0.75))
    shp.fill.solid(); shp.fill.fore_color.rgb = color; shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = txt; r.font.size = Pt(17); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
bullets(s, [
    ("En vivo: ", "verde si coincide con la meta (≥30 %), rojo si hay mano y la predicción no alcanza."),
    ("Tus ejemplos: ", "esqueleto reproducible, fecha, distancia a tu centroide y a la referencia."),
    ("Borrar: ", "botón Eliminar ejemplo con confirmación; tu modelo personal se reconstruye sin ese ejemplo."),
], x=6.7, y=1.6, w=6.0, size=16)

# ============ 21 LIMITACIONES / PENDIENTE ============
s = prs.slides.add_slide(BLANK); header(s, "Limitaciones y trabajo pendiente", "Lo que este trabajo no afirma")
bullets(s, [
    ("Sin validación por persona: ", "solo 3 signantes de origen y splits aleatorios → sin prueba de generalización."),
    ("Dominio controlado: ", "fondo negro en origen frente a hogares reales con sombras y distancias variables."),
    ("Vocabulario cerrado: ", "26 letras + 5 gestos; sin frases ni gramática (producción por clips/deletreo)."),
    ("Latencia: ", "~5–6 FPS en el teléfono; gestos muy rápidos pierden frames."),
    ("Pendiente: ", "validación con signantes nuevos, build release firmada y más signantes en la captura."),
], w=12.0, size=17)

# ============ 22 CIERRE ============
s = prs.slides.add_slide(BLANK)
_rect(s, 0, 0, 13.333, 7.5, NAVY)
_rect(s, 0, 5.95, 13.333, 0.09, TEAL)
_text(s, 0.7, 0.7, 11.9, 0.6, "Conclusiones y entrega", size=30, bold=True, color=WHITE)
bullets(s, [
    "Se completó el trabajo futuro de los creadores: modelo dinámico + app bidireccional verificada.",
    "Cada cifra proviene de un manifiesto, un registro en vivo o una captura — sin inflar métricas.",
    "APK V6.11 (SHA-256 2878C0BC…) · Informe SAI en DOCX/PDF · Notebook ejecutado y reproducible.",
    "Código y APK en GitHub: github.com/44JACK44-cmd/Lenguaje_Senas",
], x=0.7, y=1.7, w=11.9, size=19, gap=14)
for p in s.shapes[-1].text_frame.paragraphs:
    for r in p.runs:
        r.font.color.rgb = WHITE
_text(s, 0.7, 5.6, 11.9, 0.8, "Gracias  •  ¿Preguntas?", size=26, bold=True, color=TEAL)

def add_motion(prs):
    """Transiciones de diapositiva + entradas fade escalonadas (animación nativa de PowerPoint)."""
    from lxml import etree
    from pptx.oxml.ns import nsdecls, qn

    trans_kinds = ['<p:fade thruBlk="1"/>', '<p:push dir="l"/>', '<p:cover dir="l"/>', '<p:dissolve/>']
    for idx, slide in enumerate(prs.slides):
        sld = slide._element
        cSld = sld.find(qn("p:cSld"))
        trans_el = etree.fromstring(
            f'<p:transition {nsdecls("p")} spd="med">{trans_kinds[idx % len(trans_kinds)]}</p:transition>')
        cSld.addnext(trans_el)

        shapes = list(slide.shapes)
        targets = shapes[4:] if len(shapes) > 6 else shapes
        nid = 3
        effects = []
        for k, shp in enumerate(targets):
            spid = shp.shape_id
            delay = k * 160
            effects.append(
                f'<p:par><p:cTn id="{nid}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/></p:stCondLst>'
                f'<p:childTnLst><p:par><p:cTn id="{nid+1}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
                f'<p:childTnLst><p:par><p:cTn id="{nid+2}" presetClass="entr" presetId="1" presetSubtype="0" '
                f'fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{nid+3}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{nid+4}" dur="550"/>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>'
                f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
            )
            nid += 6
        timing_xml = (
            f'<p:timing {nsdecls("p")}><p:tnLst><p:par>'
            f'<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            f'<p:par><p:cTn id="{nid}" fill="hold"><p:stCondLst>'
            f'<p:cond delay="indefinite" evt="onClick"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:stCondLst>'
            f'<p:childTnLst>{"".join(effects)}</p:childTnLst></p:cTn></p:par>'
            f'</p:childTnLst></p:cTn>'
            f'<p:prevCondLst><p:cond delay="0" evt="onPrev"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            f'<p:nextCondLst><p:cond delay="0" evt="onNext"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            f'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
        )
        timing_el = etree.fromstring(timing_xml)
        # El timing lo agrega PowerPoint por COM (XML valido garantizado); aqui solo van transiciones.
        _ = timing_el


add_motion(prs)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print("OK", OUT, OUT.stat().st_size // 1024, "KB | slides:", len(prs.slides._sldIdLst))
