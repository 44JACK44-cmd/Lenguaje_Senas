from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

FIG = Path("reports/V6_11/figures")
TMP = Path(r"C:\Users\USER\AppData\Local\Temp\opencode")
OUT = Path("reports/V6_11/PRESENTACION_ASL_Jack_Aymara_Enciso.pptx")

NAVY = RGBColor(0x2A, 0x1A, 0x5E)
TEAL = RGBColor(0x00, 0xB8, 0xA9)
ORANGE = RGBColor(0xFF, 0x8A, 0x3D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x10, 0x20, 0x2E)
GREY = RGBColor(0x5B, 0x71, 0x86)
BG = RGBColor(0xF4, 0xF1, 0xFF)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD5, 0xDE, 0xE8)
GREEN = RGBColor(0x00, 0xC8, 0x53)
RED = RGBColor(0xC6, 0x28, 0x28)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
_no = 0


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(1.1)
    shp.shadow.inherit = False
    return shp


def oval(slide, x, y, d, fill):
    return rect(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)


def text(slide, x, y, w, h, txt, size=16, bold=False, color=DARK, align=PP_ALIGN.LEFT, italic=False):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    p = tx.text_frame.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = txt; r.font.size = Pt(size); r.bold = bold; r.italic = italic
    r.font.color.rgb = color; r.font.name = "Calibri"
    tx.text_frame.word_wrap = True
    return tx


def base_slide(title, kicker=None):
    global _no
    _no += 1
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, 13.333, 7.5, BG)
    oval(s, 11.55, -1.35, 2.9, RGBColor(0xDD, 0xC8, 0xFF))
    oval(s, 12.35, -0.6, 1.75, RGBColor(0xA5, 0xE8, 0xE0))
    oval(s, -0.85, 6.5, 1.9, RGBColor(0xFF, 0xD9, 0xC2))
    oval(s, 10.55, 1.15, 0.85, RGBColor(0xFF, 0x8A, 0x3D))
    text(s, 0.62, 0.38, 10.5, 0.35, (kicker or "").upper(), size=12, bold=True, color=TEAL)
    text(s, 0.6, 0.72, 11.6, 0.75, title, size=29, bold=True, color=NAVY)
    rect(s, 0.62, 1.42, 1.35, 0.08, TEAL)
    rect(s, 0, 7.18, 13.333, 0.32, NAVY)
    text(s, 0.55, 7.24, 9.5, 0.25, "LSP Connect ASL-only  •  Jack Aymara Enciso  •  UNAMBA", size=10, color=WHITE)
    text(s, 12.35, 7.24, 0.55, 0.25, str(_no), size=10, color=WHITE, align=PP_ALIGN.RIGHT)
    return s


def card(slide, x, y, w, h, accent=TEAL):
    sh = rect(slide, x + 0.07, y + 0.07, w, h, RGBColor(0xD9, 0xE4, 0xEE), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    shp = rect(slide, x, y, w, h, CARD, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(slide, x, y, 0.14, h, accent)
    return shp


def chip(slide, x, y, label, accent):
    c = oval(slide, x, y, 0.44, accent)
    tf = c.text_frame; tf.word_wrap = False
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label; r.font.size = Pt(14); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
    return c


def cards(slide, items, x=0.65, y=1.75, w=7.3, size=16.5):
    """items: lista de (titulo_bold, resto) o strings. Una tarjeta por item."""
    accents = [NAVY, TEAL, ORANGE, TEAL, NAVY, ORANGE, TEAL, NAVY]
    cy = y
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            bold, rest = item
            full = bold + rest
        else:
            bold, rest, full = "", item, item
        lines = max(1, (len(full) // max(16, int(w * 8.5))) + 1)
        ch = 0.62 + lines * 0.30
        accent = accents[i % len(accents)]
        card(slide, x, cy, w, ch, accent)
        chip(slide, x + 0.22, cy + ch / 2 - 0.22, str(i + 1), accent)
        tx = slide.shapes.add_textbox(Inches(x + 0.85), Inches(cy + 0.07), Inches(w - 1.05), Inches(ch - 0.1))
        tf = tx.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.line_spacing = 1.02
        if bold:
            r = p.add_run(); r.text = bold; r.bold = True; r.font.size = Pt(size); r.font.color.rgb = NAVY; r.font.name = "Calibri"
        r = p.add_run(); r.text = rest; r.font.size = Pt(size); r.font.color.rgb = DARK; r.font.name = "Calibri"
        cy += ch + 0.18
    return cy


def pic(slide, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def kpi(slide, x, y, w, big, label, color=NAVY):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.5))
    shp.fill.solid(); shp.fill.fore_color.rgb = color; shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = big; r.font.size = Pt(32); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = label; r2.font.size = Pt(13); r2.font.color.rgb = WHITE; r2.font.name = "Calibri"


def code_block(slide, x, y, w, h, lines):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor(0x0B, 0x14, 0x1C); shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = False
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = ln; r.font.size = Pt(13); r.font.name = "Consolas"; r.font.color.rgb = RGBColor(0x9F, 0xE8, 0xDC)
    return shp


def divider(num, title, sub):
    global _no
    _no += 1
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, 13.333, 7.5, NAVY)
    oval(s, 10.6, -1.2, 3.6, RGBColor(0x1B, 0x4F, 0x6E))
    oval(s, -1.0, 5.9, 2.6, RGBColor(0x0E, 0x5A, 0x4C))
    text(s, 0.8, 2.55, 3.0, 1.2, num, size=54, bold=True, color=TEAL)
    text(s, 0.85, 3.85, 11.0, 1.0, title, size=38, bold=True, color=WHITE)
    text(s, 0.87, 4.75, 11.0, 0.6, sub, size=17, color=RGBColor(0xC7, 0xD5, 0xE4))
    rect(s, 0, 7.18, 13.333, 0.32, TEAL)
    return s


# ================= 1 PORTADA =================
_no += 1
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.333, 7.5, NAVY)
oval(s, 7.4, -1.7, 3.6, RGBColor(0x4C, 0x2E, 0x8F))
oval(s, -1.2, 5.5, 2.7, RGBColor(0x0B, 0x7C, 0x6E))
oval(s, 6.55, 5.7, 1.15, ORANGE)
oval(s, 6.8, 5.8, 1.5, TEAL)
rect(s, 0, 5.95, 13.333, 0.09, TEAL)
pic(s, TMP / "v67_home.png", 8.7, 0.55, h=6.35)
text(s, 0.7, 0.6, 7.4, 0.4, "PROYECTO DE INVESTIGACIÓN APLICADA", size=15, bold=True, color=TEAL)
tx = s.shapes.add_textbox(Inches(0.7), Inches(1.15), Inches(7.6), Inches(2.4))
tf = tx.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Reconocimiento de ASL y reproducción de señas en Android"
r.font.size = Pt(35); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
text(s, 0.7, 3.6, 7.4, 0.9, "Fusión de modelos estático y dinámico\nsobre SignAlphaSet + ASL_dynamic", size=19, color=RGBColor(0xC7, 0xD5, 0xE4))
text(s, 0.7, 4.95, 7.4, 1.1, "Jack Aymara Enciso\nUniversidad Nacional Micaela Bastidas de Apurímac · Perú", size=17, color=WHITE)
text(s, 0.7, 6.3, 7.4, 0.6, "Informe completo (formato SAI/IJACSA)  •  APK V6.13  •  GitHub: 44JACK44-cmd/Lenguaje_Senas", size=12.5, color=RGBColor(0x9F, 0xB6, 0xCC))

# ================= 2 RUTA =================
s = base_slide("Lo que verás en 5 minutos", "Ruta de la presentación")
steps = [
    ("01", "El problema", "La C se leía como F\n(algo no cuadraba)"),
    ("02", "Los datos", "Cómo nacieron\nSignAlphaSet y ASL_dynamic"),
    ("03", "Los modelos", "CNN de imagen + TCN\nde movimiento"),
    ("04", "La aplicación", "Reconocer · conversar\nproducir · practicar"),
    ("05", "Resultados", "Métricas reales +\npruebas en teléfono"),
]
for i, (num, t1, t2) in enumerate(steps):
    x = 0.65 + i * 2.55
    card(s, x, 2.2, 2.3, 2.5, TEAL if i % 2 == 0 else ORANGE)
    text(s, x + 0.25, 2.5, 1.9, 0.6, num, size=30, bold=True, color=TEAL if i % 2 == 0 else ORANGE)
    text(s, x + 0.25, 3.25, 1.9, 0.55, t1, size=19, bold=True, color=NAVY)
    text(s, x + 0.25, 3.85, 1.9, 0.8, t2, size=13.5, color=GREY)
    if i < 4:
        text(s, x + 2.28, 3.2, 0.3, 0.4, "›", size=26, bold=True, color=GREY, align=PP_ALIGN.CENTER)
text(s, 0.65, 5.35, 12.0, 0.9, "Una sola idea guía todo:  la imagen dice qué postura hay; el movimiento dice si es verdad.", size=19, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# ================= 3 PROBLEMA =================
s = base_slide("El problema: la C salía como F", "El caso real que motivó la fusión")
card(s, 0.65, 1.9, 3.85, 3.5, RED)
text(s, 1.0, 2.2, 3.2, 0.5, "MODELO DE IMAGEN", size=15, bold=True, color=RED)
text(s, 1.0, 2.75, 3.2, 1.1, "«F»", size=64, bold=True, color=DARK, align=PP_ALIGN.CENTER)
text(s, 1.0, 4.15, 3.2, 0.9, "Mira una foto.\nConfunde la C sostenida\ncon una F.", size=15, color=GREY, align=PP_ALIGN.CENTER)
card(s, 4.85, 1.9, 3.85, 3.5, TEAL)
text(s, 5.2, 2.2, 3.2, 0.5, "MODELO DINÁMICO", size=15, bold=True, color=TEAL)
text(s, 5.2, 2.75, 3.2, 1.1, "«C» 87 %", size=54, bold=True, color=DARK, align=PP_ALIGN.CENTER)
text(s, 5.2, 4.15, 3.2, 0.9, "Mira el movimiento\npor landmarks.\nAcertó en tu mano.", size=15, color=GREY, align=PP_ALIGN.CENTER)
card(s, 9.05, 1.9, 3.65, 3.5, NAVY)
text(s, 9.4, 2.2, 3.0, 0.5, "¿Y SI…?", size=15, bold=True, color=NAVY)
text(s, 9.4, 2.85, 3.0, 1.6, "¿Y si manda el dinámico\ncuando discrepan\ncon ≥ 30 %?", size=20, bold=True, color=DARK, align=PP_ALIGN.CENTER)
text(s, 0.65, 5.85, 12.05, 0.9, "Pregunta de investigación: ¿puede esa fusión superar en uso real al mejor modelo individual?",
     size=19, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# ================= 4 OBJETIVOS =================
s = base_slide("Cinco objetivos, cinco entregables", "Qué me propuse")
objs = [
    ("OE1 · Auditar", "conteos, duplicados SHA-256,\nlicencias y procedencia"),
    ("OE2 · Entrenar", "CNN robusta + TCN dinámica,\nselección por validación"),
    ("OE3 · Fusionar", "regla visible en la burbuja,\nverificada en teléfono"),
    ("OE4 · Producir", "español→señas con clips\nreales recodificados"),
    ("OE5 · Personalizar", "tu modelo DTW guardado\nen el teléfono, sin subir datos"),
]
for i, (t1, t2) in enumerate(objs):
    x = 0.6 + i * 2.56
    card(s, x, 2.1, 2.32, 3.6, [NAVY, TEAL, ORANGE, TEAL, NAVY][i])
    chip(s, x + 0.85, 2.55, str(i + 1), [NAVY, TEAL, ORANGE, TEAL, NAVY][i])
    text(s, x + 0.2, 3.35, 1.95, 0.7, t1, size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, 4.25, 1.95, 1.2, t2, size=13.5, color=GREY, align=PP_ALIGN.CENTER)
text(s, 0.65, 6.15, 12.0, 0.5, "Hipótesis: el dinámico (landmarks) es más robusto que la imagen ante fondo, luz y distancia variables.",
     size=16, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ================= 5 DIVIDER DATOS =================
divider("01", "Los datos: dos modalidades, una publicación", "SignAlphaSet (imágenes) + ASL_dynamic (vídeos) — Garg et al., 2025")

# ================= 6 DATASET A =================
s = base_slide("Dataset A: la foto de la mano", "SignAlphaSet · imágenes estáticas · CC BY 4.0")
cards(s, [
    ("Origen: ", "Mendeley Data 2025 (Bharati Vidyapeeth, Pune) + artículo en Data in Brief."),
    ("Volumen: ", "26.000 imágenes — 1.000 por letra (750 derecha + 250 izquierda)."),
    ("Captura: ", "iPhone 15 Pro Max, fondo negro, 3 participantes de 18–50 años."),
    ("Resolución: ", "1080×1920 originales → 32×32 gris al entrenar."),
    ("En la app: ", "CNN de imagen + 26 imágenes de respaldo del deletreo."),
], w=6.5, size=16)
pic(s, FIG / "fig4_mapa_procedencia.png", 7.55, 1.65, w=5.15)
text(s, 7.55, 5.6, 5.15, 0.7, "Lectura: mapa de procedencia de las dos modalidades; a la derecha, una foto por letra del Dataset A.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ================= 7 DATASET B =================
s = base_slide("Dataset B: el movimiento de la mano", "ASL_dynamic · vídeos · misma captura que A")
cards(s, [
    ("Contenido: ", "300 vídeos (~2–3 s, 30 fps) — 31 gestos × 10."),
    ("Limpieza propia: ", "deduplicación SHA-256 → 297 clips únicos."),
    ("En la app: ", "TCN por landmarks + 31 clips MP4 para producir señas."),
    ("Fotogramas: ", "mediana 94,8 por clip · detección de manos 94,1 % media (notebook)."),
    ("Categoría: ", "secuencia temporal (32 pasos), no foto."),
], w=6.5, size=16)
pic(s, FIG / "fig_dataset_samples.png", 7.45, 1.7, w=5.3)
text(s, 7.45, 5.55, 5.3, 0.8, "Lectura: arriba una imagen por letra (A); abajo frames del clip C1 (B) — se ve el movimiento real.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ================= 8 CREADORES =================
s = base_slide("Hasta dónde llegaron los creadores", "Benchmarks publicados (solo imágenes)")
kpi(s, 0.65, 1.65, 3.9, "99,60 %", "MobileNetV2 post-entrenamiento", NAVY)
kpi(s, 4.75, 1.65, 3.9, "96,88 %", "EfficientNetV2", TEAL)
kpi(s, 8.85, 1.65, 3.9, "88,56 %", "LSTM (solo imágenes)", ORANGE)
cards(s, [
    ("CV 5-fold: ", "98,8 ± 0,5 % · 95,2 ± 0,8 % · 96,4 ± 0,6 %."),
    ("Grad-CAM: ", "el modelo mira la mano, no el fondo."),
    ("Calidad: ", "metadatos y protocolo documentados en el artículo."),
    ("El dinámico: ", "los autores lo dejaron como futuro — nuestro TCN lo completa."),
], y=3.6, w=12.0, size=17)

# ================= 9 DONDE SE QUEDARON =================
s = base_slide("Y dejaron el dinámico como futuro", "Ahí entra nuestro aporte")
pic(s, FIG / "fig5_linea_tiempo.png", 8.15, 1.55, h=5.3)
text(s, 0.65, 6.45, 6.5, 0.45, "Lectura: línea de tiempo: datos y benchmarks estáticos en 2025; el modelado dinámico queda como futuro.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
cards(s, [
    ("Declarado por ellos: ", "«el modelado secuencial LSTM/RNN será trabajo futuro»."),
    ("Sin app: ", "no hay móvil, ni fusión, ni producción texto→seña."),
    ("Sin campo real: ", "nada probado con manos fuera del fondo negro controlado."),
    ("Nuestro hueco a ocupar: ", "exactamente ese — dinámico + fusión + app."),
], w=7.1, size=16)

# ================= 10 APORTE =================
s = base_slide("Nuestro aporte, en cuatro ideas", "Lo que no existía y se construyó aquí")
cards(s, [
    ("1 · Dinámico entrenado: ", "TCN temporal con test F1 0,9667 — el futuro que ellos dejaron escrito."),
    ("2 · Estático robusto: ", "0,9895 con recorte holgado, frente al colapso 0,4747 del modelo previo."),
    ("3 · Fusión honesta: ", "manda el dinámico (≥30 %), corrige en vivo y muestra ambos porcentajes."),
    ("4 · Reconocer y reproducir (alcance implementado): ", "reconocer + conversar por turnos + reproducir clips/deletreo + practicar; la conversación continua aún no está terminada al 100 %."),
], w=12.0, size=17)

# ================= 11 DIVIDER MODELOS =================
divider("02", "Los modelos", "Cómo se entrenaron, qué arquitectura tienen y cuánto rinden")

# ============ 12 FLUJO ============
s = base_slide("Flujo de trabajo: de la web al teléfono", "Cada etapa termina en un artefacto verificable")
cards(s, [
    ("Buscar → ", "DOI en Mendeley, ficha registrada."),
    ("Limpiar → ", "conteos + SHA-256: 297 únicos."),
    ("Preprocesar → ", "cachés 96px (A) y bodyrel90 (B)."),
    ("Entrenar → ", "selección solo por validación."),
    ("Exportar → ", "ONNX verificado (contrato + hash)."),
    ("Probar → ", "teléfono real, con capturas."),
], w=6.6, size=15.5)
pic(s, FIG / "fig1_pipeline.png", 7.75, 1.5, h=5.5)
text(s, 0.65, 6.45, 6.5, 0.45, "Lectura: ocho etapas del flujo; cada paso termina en un artefacto verificable.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 13 ARQUITECTURAS ============
s = base_slide("Dos arquitecturas, dos entradas", "La foto contra el movimiento")
pic(s, FIG / "fig2_arquitecturas.png", 1.15, 1.55, w=11.0)
cards(s, [
    ("CNN (A): ", "623.898 parámetros — recorte gris 32×32 → 26 letras. Lectura: izquierda la pila de la CNN."),
    ("TCN (B): ", "90.592 parámetros — secuencia 32×90 → 31 gestos, sin píxeles. Lectura: derecha la pila de la TCN."),
], y=5.85, w=12.0, size=15.5)

# ============ 14 ENTRENAMIENTO ============
s = base_slide("Entrenamiento reproducible", "Los comandos exactos, por si quieres reejecutarlo")
code_block(s, 0.65, 1.75, 12.0, 2.9, [
    "# 1) CNN estatica robusta (Dataset A) — 20 epocas, batch 128, lr 0.002, ~12 min CPU",
    "python reports\\experiments\\M19_MASTER_TRAINING\\training\\train_asl_robust_m19.py",
    "",
    "# 2) TCN dinamica (Dataset B) — 60 epocas estandar, segundos (297 clips)",
    "python reports\\experiments\\M18_MASTER\\training\\train_isolated_m18.py --dataset asl_dynamic \\",
    "  --arch tcn --profile standard --seed 4242 --exp m18_asl_dynamic_tcn",
    "",
    "# 3) Evaluacion ejecutable (curvas, confusiones, Grad-CAM, fallos)",
    "python -m papermill reports\\V6_11\\notebooks\\evaluate_models_reproducible.ipynb \\",
    "  reports\\V6_11\\notebooks\\evaluate_models_reproducible_executed.ipynb --kernel python3",
])
cards(s, [
    ("Selección y semillas: ", "selección solo por validación (macro-F1) · test una sola vez por familia; 5 semillas (4242, 42, 123, 2024, 7): media±DE en resultados; SEED=42 (eval reproducible); épocas: CNN 20 · TCN 60 (mejores: CNN 7 · TCN 12)."),
], y=4.95, w=12.0, size=16)

# ============ 14b CONFIGURACIÓN DE ENTRENAMIENTO ============
s = base_slide("Configuración del entrenamiento", "Épocas, semilla, splits y tiempos")
cards(s, [
    ("Épocas: ", "CNN estática (M19): 20 épocas (mejor época 7). TCN dinámica (M18): 60 épocas (mejor época 12)."),
    ("Semilla: ", "Modelos finales con semilla única 4242 (sin barrido multi-semilla). Evaluación reproducible con SEED=42 para los splits."),
    ("División de datos: ", "Estático: 18.200 entrenamiento / 3.900 validación / 3.900 prueba. Dinámico: 206 entrenamiento / 29 validación / 62 prueba."),
    ("Tiempos registrados: ", "CNN 735 s · TCN 13 s (CPU)."),
], w=12.0, size=16)

# ============ 15 RESULTADOS ============
s = base_slide("Resultados de nuestros modelos finales", "Tablas reales de los manifiestos M18/M19")
kpi(s, 0.65, 1.55, 3.95, "0,9992", "CNN · test F1 (ajustado)", NAVY)
kpi(s, 4.75, 1.55, 3.95, "0,9895", "CNN · loose-sim F1", TEAL)
kpi(s, 8.85, 1.55, 3.95, "0,9667", "TCN · test F1 (n=62)", ORANGE)
pic(s, FIG / "fig3_resultados.png", 2.1, 3.35, w=9.1)
text(s, 0.65, 6.08, 12.0, 0.35, "Split estático 18.200 / 3.900 / 3.900 · dinámico 206 / 29 / 62 — entrenamiento: CNN 735 s · TCN 13 s registrados.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
text(s, 0.65, 6.55, 12.0, 0.4, "Labs sobre splits aleatorios: techos de laboratorio, no generalización. El modelo combinado probado se descartó: F1 val 0,0253 · test 0,0151. 5 semillas: CNN holgado 0,9953±0,0033 · TCN 0,9727±0,0092.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 15b MODELOS Y MEJOR MODELO ============
s = base_slide("Nuestros modelos y el mejor modelo", "Por qué se eligieron (solo validación; test una sola vez)")
cards(s, [
    ("M19 — CNN robusta (estático) [MEJOR ESTÁTICO]: ", "Entrada 32×32 gris · 623.898 parámetros · 26 letras. F1 test 0,9992 (ajustado) / 0,9895 (loose-sim). Elegido por mejor F1 de validación y por aguantar recorte holgado (el previo colapsaba a 0,4747 en esa simulación)."),
    ("M18 — TCN dinámica (dinámico) [MEJOR DINÁMICO]: ", "Entrada secuencia 32×90 (landmarks) · 90.592 parámetros · 31 gestos. F1 test 0,9667 (n=62). Elegido porque modela el movimiento (el hueco que los creadores dejaron como trabajo futuro) y corrige en vivo al estático."),
    ("Modelo combinado (descartado): ", "Se entrenó y se probó, pero se descartó por bajo rendimiento: F1 val 0,0253 · test 0,0151. No se embarcó en la app."),
    ("Criterio de selección: ", "Solo validación (macro-F1) para elegir; test una sola vez por familia; escalador ajustado solo con entrenamiento. Sin afirmar generalización a personas nuevas."),
], w=12.0, size=15)

# ============ 16 CURVAS Y CONFUSIONES ============
s = base_slide("El notebook ejecutado, en imágenes", "Curvas y matrices de confusión reales")
pic(s, FIG / "fig6_training_curves.png", 0.6, 1.6, w=6.0)
pic(s, FIG / "fig9_confusion_dynamic.png", 6.85, 1.6, w=5.9)
text(s, 0.6, 5.6, 12.1, 0.7, "Lectura: curvas — mejor época CNN 7, TCN 12; diagonal dominante en ambas matrices; el error clásico aparece en la F/C estática.", size=15, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 17 GRADCAM ============
s = base_slide("Mapas de calor y casos límite", "Grad-CAM sobre la mano (A · C · F)")
pic(s, FIG / "fig8_gradcam.png", 0.7, 1.6, w=6.1)
pic(s, FIG / "fig10_failures_static.png", 7.0, 1.6, w=5.8)
text(s, 0.7, 5.9, 12.0, 0.8, "Lectura: el calor se concentra en dedos y palma; los 8 casos de menor confianza son el margen donde la fusión evita el error.",
     size=15, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 18 DIVIDER APP ============
divider("03", "La aplicación", "Reconocer · Conversar · Producir · Practicar — todo offline en el teléfono")

# ============ 19 FUSIÓN + CASO C ============
s = base_slide("Fusión: el dinámico manda, con evidencia", "Caso C confirmado al 87 % en mano real")
pic(s, FIG / "fig_fusion.png", 0.7, 1.45, h=5.3)
pic(s, TMP / "v63_sign.png", 7.55, 1.45, h=5.3)
text(s, 7.55, 6.8, 5.0, 0.35, "Lectura: la burbuja muestra ambos modelos y el ganador.", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 20 VENTANAS ============
s = base_slide("Todas las ventanas, con iconos", "Interfaz V6.13, sin letras de relleno")
pic(s, TMP / "v67_home.png", 0.8, 1.45, h=5.35)
pic(s, TMP / "v51_home.png", 4.2, 1.45, h=5.35)
pic(s, FIG / "fig_es_clips.png", 7.85, 2.1, w=4.85)
text(s, 0.8, 6.85, 3.2, 0.3, "Inicio", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
text(s, 4.2, 6.85, 3.2, 0.3, "Conversación", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)
text(s, 7.85, 5.0, 4.85, 0.4, "Lectura: producción por clips reales (español→señas)", size=13, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# ============ 21 PRÁCTICA ============
s = base_slide("Práctica: semáforo en vivo", "Verde si coincides · rojo si vas muy bajo")
sem_items = [
    (GREEN, "✓ CORRECTO — C (87 %)"),
    (RED, "✗ Muy bajo — predicción: F (42 %) · meta: C"),
    (RGBColor(0x60, 0x7D, 0x8B), "● Esperando tu seña — meta: A"),
]
for k, (color, txt) in enumerate(sem_items):
    y0 = 1.75 + k * 1.05
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(y0), Inches(5.6), Inches(0.82))
    shp.fill.solid(); shp.fill.fore_color.rgb = color; shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = txt; r.font.size = Pt(18); r.bold = True; r.font.color.rgb = WHITE; r.font.name = "Calibri"
cards(s, [
    ("Tus ejemplos: ", "esqueleto reproducible + fecha + distancias DTW."),
    ("Borrar: ", "elimina el ejemplo sin tocar los demás."),
    ("Resultado: ", "tarjeta en vivo por encima del visor de ejemplos."),
], x=6.9, y=1.75, w=5.8, size=16)

# ============ 22 LIMITACIONES ============
s = base_slide("Limitaciones: lo que no afirmamos", "Honestidad antes que marketing")
cards(s, [
    ("Conversación continua — aún no terminada al 100 %: ", "funciona por turnos, pero su reconocimiento en vivo sigue en validación con mano real (detección V6.12 + calibración/abstención V6.13; faltan más signantes)."),
    ("Sin validación por persona: ", "3 signantes de origen + splits aleatorios → no se prueba generalizar."),
    ("Dominio controlado: ", "fondo negro en origen frente a hogares con sombras y distancias variables."),
    ("Vocabulario cerrado: ", "26 letras + 5 gestos; sin frases ni gramática."),
    ("Latencia: ", "~5–6 FPS en el teléfono (~119–153 ms/appor frame de MediaPipe)."),
], w=12.0, size=16)

# ============ 23 CIERRE ============
s = prs.slides.add_slide(BLANK)
_no += 1
rect(s, 0, 0, 13.333, 7.5, NAVY)
oval(s, 10.8, -1.3, 3.2, RGBColor(0x1B, 0x4F, 0x6E))
oval(s, -1.1, 5.8, 2.5, RGBColor(0x0E, 0x5A, 0x4C))
text(s, 0.7, 0.65, 11.9, 0.7, "Conclusiones y entrega", size=34, bold=True, color=WHITE)
rect(s, 0.72, 1.45, 1.5, 0.09, TEAL)
tx = s.shapes.add_textbox(Inches(0.7), Inches(1.85), Inches(11.9), Inches(2.9))
tf = tx.text_frame; tf.word_wrap = True
items = [
    "Se completó el trabajo futuro de los creadores: modelo dinámico + app móvil de reconocimiento y reproducción (alcance implementado).",
    "Cada cifra proviene de un manifiesto, un registro en vivo o una captura — sin inflar métricas.",
    "APK V6.13 (SHA-256 696CE5DE…) · Informe SAI en DOCX/PDF · Notebook ejecutado y reproducible.",
    "Código y APK en GitHub: github.com/44JACK44-cmd/Lenguaje_Senas",
    "Proyecto en GitHub: github.com/44JACK44-cmd/Lenguaje_Senas — rutas reports\\experiments\\…, models\\final\\…, reports\\V6_11\\notebooks\\.",
]
for i, t in enumerate(items):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(14)
    r = p.add_run(); r.text = "▸ " + t; r.font.size = Pt(20); r.font.color.rgb = WHITE; r.font.name = "Calibri"
text(s, 0.7, 5.35, 11.9, 0.8, "Gracias  •  ¿Preguntas?", size=28, bold=True, color=TEAL)


def add_motion(prs):
    """Transiciones + entradas fade escalonadas (PowerPoint agregará el timing real por COM)."""
    from lxml import etree
    from pptx.oxml.ns import nsdecls, qn

    trans_kinds = ['<p:fade thruBlk="1"/>', '<p:push dir="l"/>', '<p:cover dir="l"/>', '<p:dissolve/>']
    for idx, slide in enumerate(prs.slides):
        sld = slide._element
        cSld = sld.find(qn("p:cSld"))
        trans_el = etree.fromstring(
            f'<p:transition {nsdecls("p")} spd="med">{trans_kinds[idx % len(trans_kinds)]}</p:transition>')
        cSld.addnext(trans_el)


add_motion(prs)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print("OK", OUT, OUT.stat().st_size // 1024, "KB | slides:", len(prs.slides._sldIdLst))
