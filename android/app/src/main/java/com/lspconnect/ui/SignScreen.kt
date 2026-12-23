package com.lspconnect.ui

import android.graphics.Bitmap
import android.speech.tts.TextToSpeech
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.lspconnect.CameraMark
import com.lspconnect.GlobeMark
import com.lspconnect.MicMark
import com.lspconnect.PauseMark
import com.lspconnect.PlayMark
import com.lspconnect.SpeakerMark
import com.lspconnect.TrashMark
import com.lspconnect.TopBar
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.HistoryEntry
import com.lspconnect.data.Prefs
import com.lspconnect.linguistic.TranslationManager
import com.lspconnect.linguistic.TranslationStatus
import com.lspconnect.ml.FrameLandmarks
import com.lspconnect.ml.IsolatedOnnxModel
import com.lspconnect.ml.LandmarkDisplayTransform
import com.lspconnect.ml.LandmarkSmoother
import com.lspconnect.ml.MediaPipeHelper
import com.lspconnect.ml.ModelRegistry
import com.lspconnect.ml.PersonalModels
import com.lspconnect.ml.Preprocessing
import com.lspconnect.recognition.SignSequenceManager
import com.lspconnect.recognition.TemporalSegmenter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max

/** Predicción en vivo de un modelo (label solo si supera su umbral de validación). */
data class LivePred(val label: String?, val forced: String, val conf: Float, val status: String)

/**
 * Ganador ASL para mostrar/confirmar: manda el DINÁMICO (landmarks) si su confianza >= 0,30
 * aunque se abstenga bajo su umbral propio (0,50), porque en teléfono real acertó la C que
 * el estático de imagen confundió con F. Si el dinámico no llega, manda el estático predicho.
 * Ambos porcentajes quedan visibles en la burbuja; no se oculta el desacuerdo.
 */
/** Umbral de fusión de producto (no calibrado entre modalidades): ver memoria de revisión. */
const val ASL_FUSION_MIN_CONF = 0.30f

fun aslWinnerLabel(dyn: LivePred?, stat: LivePred?): Pair<String, Float>? {
    dyn?.let { if (it.conf >= ASL_FUSION_MIN_CONF && it.forced.isNotBlank()) return (it.label ?: it.forced) to it.conf }
    stat?.let {
        val l = it.label ?: it.forced
        if ((it.status == "PREDICTED" || it.conf >= ASL_FUSION_MIN_CONF) && l.isNotBlank()) return l to it.conf
    }
    return null
}

/**
 * Abstención de fusión: no hay ganador y toda predicción con etiqueta forzada
 * está bajo el umbral. La UI debe decirlo explícitamente (sin evidencia
 * suficiente) en vez de presentar la etiqueta forzada como si fuera fiable.
 */
fun aslFusionAbstains(dyn: LivePred?, stat: LivePred?): Boolean {
    if (aslWinnerLabel(dyn, stat) != null) return false
    val confs = listOfNotNull(
        dyn?.takeIf { it.forced.isNotBlank() }?.conf,
        stat?.takeIf { it.forced.isNotBlank() }?.conf
    )
    return confs.isNotEmpty() && confs.all { it < ASL_FUSION_MIN_CONF }
}

fun aslDynConflicts(dyn: LivePred?, statLabel: String?): Boolean {
    val d = dyn ?: return false
    val dl = d.label ?: d.forced
    return d.conf >= ASL_FUSION_MIN_CONF && dl.isNotBlank() && statLabel != null && dl != statLabel
}

/** Diagnóstico medido en tiempo real (sin valores inventados: "—" si aún no hay medición). */
data class RecognitionDiagnostics(
    val fps: Double,
    val mediaPipeMs: Long,
    val inferenceMs: Long,
    val framesProcessed: Int,
    val framesSkipped: Int,
    val leftHand: Boolean,
    val rightHand: Boolean,
    val leftLandmarks: Int,
    val rightLandmarks: Int,
    val poseLandmarks: Int,
    val segmentState: String,
    val modelStatus: String,
    val processing: Boolean,
    val segmentationMs: Long = 0,
    val inferenceFps: Double = 0.0,
    val spanFrames: Int = 0,
    val inferences: Int = 0,
    val errorsCount: Int = 0,
    val lastError: String = ""
)

val HAND_CONN = listOf(0 to 1, 1 to 2, 2 to 3, 3 to 4, 0 to 5, 5 to 6, 6 to 7, 7 to 8, 5 to 9, 9 to 10, 10 to 11, 11 to 12, 9 to 13, 13 to 14, 14 to 15, 15 to 16, 13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17)
val POSE_CONN = listOf(11 to 12, 11 to 13, 13 to 15, 15 to 17, 15 to 19, 15 to 21, 17 to 19, 12 to 14, 14 to 16, 16 to 18, 16 to 20, 16 to 22, 18 to 20, 11 to 23, 12 to 24, 23 to 24, 23 to 25, 24 to 26, 25 to 27, 26 to 28, 27 to 29, 28 to 30, 29 to 31, 30 to 32, 27 to 31, 28 to 32, 0 to 11, 0 to 12, 9 to 10)
private val POSE_DOT_IDX = listOf(0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
// Solo tren superior: la pose referencia hombros/brazos para normalizar la mano.
// Las piernas no aportan a las features bodyrel90 y solo ensuciaban la imagen.
val UPPER_POSE_CONN = listOf(11 to 12, 11 to 13, 13 to 15, 15 to 17, 12 to 14, 14 to 16, 16 to 18)

/**
 * Vista de cámara reutilizable: PreviewView + esqueleto (transformada de
 * visualización separada de la de inferencia) + pipeline de reconocimiento.
 * La variable [clearSignal] al incrementarse reinicia el buffer temporal.
 */
@Composable
fun RecognitionCameraView(
    language: String,
    modelMode: String = "DGI156",
    isRunning: () -> Boolean,
    facingFront: Boolean,
    onFacingChange: (Boolean) -> Unit,
    onPredict: (LivePred?, LivePred?, LivePred?, LivePred?) -> Unit,
    onSegmentState: (String) -> Unit = {},
    onDiagnostics: (RecognitionDiagnostics?) -> Unit = {},
    onSpanCaptured: (List<FloatArray>) -> Unit = {},
    captureSignal: () -> Int = { 0 },
    clearSignal: Int = 0,
    showCameraButton: Boolean = true,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val helper = remember { MediaPipeHelper(context.applicationContext) }
    val smoother = remember { LandmarkSmoother() }
    val executor = remember { Executors.newSingleThreadExecutor() }
    var displayed by remember { mutableStateOf<FrameLandmarks?>(null) }
    DisposableEffect(Unit) {
        onDispose { executor.shutdownNow(); smoother.reset(); helper.close() }
    }
    // Al voltear/seleccionar otra cámara o modelo: descartar el esqueleto anterior
    // (antes quedaba congelado sobre la nueva vista y parecía que no detectaba).
    LaunchedEffect(facingFront, language, modelMode) {
        displayed = null
        smoother.reset()
    }
    Box(modifier = modifier.clipToBounds()) {
        key(facingFront, language, modelMode, clearSignal) {
            val buffer = remember { mutableListOf<FloatArray>() }
            val frameCounter = remember { intArrayOf(0) }
            AndroidView(
                factory = { ctx ->
                    val previewView = PreviewView(ctx).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE }
                    val providerFuture = ProcessCameraProvider.getInstance(ctx)
                    providerFuture.addListener({
                        try {
                            val provider = providerFuture.get()
                            bindCamera(
                                provider, previewView, facingFront, language, modelMode,
                                helper, buffer, frameCounter, executor,
                                onLandmarks = { lm -> displayed = smoother.smooth(lm) },
                                onPredict = onPredict,
                                onSegmentState = onSegmentState,
                                onDiagnostics = onDiagnostics,
                                onSpanCaptured = onSpanCaptured,
                                captureSignal = captureSignal,
                                isRunning = isRunning
                            )
                        } catch (_: Exception) {
                        }
                    }, ContextCompat.getMainExecutor(ctx))
                    previewView
                },
                modifier = Modifier.fillMaxSize()
            )
        }
        // Overlay: espejo/frontal y recorte FILL_CENTER solo para dibujar.
        displayed?.let { lm ->
            Canvas(modifier = Modifier.fillMaxSize()) {
                fun pts(arr: FloatArray?): List<Offset> =
                    LandmarkDisplayTransform.mapArray(arr, lm.imageWidth, lm.imageHeight, size.width, size.height, facingFront)
                        .map { Offset(it[0], it[1]) }
                val posePts = pts(lm.pose)
                for ((a, b) in UPPER_POSE_CONN) if (a < posePts.size && b < posePts.size)
                    drawLine(Color(0xFF90A4AE).copy(alpha = 0.65f), posePts[a], posePts[b], strokeWidth = 5f, cap = StrokeCap.Round)
                fun drawHand(arr: FloatArray?, color: Color) {
                    val p = pts(arr)
                    for ((a, b) in HAND_CONN) if (a < p.size && b < p.size) drawLine(color, p[a], p[b], strokeWidth = 10f, cap = StrokeCap.Round)
                    for (pt in p) drawCircle(color, radius = 9f, center = pt)
                }
                drawHand(lm.leftHand, Color(0xFF00E676))
                drawHand(lm.rightHand, Color(0xFF40C4FF))
                for (idx in POSE_DOT_IDX) if (idx < posePts.size) drawCircle(Color(0xFFFFD600), radius = 7f, center = posePts[idx])
            }
        }
        // Sin overlays sobre el rostro: solo el botón de cámara, pequeño y en la esquina inferior.
        // La detección Izq/Der se lee en el diagnóstico de cada pantalla, no sobre la imagen.
        if (showCameraButton) Row(modifier = Modifier.align(Alignment.TopEnd).padding(8.dp)) {
            TextButton(
                onClick = { onFacingChange(!facingFront) },
                modifier = Modifier.background(Color.Black.copy(alpha = 0.45f), RoundedCornerShape(10.dp))
            ) { Text("Cambiar cámara", color = Color.White, fontSize = 11.sp) }
        }
    }
}

/** Barras de onda decorativas (mismo trazo que la imagen); no miden audio real. */
@Composable
fun WaveformLine(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier.height(36.dp)) {
        val bars = listOf(0.35f, 0.6f, 0.9f, 0.55f, 0.8f, 0.4f, 0.7f, 1f, 0.65f, 0.45f, 0.75f, 0.5f, 0.85f, 0.4f, 0.6f)
        val bw = size.width / bars.size
        bars.forEachIndexed { i, h ->
            val bh = size.height * h
            drawRoundRect(
                color = Turquoise.copy(alpha = 0.7f),
                topLeft = Offset(i * bw + bw * 0.25f, (size.height - bh) / 2f),
                size = androidx.compose.ui.geometry.Size(bw * 0.5f, bh),
                cornerRadius = androidx.compose.ui.geometry.CornerRadius(bw * 0.25f, bw * 0.25f)
            )
        }
    }
}

@Composable
fun SignToSpanishScreen(onBack: () -> Unit, language: String = "LSP", onLanguageChange: (String) -> Unit = {}) {
    val isAsl = language == "ASL"
    val context = LocalContext.current
    var running by remember { mutableStateOf(true) }
    var facingFront by remember { mutableStateOf(Prefs.cameraFacing(context) != "BACK") }
    var modelMode by remember { mutableStateOf(Prefs.lspModel(context)) }
    var predDgi by remember { mutableStateOf<LivePred?>(null) }
    var predApr by remember { mutableStateOf<LivePred?>(null) }
    var predAsl by remember { mutableStateOf<LivePred?>(null) }
    var predAslDyn by remember { mutableStateOf<LivePred?>(null) }
    var stableTop by remember { mutableStateOf<String?>(null) }
    var prevTop by remember { mutableStateOf("") }
    var stableRun by remember { mutableIntStateOf(0) }
    var segmentState by remember { mutableStateOf("WAITING") }
    var prevSegmentState by remember { mutableStateOf("WAITING") }
    var diag by remember { mutableStateOf<RecognitionDiagnostics?>(null) }
    var showDiag by remember { mutableStateOf(Prefs.showDiagnostics(context)) }
    var clearSignal by remember { mutableIntStateOf(0) }
    var captureSignal by remember { mutableIntStateOf(0) }
    var confirmedFlash by remember { mutableStateOf<String?>(null) }
    var confirmedConf by remember { mutableStateOf(0f) }
    var personalMatch by remember { mutableStateOf<String?>(null) }
    var segmentAbstained by remember { mutableStateOf(false) }

    val seqManager = remember { SignSequenceManager() }
    var sequence by remember { mutableStateOf<List<String>>(emptyList()) }
    var manualText by remember { mutableStateOf("") }
    var editingIndex by remember { mutableIntStateOf(-1) }

    var tts by remember { mutableStateOf<TextToSpeech?>(null) }
    DisposableEffect(Unit) {
        var tLocal: TextToSpeech? = null
        val listener = TextToSpeech.OnInitListener { status ->
            if (status == TextToSpeech.SUCCESS) {
                val loc = Locale("es", "PE")
                val t = tLocal ?: return@OnInitListener
                if (t.isLanguageAvailable(loc) >= 0) t.language = loc else t.language = Locale("es", "ES")
                t.setSpeechRate(Prefs.ttsRate(context))
            }
        }
        tLocal = TextToSpeech(context, listener)
        tts = tLocal
        onDispose { tLocal?.stop(); tLocal?.shutdown() }
    }
    val scale = Prefs.textScale(context)

    fun saveConfirmed(label: String, conf: Float) {
        val modelId = when {
            isAsl -> "asl_signalpha"
            modelMode == "AprendoCont" -> "aprendo_span"
            modelMode == "Aprendo" -> "aprendo"
            else -> "dgi156"
        }
        CoroutineScope(Dispatchers.IO).launch {
            AppDatabase.get(context).historyDao().insert(
                HistoryEntry(timestampMs = System.currentTimeMillis(), direction = "SENAS_ES", model = modelId, text = label, confidence = conf)
            )
        }
    }

    fun primaryPred(): LivePred? = when {
        isAsl -> predAsl
        modelMode.startsWith("Aprendo") -> predApr
        else -> predDgi
    }

    Column(modifier = Modifier.fillMaxSize().background(Color(0xFF0D141B))) {
        Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Text("✕", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold) }
            Text("SEÑAS → TEXTO Y VOZ", modifier = Modifier.weight(1f), textAlign = TextAlign.Center, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.ExtraBold)
            IconButton(onClick = {
                facingFront = !facingFront
                Prefs.setCameraFacing(context, if (facingFront) "FRONT" else "BACK")
            }) { Icon(Icons.Filled.Refresh, contentDescription = "Cambiar cámara", tint = Color.White) }
            IconButton(onClick = {
                val toSay = when {
                    sequence.isNotEmpty() -> sequence.joinToString(", ")
                    primaryPred()?.label != null -> primaryPred()!!.label!!
                    else -> "No hemos podido reconocer esta seña"
                }
                tts?.speak(toSay, TextToSpeech.QUEUE_FLUSH, null, "lsp-tts")
            }) { SpeakerMark(Modifier.size(26.dp), tint = Color.White) }
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
            Row(
                modifier = Modifier.background(Color(0xFF14202B), RoundedCornerShape(50.dp))
                    .border(1.dp, Color(0xFF2B3F52), RoundedCornerShape(50.dp))
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                GlobeMark(Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(if (isAsl) "ASL · EE. UU." else "LSP · Perú", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                Text(" ⌄", color = Turquoise, fontSize = 13.sp, fontWeight = FontWeight.Bold)
            }
        }
        if (!isAsl) {
            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 14.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Modelo LSP:", fontSize = 13.sp, color = Color(0xFFA7B8C6))
                OutlinedButton(onClick = {
                    modelMode = "DGI156"; Prefs.setLspModel(context, modelMode)
                    predDgi = null; predApr = null; stableTop = null; prevTop = ""; stableRun = 0
                    clearSignal++
                }) { Text(if (modelMode == "DGI156") "● DGI156" else "○ DGI156") }
                OutlinedButton(onClick = {
                    modelMode = "Aprendo"; Prefs.setLspModel(context, modelMode)
                    predDgi = null; predApr = null; stableTop = null; prevTop = ""; stableRun = 0
                    clearSignal++
                }) { Text(if (modelMode == "Aprendo") "● Aprendo" else "○ Aprendo") }
                OutlinedButton(onClick = {
                    modelMode = "AprendoCont"; Prefs.setLspModel(context, modelMode)
                    predDgi = null; predApr = null; stableTop = null; prevTop = ""; stableRun = 0
                    clearSignal++
                }) { Text(if (modelMode == "AprendoCont") "● Aprendo continuo (exp.)" else "○ Aprendo continuo (exp.)", fontSize = 11.sp) }
            }
            if (!facingFront) {
                Text(
                    "Cámara trasera: compensación de espejo aplicada (experimental); el modelo se entrenó con vista frontal del signante.",
                    fontSize = 11.sp, color = Color(0xFFA7B8C6), modifier = Modifier.padding(horizontal = 14.dp, vertical = 2.dp)
                )
            }
        }
        Box(modifier = Modifier.fillMaxWidth().height(350.dp)) {
        RecognitionCameraView(
            language = language,
            modelMode = modelMode,
            isRunning = { running },
            facingFront = facingFront,
            onFacingChange = { changed ->
                facingFront = changed
                Prefs.setCameraFacing(context, if (changed) "FRONT" else "BACK")
            },
            onPredict = { d, a, s, dyn ->
                predDgi = d ?: predDgi; predApr = a ?: predApr; predAsl = s ?: predAsl; predAslDyn = dyn ?: predAslDyn
                val prim = when { isAsl -> predAsl; modelMode.startsWith("Aprendo") -> predApr; else -> predDgi }
                val primForced = prim?.forced ?: ""
                if (primForced.isNotEmpty()) {
                    if (primForced == prevTop) stableRun++ else { prevTop = primForced; stableRun = 1 }
                    stableTop = if (stableRun >= 2) primForced else null
                } else { prevTop = ""; stableRun = 0; stableTop = null }
                // ASL abecedario (estático): confirma al estabilizar 2 veces, con bloqueo por segmento.
                // Si el dinámico (landmarks) predice OTRA letra, no se confirma el estático:
                // se espera al reposo y confirma el dinámico (reportado en teléfono real: C vs F).
                val dynConflict = aslDynConflicts(predAslDyn, s?.label)
                if (isAsl && s != null && s.status == "PREDICTED" && s.label != null && stableRun >= 2 && !dynConflict) {
                    synchronized(seqManager) {
                        if (seqManager.tryConfirm(s.label)) {
                            sequence = seqManager.items
                            confirmedFlash = s.label; confirmedConf = s.conf
                            saveConfirmed(s.label, s.conf)
                        }
                    }
                }
                // Corrección en vivo: si el GANADOR (dinámico >=0,30 o estático) es otra letra,
                // corrige lo ya confirmado en este segmento (antes solo con dyn PREDICTED >=0,50).
                if (isAsl) {
                    val winNow = aslWinnerLabel(dyn ?: predAslDyn, predAsl)
                    val prevConfirmed = confirmedFlash
                    if (winNow != null && prevConfirmed != null && winNow.first != prevConfirmed && sequence.lastOrNull() == prevConfirmed) {
                        synchronized(seqManager) {
                            seqManager.editAt(sequence.lastIndex, winNow.first)
                            sequence = seqManager.items
                        }
                        confirmedFlash = winNow.first; confirmedConf = winNow.second
                        saveConfirmed(winNow.first, winNow.second)
                    }
                }
            },
            onSegmentState = { newState ->
                val prev = prevSegmentState
                if (newState == "ACTIVE" && prev != "ACTIVE") {
                    synchronized(seqManager) { seqManager.beginNewSegment() }
                    confirmedFlash = null; confirmedConf = 0f; segmentAbstained = false
                    // Movimiento nuevo: la burbuja deja de mostrar la seña anterior al instante.
                    predDgi = null; predApr = null; predAsl = null; predAslDyn = null
                    stableTop = null; prevTop = ""; stableRun = 0; personalMatch = null
                }
                if (newState == "REST" && prev != "REST" && running) {
                    var didConfirm = false
                    if (isAsl) {
                        val win = aslWinnerLabel(predAslDyn, predAsl)
                        if (win != null) {
                            synchronized(seqManager) {
                                if (seqManager.tryConfirm(win.first)) {
                                    sequence = seqManager.items
                                    confirmedFlash = win.first; confirmedConf = win.second
                                    saveConfirmed(win.first, win.second)
                                    didConfirm = true
                                } else if (confirmedFlash != null && win.first != confirmedFlash && sequence.lastOrNull() == confirmedFlash) {
                                    seqManager.editAt(sequence.lastIndex, win.first)
                                    sequence = seqManager.items
                                    confirmedFlash = win.first; confirmedConf = win.second
                                    saveConfirmed(win.first, win.second)
                                    didConfirm = true
                                } else if (confirmedFlash == win.first) {
                                    didConfirm = true
                                }
                            }
                        }
                    } else {
                        val prim = when {
                            modelMode.startsWith("Aprendo") -> predApr
                            else -> predDgi
                        }
                        if (prim != null && prim.status == "PREDICTED" && prim.label != null) {
                            synchronized(seqManager) {
                                if (seqManager.tryConfirm(prim.label)) {
                                    sequence = seqManager.items
                                    confirmedFlash = prim.label; confirmedConf = prim.conf
                                    saveConfirmed(prim.label, prim.conf)
                                    didConfirm = true
                                }
                            }
                        }
                    }
                    if (!didConfirm) segmentAbstained = true
                }
                segmentState = newState
                prevSegmentState = newState
            },
            onDiagnostics = { diag = it },
            captureSignal = { captureSignal },
            onSpanCaptured = { span ->
                if (span.size >= 8) {
                    val flat = Preprocessing.resample32(span)
                    val near = PersonalModels.nearest(context.applicationContext, flat)
                    personalMatch = near?.let { "Tu modelo personal: ${it.first} (distancia ${"%.3f".format(it.second)}; solo tus muestras)" }
                    // Captura manual (o cierre de span): confirmar la seña actual al momento.
                    if (isAsl) {
                        val win = aslWinnerLabel(predAslDyn, predAsl)
                        if (win != null) {
                            synchronized(seqManager) {
                                if (seqManager.tryConfirm(win.first)) {
                                    sequence = seqManager.items
                                    confirmedFlash = win.first; confirmedConf = win.second
                                    saveConfirmed(win.first, win.second)
                                } else if (confirmedFlash != null && win.first != confirmedFlash && sequence.lastOrNull() == confirmedFlash) {
                                    seqManager.editAt(sequence.lastIndex, win.first)
                                    sequence = seqManager.items
                                    confirmedFlash = win.first; confirmedConf = win.second
                                    saveConfirmed(win.first, win.second)
                                }
                            }
                        }
                    }
                }
            },
            clearSignal = clearSignal,
            showCameraButton = false,
            modifier = Modifier.fillMaxSize()
        )
        // Pill de lengua activa (esquina superior, estilo imagen)
        Text(
            if (isAsl) "● ASL · EE. UU." else "● LSP · Perú",
            color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold,
            modifier = Modifier.align(Alignment.TopStart).padding(12.dp)
                .background(Color(0xFF0B1116).copy(alpha = 0.72f), RoundedCornerShape(50.dp))
                .padding(horizontal = 12.dp, vertical = 6.dp)
        )
        val chipTxt = when {
            !running -> "En pausa"
            diag != null && !diag!!.leftHand && !diag!!.rightHand -> "Detectando manos…"
            else -> null
        }
        if (chipTxt != null) {
            Text(
                chipTxt, color = Color.White, fontSize = 11.sp, fontWeight = FontWeight.SemiBold,
                modifier = Modifier.align(Alignment.TopEnd).padding(12.dp)
                    .background(if (running) Color(0xFF00C853).copy(alpha = 0.88f) else Color(0xFF37474F).copy(alpha = 0.92f), RoundedCornerShape(50.dp))
                    .padding(horizontal = 12.dp, vertical = 6.dp)
            )
        }
        // Burbuja de resultado blanca sobre el tercio inferior (no tapa el rostro)
        val shownNow = primaryPred()
        val dynNow = if (isAsl) predAslDyn else null
        val aslWin = if (isAsl) aslWinnerLabel(dynNow, shownNow) else null
        val fusionAbstain = isAsl && aslFusionAbstains(dynNow, shownNow)
        val statTxt = shownNow?.let { "${it.forced} ${"%.0f".format(it.conf * 100)}%" } ?: "sin señal"
        val dynTxt = dynNow?.let { "${it.forced} ${"%.0f".format(it.conf * 100)}%" } ?: "sin señal"
        val dynCorrection = if (isAsl && aslWin != null && dynNow != null && aslWin.first == (dynNow.label ?: dynNow.forced) && aslWin.first != confirmedFlash) aslWin.first else null
        val bigResult = (dynCorrection
            ?: confirmedFlash
            ?: aslWin?.first
            ?: dynNow?.let { if (it.status == "PREDICTED") it.label else null }
            ?: shownNow?.let {
                if (it.status == "PREDICTED") (stableTop ?: it.label)
                else it.forced.takeIf { f -> f.isNotBlank() && segmentState == "ACTIVE" }
            }
            ?: "Esperando movimiento…").replace("_", " ").trim()
        val subResult = when {
            isAsl && dynCorrection != null ->
                "Corregido por el dinámico: $dynCorrection (${"%.0f".format(dynNow!!.conf * 100)}%)" + (if (confirmedFlash != null) " · antes: $confirmedFlash" else "")
            confirmedFlash != null -> "Seña confirmada · confianza ${"%.0f".format(confirmedConf * 100)}%"
            running && diag != null && !diag!!.leftHand && !diag!!.rightHand ->
                "Muestra tu mano en el centro del cuadro, con luz frontal"
            isAsl && dynNow != null && dynNow.conf >= 0.30f && shownNow != null && shownNow.label != null && (dynNow.label ?: dynNow.forced) != shownNow.label ->
                "Imagen: ${shownNow.label} (${"%.0f".format(shownNow.conf * 100)}%) · Movimiento: ${dynNow.label ?: dynNow.forced} (${"%.0f".format(dynNow.conf * 100)}%) — resultado: dinámico"
            isAsl && aslWin != null && dynNow != null && aslWin.first == (dynNow.label ?: dynNow.forced) && dynNow.status != "PREDICTED" ->
                "Dinámico: ${aslWin.first} (${"%.0f".format(aslWin.second * 100)}%) · bajo el umbral del modelo; se muestra el dinámico"
            isAsl && dynNow != null && dynNow.status == "PREDICTED" ->
                "Dinámico: confianza ${"%.0f".format(dynNow.conf * 100)}% · mantenla hasta el reposo para confirmar"
            isAsl && fusionAbstain ->
                "Sin evidencia suficiente (imagen $statTxt · movimiento $dynTxt): repite la seña centrada, con luz frontal"
            isAsl && shownNow != null && shownNow.status == "PREDICTED" && shownNow.label != null && dynNow?.status == "ABSTAIN" ->
                "Imagen: ${shownNow.label} · confianza ${"%.0f".format(shownNow.conf * 100)}% (dinámico sin confianza suficiente)"
            shownNow != null && shownNow.status == "PREDICTED" -> "Seña detectada · confianza ${"%.0f".format(shownNow.conf * 100)}% · mantenla hasta el reposo para confirmar"
            shownNow != null && shownNow.status == "ABSTAIN" -> "Confianza insuficiente · sugerencia: ${shownNow.forced.replace("_", " ")}"
            segmentAbstained -> "Sin reconocimiento suficiente (abstención)."
            !running -> "Reconocimiento en pausa."
            else -> "Realiza una seña y mantenla hasta el reposo."
        }
        Card(
            modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth().border(1.5.dp, Turquoise, RoundedCornerShape(20.dp)).padding(horizontal = 14.dp, vertical = 10.dp),
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF0B1116).copy(alpha = 0.88f))
        ) {
            Row(modifier = Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("RESULTADO", color = Turquoise, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                    Text(bigResult, color = Color.White, fontSize = (24 * scale).sp, fontWeight = FontWeight.ExtraBold)
                    Text(subResult, color = Color(0xFFA7B8C6), fontSize = 12.sp)
                    if (personalMatch != null) Text(personalMatch!!, color = Color(0xFF0F766E), fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                    if (isAsl && predAslDyn != null) Text(
                        "ASL-dyn: ${predAslDyn!!.forced} (${"%.0f".format(predAslDyn!!.conf * 100)}%)",
                        color = Color(0xFF0F766E), fontSize = 12.sp
                    )
                }
                Spacer(Modifier.width(8.dp))
                GlobeMark(Modifier.size(26.dp))
                Spacer(Modifier.width(8.dp))
                Box(
                    modifier = Modifier.size(52.dp).border(1.5.dp, Turquoise, RoundedCornerShape(14.dp))
                        .clickable {
                            val toSay = when {
                                sequence.isNotEmpty() -> sequence.joinToString(", ")
                                primaryPred()?.label != null -> primaryPred()!!.label!!
                                else -> "No hemos podido reconocer esta seña"
                            }
                            tts?.speak(toSay, TextToSpeech.QUEUE_FLUSH, null, "lsp-tts")
                        },
                    contentAlignment = Alignment.Center
                ) { SpeakerMark(Modifier.size(28.dp), tint = Turquoise) }
            }
        }
        }
        Box(modifier = Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
            Text("↕", color = Turquoise, fontSize = 22.sp, fontWeight = FontWeight.Bold,
                modifier = Modifier.clickable {
                    synchronized(seqManager) { seqManager.removeLast() }
                    sequence = seqManager.items
                }.padding(4.dp))
        }
        Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
            WaveformLine(Modifier.weight(1f))
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Button(
                    onClick = { running = !running }, shape = CircleShape, modifier = Modifier.size(78.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = if (running) Turquoise else Color(0xFF37474F))
                ) { MicMark(Modifier.size(34.dp), tint = Color.White) }
                Text(if (running) "ESCUCHANDO…" else "EN PAUSA", color = Color(0xFF93A7BA), fontSize = 11.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 4.dp))
            }
            WaveformLine(Modifier.weight(1f))
        }
        Column(
            modifier = Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 14.dp)
        ) {
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF14202B))
        ) {
            Column(Modifier.padding(12.dp)) {
                Text("CONTROLES Y SECUENCIA", fontSize = (11 * scale).sp, fontWeight = FontWeight.Bold, color = Color(0xFF8AA0B4))
                if (showDiag && diag != null) {
                    val d = diag!!
                    Text(
                        "Cámara ${"%.1f".format(d.fps)} FPS · inferencia ${"%.1f".format(d.inferenceFps)} FPS · MediaPipe ${d.mediaPipeMs} ms · inferencia ${d.inferenceMs} ms · segmentación ${d.segmentationMs} ms\n" +
                            "Frames ${d.framesProcessed} procesados / ${d.framesSkipped} omitidos · segmento ${d.segmentState} · span ${d.spanFrames} frames · inferencias ${d.inferences} · errores ${d.errorsCount}" + (if (d.lastError.isNotEmpty()) " · último error: ${d.lastError}" else "") + "\n" +
                            "Izq ${d.leftLandmarks} · Der ${d.rightLandmarks} · Pose ${d.poseLandmarks}\nModelo: ${d.modelStatus}",
                        fontSize = 11.sp, color = Color(0xFFA7B8C6)
                    )
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { running = !running }, modifier = Modifier.weight(1f),
                        colors = ButtonDefaults.buttonColors(containerColor = if (running) Color(0xFFC62828) else Navy)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (running) PauseMark(Modifier.size(18.dp), tint = Color.White) else PlayMark(Modifier.size(18.dp), tint = Color.White)
                            Spacer(Modifier.width(6.dp))
                            Text(if (running) "Pausar" else "Iniciar")
                        }
                    }
                    OutlinedButton(onClick = {
                        clearSignal++; predDgi = null; predApr = null; predAsl = null; predAslDyn = null
                        stableCountReset(); stableTop = null; prevTop = ""; stableRun = 0
                        segmentState = "WAITING"; prevSegmentState = "WAITING"; confirmedFlash = null; segmentAbstained = false
                    }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            TrashMark(Modifier.size(18.dp), tint = Color.White)
                            Spacer(Modifier.width(6.dp))
                            Text("Limpiar")
                        }
                    }
                    OutlinedButton(onClick = { captureSignal++ }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Turquoise)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CameraMark(Modifier.size(19.dp), tint = Turquoise)
                            Spacer(Modifier.width(6.dp))
                            Text("Capturar")
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
                Text("SECUENCIA DE GLOSAS CONFIRMADAS", fontSize = (11 * scale).sp, fontWeight = FontWeight.Bold, color = Color(0xFFA7B8C6))
                if (sequence.isEmpty()) {
                    Text("Aún no hay señas confirmadas. Realiza una seña y mantenla hasta el reposo.", fontSize = 13.sp, color = Color(0xFFA7B8C6))
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        sequence.forEachIndexed { idx, g ->
                            Row(
                                modifier = Modifier.background(Color(0xFF1D3550), RoundedCornerShape(12.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                TextButton(onClick = { editingIndex = idx; manualText = g }) { Text(g, color = Color.White, fontSize = 14.sp) }
                                TextButton(onClick = {
                                    synchronized(seqManager) { seqManager.removeAt(idx) }
                                    sequence = seqManager.items
                                    if (editingIndex == idx) { editingIndex = -1; manualText = "" }
                                }) { Text("✕", color = Color(0xFFC62828)) }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(
                        value = manualText, onValueChange = { manualText = it },
                        placeholder = { Text("Añadir/editar glosa", color = Color(0xFF8AA0B4)) },
                        modifier = Modifier.weight(1f), singleLine = true,
                        colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                            focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                            focusedContainerColor = Color(0xFF0B1116), unfocusedContainerColor = Color(0xFF0B1116),
                            cursorColor = Turquoise, focusedBorderColor = Turquoise, unfocusedBorderColor = Color(0xFF2B3F52)
                        )
                    )
                    Button(onClick = {
                        synchronized(seqManager) {
                            if (editingIndex in sequence.indices) seqManager.editAt(editingIndex, manualText) else seqManager.addManual(manualText)
                        }
                        sequence = seqManager.items; manualText = ""; editingIndex = -1
                    }) { Text(if (editingIndex >= 0) "Guardar" else "Añadir") }
                }
                val translation = TranslationManager.translateConfirmedSequence(sequence)
                Text(
                    if (translation.status == TranslationStatus.NOT_AVAILABLE)
                        "Traducción a español: NO DISPONIBLE — ${translation.reason}"
                    else "Traducción: ${translation.spanishText ?: ""}",
                    fontSize = 11.sp, color = Color(0xFF8A9BAE)
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = {
                        synchronized(seqManager) { seqManager.removeLast() }
                        sequence = seqManager.items
                    }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text("Quitar última") }
                    OutlinedButton(onClick = {
                        synchronized(seqManager) { seqManager.clear() }
                        sequence = emptyList(); editingIndex = -1; manualText = ""
                    }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text("Limpiar secuencia") }
                    OutlinedButton(onClick = {
                        showDiag = !showDiag; Prefs.setShowDiagnostics(context, showDiag)
                    }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text(if (showDiag) "Ocultar diagnóstico" else "Diagnóstico") }
                }
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(
            "Reconocimiento de señas aisladas (experimental). La secuencia es de glosas; no es traducción continua.",
            fontSize = 11.sp, color = Color(0xFF8A9BAE), modifier = Modifier.align(Alignment.CenterHorizontally)
        )
        Spacer(Modifier.height(8.dp))
        }
    }
}

private fun stableCountReset() { /* la estabilización ahora vive en prevTop/stableRun */ }

private fun bindCamera(
    provider: ProcessCameraProvider,
    previewView: PreviewView,
    front: Boolean,
    language: String,
    modelMode: String,
    helper: MediaPipeHelper,
    buffer: MutableList<FloatArray>,
    frameCounter: IntArray,
    executor: java.util.concurrent.ExecutorService,
    onLandmarks: (FrameLandmarks) -> Unit,
    onPredict: (LivePred?, LivePred?, LivePred?, LivePred?) -> Unit,
    onSegmentState: (String) -> Unit,
    onDiagnostics: (RecognitionDiagnostics?) -> Unit,
    onSpanCaptured: (List<FloatArray>) -> Unit = {},
    captureSignal: () -> Int = { 0 },
    isRunning: () -> Boolean
) {
    val ctx = previewView.context
    val isAsl = language == "ASL"
    val selector = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
    val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
    val analysis = ImageAnalysis.Builder()
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
        // Resolución acotada: a resolución completa MediaPipe procesa pocos FPS en el teléfono
        // y los gestos se pierden entre frames; 640×480 es suficiente para landmarks normalizados.
        .setTargetResolution(android.util.Size(640, 480))
        .build()
    // Aislamiento por lengua/modelo: solo se cargan los modelos del contexto activo.
    var loadError = ""
    fun <T> loadOrNull(block: () -> T): T? = try { block() } catch (e: Exception) { loadError = e.javaClass.simpleName + ": " + (e.message?.take(60) ?: ""); null }
    val dgiModel: IsolatedOnnxModel? = if (!isAsl && modelMode == "DGI156") loadOrNull { ModelRegistry.dgi(ctx) } else null
    val aprModel: IsolatedOnnxModel? = if (!isAsl && modelMode == "AprendoCont") loadOrNull { ModelRegistry.aprendoSpan(ctx) }
        else if (!isAsl && modelMode == "Aprendo") loadOrNull { ModelRegistry.aprendo(ctx) } else null
    val aslModel: IsolatedOnnxModel? = if (isAsl) loadOrNull { ModelRegistry.asl(ctx) } else null
    val aslDynModel: IsolatedOnnxModel? = if (isAsl) loadOrNull { ModelRegistry.aslDyn(ctx) } else null
    val modelStatus = when {
        isAsl && aslModel == null && aslDynModel == null -> "ASL no disponible" + (if (loadError.isNotEmpty()) " ($loadError)" else "")
        isAsl -> "ASL cargado (abecedario + dinámico)"
        modelMode.startsWith("Aprendo") && aprModel == null -> "Modelo $modelMode no disponible" + (if (loadError.isNotEmpty()) " ($loadError)" else "")
        modelMode != "Aprendo" && dgiModel == null -> "Modelo DGI156 no disponible" + (if (loadError.isNotEmpty()) " ($loadError)" else "")
        else -> "$modelMode cargado"
    }
    val segmenter = TemporalSegmenter()
    var processed = 0
    var skipped = 0
    var fpsCount = 0
    var fpsWindowStart = System.currentTimeMillis()
    var fps = 0.0
    var lastMpMs = 0L
    var lastInfMs = 0L
    var lastSegMs = 0L
    var infCount = 0
    var infWindowStart = System.currentTimeMillis()
    var infFps = 0.0
    var lastSegName = "WAITING"
    var lastLm: FrameLandmarks? = null
    var lastLeftSeenMs = 0L
    var lastRightSeenMs = 0L
    // Span acotado por el segmentador: frames SOLO desde el inicio del movimiento
    // hasta el reposo (como los clips segmentados de entrenamiento), sin frames
    // en reposo previos contaminando la entrada del clasificador.
    val spanFrames = mutableListOf<FloatArray>()
    var lastCaptureSignal = 0
    var prevFeat: FloatArray? = null
    var inferencesTotal = 0
    var errorsCount = 0
    var lastError = ""

    fun emitDiagnostics(processing: Boolean) {
        val lm = lastLm
        val nowDiag = System.currentTimeMillis()
        val leftHeld = (lm?.leftPresent == true) || (lastLeftSeenMs > 0 && nowDiag - lastLeftSeenMs <= 1500)
        val rightHeld = (lm?.rightPresent == true) || (lastRightSeenMs > 0 && nowDiag - lastRightSeenMs <= 1500)
        onDiagnostics(
            RecognitionDiagnostics(
                fps = fps, mediaPipeMs = lastMpMs, inferenceMs = lastInfMs,
                framesProcessed = processed, framesSkipped = skipped,
                leftHand = leftHeld, rightHand = rightHeld,
                leftLandmarks = lm?.leftHand?.size?.div(2) ?: 0,
                rightLandmarks = lm?.rightHand?.size?.div(2) ?: 0,
                poseLandmarks = lm?.pose?.size?.div(2) ?: 0,
                segmentState = lastSegName, modelStatus = modelStatus, processing = processing,
                segmentationMs = lastSegMs, inferenceFps = infFps,
                spanFrames = spanFrames.size, inferences = inferencesTotal,
                errorsCount = errorsCount, lastError = lastError
            )
        )
    }

    /** Quita frames sin mano (parpadeos de MediaPipe) antes de clasificar/comparar. */
    fun cleanSpan(frames: List<FloatArray>): List<FloatArray> {
        val cleaned = frames.filterNot { it[44] == 0f && it[89] == 0f }
        return if (cleaned.size >= 8) cleaned else frames
    }

    fun classifySpanFrames(span: List<FloatArray>) {
        val trimmed = span.dropWhile { it[44] == 0f && it[89] == 0f }
            .dropLastWhile { it[44] == 0f && it[89] == 0f }
        if (trimmed.size < 8) return
        val useFrames = cleanSpan(trimmed)
        val infStart = System.nanoTime()
        val x32 = Preprocessing.resample32(useFrames)
        fun predOf(m: IsolatedOnnxModel): LivePred {
            val probs = m.predictSequence(x32)
            val j = probs.indices.maxByOrNull { probs[it] } ?: 0
            val thr = m.config.threshold ?: 0.0
            val st = if (probs[j] >= thr.toFloat()) "PREDICTED" else "ABSTAIN"
            return LivePred(if (st == "PREDICTED") m.vocabulary[j] else null, m.vocabulary[j], probs[j], st)
        }
        val pd = dgiModel?.let { predOf(it) }
        val pa = aprModel?.let { predOf(it) }
        val dynPred = aslDynModel?.let { predOf(it) }
        lastInfMs = (System.nanoTime() - infStart) / 1_000_000
        inferencesTotal++
        infCount++
        val infNow = System.currentTimeMillis()
        if (infNow - infWindowStart >= 1000) {
            infFps = infCount * 1000.0 / maxOf(1L, infNow - infWindowStart)
            infCount = 0; infWindowStart = infNow
        }
        onPredict(pd, pa, null, dynPred)
    }

    analysis.setAnalyzer(executor) { proxy ->
        try {
            if (isRunning()) {
                // proxyToBitmap ya rota a vertical (rotationDegrees); aquí solo se acota
                // el tamaño para que MediaPipe-Holistic no procese a resolución plena.
                val bmpRaw = proxyToBitmap(proxy)
                val longest = maxOf(bmpRaw.width, bmpRaw.height)
                val bmp = if (longest > 640) {
                    val s = 640f / longest
                    Bitmap.createScaledBitmap(
                        bmpRaw,
                        (bmpRaw.width * s).toInt().coerceAtLeast(1),
                        (bmpRaw.height * s).toInt().coerceAtLeast(1),
                        true
                    ).also { if (it !== bmpRaw) bmpRaw.recycle() }
                } else bmpRaw
                val mpStart = System.nanoTime()
                val lm = helper.detect(bmp)
                lastMpMs = (System.nanoTime() - mpStart) / 1_000_000
                lastLm = lm
                if (lm.leftPresent) lastLeftSeenMs = System.currentTimeMillis()
                if (lm.rightPresent) lastRightSeenMs = System.currentTimeMillis()
                onLandmarks(lm)
                // Cámara trasera: compensar espejo MANO/Pose solo para features (el dibujo usa lm crudo).
                val feat = if (!front) {
                    val (ml, mr, mp) = Preprocessing.mirrorForBackCamera(lm.leftHand, lm.rightHand, lm.pose)
                    Preprocessing.frameToBodyrel90(ml, mr, mp)
                } else {
                    Preprocessing.frameToBodyrel90(lm.leftHand, lm.rightHand, lm.pose)
                }
                val energy = if (prevFeat == null) 0.0 else TemporalSegmenter.motionEnergy(listOf(prevFeat!!, feat))
                prevFeat = feat
                synchronized(buffer) {
                    buffer.add(feat)
                    if (buffer.size > 90) buffer.removeAt(0)
                }
                frameCounter[0]++
                processed++; fpsCount++
                val now = System.currentTimeMillis()
                if (now - fpsWindowStart >= 1000) {
                    fps = fpsCount * 1000.0 / maxOf(1L, now - fpsWindowStart)
                    fpsCount = 0; fpsWindowStart = now
                }
                val prevSeg = lastSegName
                val segStart = System.nanoTime()
                val seg = synchronized(segmenter) { segmenter.update(energy) }
                lastSegMs = (System.nanoTime() - segStart) / 1_000_000
                lastSegName = seg.name
                // Span acotado: se abre al entrar en ACTIVE y se cierra en REST.
                if (seg.name == "ACTIVE" && prevSeg != "ACTIVE") spanFrames.clear()
                if (seg.name == "ACTIVE") spanFrames.add(feat)
                // Clasificar ANTES de notificar el estado: la confirmación en REST
                // de la UI usa la predicción de ESTE span, no la de la ventana anterior.
                val isRestTransition = seg.name == "REST" && prevSeg != "REST"
                if (seg.name == "ACTIVE" && spanFrames.size >= 8 && spanFrames.size % 4 == 0) {
                    classifySpanFrames(spanFrames.toList())
                }
                if (isRestTransition) {
                    classifySpanFrames(spanFrames.toList())
                    onSpanCaptured(cleanSpan(spanFrames.toList()))
                }
                // ASL estático desacoplado de la cadencia secuencial: cada 3 frames procesados.
                if (aslModel != null && processed % 3 == 0) {
                    val crop = cropHandSquare(bmp, lm)
                    if (crop != null) {
                        val probsA = aslModel.predictImage(crop)
                        val j = probsA.indices.maxByOrNull { probsA[it] } ?: 0
                        val thrA = (aslModel.config.threshold ?: 0.5).toFloat()
                        val stA = if (probsA[j] >= thrA) "PREDICTED" else "ABSTAIN"
                        onPredict(null, null, LivePred(if (stA == "PREDICTED") aslModel.vocabulary[j] else null, aslModel.vocabulary[j], probsA[j], stA), null)
                    }
                }
                // Respaldo: si el segmentador no se activa (movimiento lento), clasificar el
                // buffer rodante periódicamente cuando hay manos — que siempre pase algo visible.
                if (seg.name != "ACTIVE" && processed % 12 == 0 && (lm.leftPresent || lm.rightPresent)) {
                    val snapFallback = synchronized(buffer) { buffer.toList().takeLast(20) }
                    if (snapFallback.size >= 12) classifySpanFrames(snapFallback)
                }
                // Captura manual (Práctica): clasifica el buffer actual y entrega el span para DTW.
                val cs = captureSignal()
                if (cs != lastCaptureSignal) {
                    lastCaptureSignal = cs
                    val snap = synchronized(buffer) { buffer.toList() }
                    if (snap.size >= 8) {
                        classifySpanFrames(snap)
                        onSpanCaptured(cleanSpan(snap))
                    }
                }
                onSegmentState(seg.name)
                emitDiagnostics(processing = true)
            } else {
                skipped++
                if (skipped % 30 == 0) emitDiagnostics(processing = false)
            }
        } catch (e: Exception) {
            // Errores visibles en diagnóstico (nunca tragados en silencio: una
            // excepción aquí dejaba la cámara "viva" pero sin reconocimiento).
            errorsCount++
            lastError = e.javaClass.simpleName + ": " + (e.message?.take(70) ?: "")
            try { emitDiagnostics(processing = isRunning()) } catch (_: Exception) { }
        } finally {
            proxy.close()
        }
    }
    fun tryBindOnce(): Boolean {
        val owner = previewView.context as? androidx.lifecycle.LifecycleOwner ?: return false
        if (!owner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.STARTED)) return false
        return try {
            provider.unbindAll()
            try {
                provider.bindToLifecycle(owner, selector, preview, analysis)
            } catch (_: IllegalArgumentException) {
                val alt = if (front) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                provider.bindToLifecycle(owner, alt, preview, analysis)
            }
            true
        } catch (e: Exception) {
            lastError = "bind cámara: " + e.javaClass.simpleName
            errorsCount++
            false
        }
    }
    if (!tryBindOnce()) {
        // Reintento tras 350 ms: al voltear de cámara, el rebinding inmediato puede
        // fallar transitoriamente y dejar la pantalla sin procesador (antes: pantalla muerta).
        previewView.postDelayed({ tryBindOnce() }, 350)
    }
}

private fun proxyToBitmap(proxy: ImageProxy): Bitmap {
    val plane = proxy.planes[0]
    val buffer = plane.buffer
    val rowStride = plane.rowStride
    val tightRow = proxy.width * 4
    val bytes = ByteArray(tightRow * proxy.height)
    if (rowStride == tightRow) {
        val dup = buffer.duplicate()
        dup.get(bytes)
    } else {
        // Copia fila a fila respetando el padding del plano: sin esto, un
        // rowStride mayor produciría una imagen corrupta (preview OK, pero
        // MediaPipe no detectaría nada).
        val dup = buffer.duplicate()
        for (y in 0 until proxy.height) {
            dup.position(y * rowStride)
            dup.get(bytes, y * tightRow, tightRow)
        }
    }
    val bmp = Bitmap.createBitmap(proxy.width, proxy.height, Bitmap.Config.ARGB_8888)
    bmp.copyPixelsFromBuffer(java.nio.ByteBuffer.wrap(bytes))
    val rot = proxy.imageInfo.rotationDegrees
    if (rot != 0) {
        val m = android.graphics.Matrix().apply { postRotate(rot.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }
    return bmp
}

private fun cropHandSquare(src: Bitmap, lm: FrameLandmarks): FloatArray? {
    val hands = listOfNotNull(lm.leftHand, lm.rightHand)
    if (hands.isEmpty()) return null
    val xs = hands.flatMap { h -> (0 until h.size / 2).map { h[it * 2] } }
    val ys = hands.flatMap { h -> (0 until h.size / 2).map { h[it * 2 + 1] } }
    val w = src.width; val hgt = src.height
    val cx = xs.average() * w; val cy = ys.average() * hgt
    val side = max(((xs.maxOrNull() ?: 0f) - (xs.minOrNull() ?: 0f)) * max(w, hgt) * 1.65f,
        ((ys.maxOrNull() ?: 0f) - (ys.minOrNull() ?: 0f)) * max(w, hgt) * 1.65f).toInt().coerceAtLeast(24)
    val canvas = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
    val c = android.graphics.Canvas(canvas)
    c.drawColor(android.graphics.Color.BLACK)
    val x0 = (cx - side / 2).toInt(); val y0 = (cy - side / 2).toInt()
    val paint = android.graphics.Paint()
    c.drawBitmap(src, x0.toFloat(), y0.toFloat(), paint)
    val scaled = Bitmap.createScaledBitmap(canvas, 32, 32, true)
    val out = FloatArray(32 * 32)
    val pixels = IntArray(32 * 32)
    scaled.getPixels(pixels, 0, 32, 0, 0, 32, 32)
    for (i in pixels.indices) {
        val px = pixels[i]
        out[i] = (0.299f * ((px shr 16) and 0xFF) + 0.587f * ((px shr 8) and 0xFF) + 0.114f * (px and 0xFF)) / 255f
    }
    return out
}
