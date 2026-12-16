package com.lspconnect.ui

import android.net.Uri
import android.widget.VideoView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.lspconnect.CameraMark
import com.lspconnect.TopBar
import com.lspconnect.CheckMark
import com.lspconnect.PlayMark
import com.lspconnect.RefreshMark
import com.lspconnect.TrashMark
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.PracticeRecord
import com.lspconnect.data.Prefs
import com.lspconnect.data.SignEntry
import com.lspconnect.data.SignLibraryRepository
import com.lspconnect.data.filterSignEntries
import com.lspconnect.linguistic.GlossPlanner
import com.lspconnect.ml.PersonalModels
import com.lspconnect.ml.Preprocessing
import com.lspconnect.ml.ReferenceSequences
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun PracticeScreen(
    language: String,
    initialEntry: SignEntry? = null,
    onBack: () -> Unit,
    onOpenLibrary: () -> Unit
) {
    val context = LocalContext.current
    val isAsl = language == "ASL"
    val languageId = if (isAsl) "asl-US" else "lsp-PE"
    var entries by remember(language) { mutableStateOf<List<SignEntry>>(emptyList()) }
    var favorites by remember(language) { mutableStateOf<List<SignEntry>>(emptyList()) }
    var target by remember(language, initialEntry?.id) { mutableStateOf(initialEntry) }
    var loading by remember(language) { mutableStateOf(true) }
    var showPicker by remember { mutableStateOf(false) }

    var running by remember(language) { mutableStateOf(true) }
    var facingFront by remember { mutableStateOf(Prefs.cameraFacing(context) != "BACK") }
    var clearSignal by remember { mutableIntStateOf(0) }
    var captureSignal by remember { mutableIntStateOf(0) }
    var primary by remember(language) { mutableStateOf<LivePred?>(null) }
    var prevTop by remember { mutableStateOf("") }
    var stableRun by remember { mutableIntStateOf(0) }
    var segmentState by remember { mutableStateOf("WAITING") }
    var diag by remember { mutableStateOf<RecognitionDiagnostics?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var attempts by remember { mutableIntStateOf(0) }
    var correctCount by remember { mutableIntStateOf(0) }
    var lastSpan by remember { mutableStateOf<List<FloatArray>>(emptyList()) }
    var comparisonText by remember { mutableStateOf<String?>(null) }
    var personalCount by remember { mutableIntStateOf(0) }
    var predDynPractice by remember { mutableStateOf<LivePred?>(null) }
    var personalSamples by remember { mutableStateOf<List<FloatArray>>(emptyList()) }
    var selectedSample by remember { mutableIntStateOf(0) }
    var sampleInfo by remember { mutableStateOf<String?>(null) }
    var showDeleteConfirm by remember { mutableStateOf(false) }
    var personalMatch by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            ReferenceSequences.preload(context.applicationContext)
            PersonalModels.count(context.applicationContext, "__warmup__")
        }
    }
    LaunchedEffect(target?.id) {
        val t = target
        personalCount = if (t != null) withContext(Dispatchers.IO) {
            PersonalModels.count(context.applicationContext, PersonalModels.keyOf(t.languageId, t.datasets.firstOrNull() ?: "LSP", t.gloss))
        } else 0
    }
    LaunchedEffect(target?.id, personalCount) {
        val t = target
        personalSamples = if (t != null) withContext(Dispatchers.IO) {
            PersonalModels.samplesOf(
                context.applicationContext,
                PersonalModels.keyOf(t.languageId, t.datasets.firstOrNull() ?: "LSP", t.gloss)
            )
        } else emptyList()
        if (selectedSample >= personalSamples.size) selectedSample = (personalSamples.size - 1).coerceAtLeast(0)
    }
    LaunchedEffect(selectedSample, personalSamples, target?.id) {
        val t = target
        val flat = personalSamples.getOrNull(selectedSample)
        sampleInfo = if (t == null || flat == null) null else withContext(Dispatchers.IO) {
            val key = PersonalModels.keyOf(t.languageId, t.datasets.firstOrNull() ?: "LSP", t.gloss)
            val frames = (0 until 32).map { flat.sliceArray(it * 90 until (it + 1) * 90) }
            val cen = PersonalModels.centroidFrames(context.applicationContext, key)
            val dCen = cen?.let { ReferenceSequences.dtwDistance(frames, it) }
            val ref = ReferenceSequences.get(t.languageId, t.datasets, t.gloss)
            val dRef = ref?.let { ReferenceSequences.dtwDistance(frames, it) }
            val ts = PersonalModels.timestampsOf(context.applicationContext, key).getOrNull(selectedSample)
            val dateStr = ts?.let {
                java.text.SimpleDateFormat("dd/MM/yyyy HH:mm", java.util.Locale("es", "PE")).format(java.util.Date(it))
            } ?: "fecha no registrada"
            buildString {
                append("Ejemplo ${selectedSample + 1} de ${personalSamples.size} · $dateStr\n")
                append("32 frames remuestreados de tu captura (bodyrel90)\n")
                if (dCen != null) append("Distancia a tu centroide personal: ${"%.3f".format(dCen)} (menor = más consistente contigo)\n")
                if (dRef != null) append("Distancia a la referencia del dataset: ${"%.3f".format(dRef)} (menor = más parecida a la referencia)")
                else append("Sin referencia del dataset para esta glosa en el paquete")
            }
        }
    }

    LaunchedEffect(language) {
        loading = true
        val loaded = withContext(Dispatchers.IO) { SignLibraryRepository.forLanguage(context, languageId) }
        val favIds = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().favoriteIds() }.toSet()
        entries = loaded
        favorites = loaded.filter { it.id in favIds }
        if (target == null) {
            target = loaded.firstOrNull { it.id in favIds && it.inModel && it.hasVisualReference }
                ?: loaded.firstOrNull { it.inModel && it.hasVisualReference }
                ?: loaded.firstOrNull { it.inModel }
                ?: loaded.firstOrNull()
        }
        attempts = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().practiceCount() }
        correctCount = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().practiceCorrectCount() }
        loading = false
    }

    fun nextFrom(candidates: List<SignEntry>) {
        if (candidates.isEmpty()) { message = "No hay señas en esta categoría."; return }
        val idx = candidates.indexOfFirst { it.id == target?.id }
        target = candidates[(idx + 1).mod(candidates.size)]
        primary = null; prevTop = ""; stableRun = 0; message = null
        clearSignal++
    }

    fun registerAttempt() {
        val t = target
        val p = primary
        if (t == null) { message = "Selecciona primero una seña de práctica."; return }
        if (!t.inModel) {
            message = "Esta seña no está en el modelo activo: puedes ver su referencia, pero no se registra como intento evaluable."
            return
        }
        if (p == null) { message = "Aún no hay predicción del modelo. Activa la cámara y realiza la seña."; return }
        val correct = p.status == "PREDICTED" && p.label != null &&
            GlossPlanner.stripAccents(p.label).uppercase() == GlossPlanner.stripAccents(t.gloss).uppercase()
        // Comparación temporal DTW contra la secuencia de referencia real (mismo espacio bodyrel90).
        var dtwText: String? = null
        val span = lastSpan
        if (span.size >= 3) {
            val refFrames = ReferenceSequences.get(t.languageId, t.datasets, t.gloss)
            if (refFrames != null) {
                val flat = Preprocessing.resample32(span)
                val userFrames = (0 until 32).map { flat.sliceArray(it * 90 until (it + 1) * 90) }
                val dist = ReferenceSequences.dtwDistance(userFrames, refFrames)
                dtwText = "Distancia DTW a la referencia: ${"%.3f".format(dist)} (menor = más similar; métrica experimental, sin puntuación de dominio) · tu span: ${span.size} frames"
            } else {
                dtwText = "Tu span capturado: ${span.size} frames · sin secuencia de referencia de landmarks para esta glosa en el paquete"
            }
        } else {
            dtwText = "Captura un span completo (movimiento y reposo) para comparar con la referencia."
        }
        comparisonText = dtwText
        CoroutineScope(Dispatchers.IO).launch {
            AppDatabase.get(context).libraryDao().addPractice(
                PracticeRecord(
                    timestampMs = System.currentTimeMillis(), signId = t.id, languageId = t.languageId,
                    gloss = t.gloss, predicted = p.label ?: p.forced, correct = correct
                )
            )
            withContext(Dispatchers.Main) {
                attempts++; if (correct) correctCount++
                message = (if (correct) "El modelo reconoció: ${p.forced}. Intento registrado."
                else "El modelo indicó: ${p.forced} (${p.status}). La meta era ${t.gloss}. Intento registrado sin coincidencia.") +
                    (dtwText?.let { "\n$it" } ?: "")
            }
        }
    }

    Column(modifier = Modifier.fillMaxSize().background(Color(0xFFF7F9FB))) {
        TopBar("Practicar", language, onBack)
        Column(
            modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(14.dp)
        ) {
            val t = target
            if (loading) {
                Text("Cargando ejercicios…", color = Color(0xFF63778A))
            } else if (t == null) {
                Text("No hay señas disponibles en la biblioteca para practicar.", color = Color(0xFFC62828))
            } else {
                Text("Seña meta", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Color(0xFF63778A))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(t.gloss, fontSize = 26.sp, fontWeight = FontWeight.Bold, color = Navy, modifier = Modifier.weight(1f))
                    OutlinedButton(onClick = { showPicker = true }) { Text("Cambiar seña") }
                }
                Text("${t.datasets.joinToString(" · ")} · ${t.languageId}", fontSize = 12.sp, color = Color(0xFF63778A))
                Text("Entrenamiento personal: usas los modelos exportados; no reentrena los modelos científicos en el teléfono.", fontSize = 11.sp, color = Color(0xFF8A9BAE))
                if (!t.inModel) {
                    Text(
                        "Material de aprendizaje disponible; reconocimiento automático no disponible (esta clase no está en el modelo activo).",
                        fontSize = 12.sp, color = Color(0xFFC62828)
                    )
                }
                Spacer(Modifier.height(8.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Tu cámara", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = Navy, modifier = Modifier.weight(1f))
                    Button(onClick = { running = !running }, colors = ButtonDefaults.buttonColors(containerColor = if (running) Color(0xFFC62828) else Navy)) {
                        Text(if (running) "Detener cámara" else "Activar cámara")
                    }
                }
                Spacer(Modifier.height(6.dp))
                RecognitionCameraView(
                    language = language,
                    modelMode = Prefs.lspModel(context),
                    isRunning = { running },
                    facingFront = facingFront,
                    onFacingChange = { changed ->
                        facingFront = changed
                        Prefs.setCameraFacing(context, if (changed) "FRONT" else "BACK")
                    },
                    onPredict = { d, a, s, dyn ->
                        if (dyn != null) predDynPractice = dyn
                        // ASL: manda el dinámico (misma regla que Reconocer); ver aslWinnerLabel.
                        val win = if (isAsl) aslWinnerLabel(predDynPractice, s) else null
                        val p = when {
                            isAsl && win != null -> LivePred(win.first, win.first, win.second, "PREDICTED")
                            isAsl -> s
                            Prefs.lspModel(context).startsWith("Aprendo") -> a
                            else -> d
                        }
                        primary = p
                        val f = p?.forced ?: ""
                        if (f.isNotEmpty() && f == prevTop) stableRun++ else { prevTop = f; stableRun = 1 }
                    },
                    onSegmentState = { segmentState = it },
                    onDiagnostics = { diag = it },
                    onSpanCaptured = { span ->
                        lastSpan = span
                        if (span.size >= 8) {
                            val flat = Preprocessing.resample32(span)
                            val near = PersonalModels.nearest(context.applicationContext, flat)
                            personalMatch = near?.let { "Tu modelo personal: ${it.first} (distancia ${"%.3f".format(it.second)}; solo tus muestras)" }
                        }
                    },
                    captureSignal = { captureSignal },
                    clearSignal = clearSignal,
                    modifier = Modifier.fillMaxWidth().height(300.dp)
                )
                if (!facingFront) {
                    Text(
                        "Cámara trasera: compensación de espejo aplicada (experimental).",
                        fontSize = 11.sp, color = Color(0xFF63778A), modifier = Modifier.padding(top = 4.dp)
                    )
                }
                val pNow = primary
                val liveOk = target != null && pNow != null && pNow.label != null &&
                    GlossPlanner.stripAccents(pNow.label!!).uppercase() == GlossPlanner.stripAccents(target!!.gloss).uppercase() && pNow.conf >= 0.30f
                val liveBad = !liveOk && pNow != null && pNow.conf >= 0.30f && diag != null && (diag!!.leftHand || diag!!.rightHand)
                Box(
                    modifier = Modifier.fillMaxWidth().background(
                        if (liveOk) Color(0xFF00C853) else if (liveBad) Color(0xFFC62828) else Color(0xFF607D8B),
                        RoundedCornerShape(14.dp)
                    ).padding(12.dp)
                ) {
                    Text(when {
                        !running -> "● Cámara apagada — enciéndela para practicar"
                        liveOk -> "✓ CORRECTO — ${pNow?.label} (${"%.0f".format((pNow?.conf ?: 0f) * 100)}%)"
                        liveBad -> "✗ Muy bajo — predicción: ${pNow?.forced} (${"%.0f".format((pNow?.conf ?: 0f) * 100)}%) · meta: ${target?.gloss}"
                        pNow != null && pNow.conf > 0f -> "● Baja confianza — ${pNow.forced} (${"%.0f".format(pNow.conf * 100)}%) · meta: ${target?.gloss}"
                        else -> "● Esperando tu seña — meta: ${target?.gloss}"
                    }, color = Color.White, fontSize = 15.sp, fontWeight = FontWeight.Bold)
                }
                        Spacer(Modifier.height(6.dp))
                        OutlinedButton(onClick = {
                            captureSignal++
                            message = "Capturando… realiza la seña con las manos bien visibles y manténla un momento."
                        }, modifier = Modifier.fillMaxWidth()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CameraMark(Modifier.size(21.dp), tint = Navy)
                                Spacer(Modifier.width(8.dp))
                                Text("Capturar mi seña")
                            }
                        }
                        Spacer(Modifier.height(6.dp))
                        OutlinedButton(onClick = {
                            val t2 = target
                            if (t2 == null || lastSpan.size < 8) {
                                message = "Primero captura tu seña con el botón anterior (manos visibles, movimiento completo)."
                            } else {
                                val flat = Preprocessing.resample32(lastSpan)
                                val key = PersonalModels.keyOf(t2.languageId, t2.datasets.firstOrNull() ?: "LSP", t2.gloss)
                                val n = PersonalModels.addSample(context.applicationContext, key, flat)
                                personalCount = n
                                selectedSample = (n - 1).coerceAtLeast(0)
                                message = "Ejemplo guardado en tu modelo personal (${t2.gloss}: $n muestra(s)). La app lo usará para reconocerte a ti."
                            }
                        }, modifier = Modifier.fillMaxWidth()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CheckMark(Modifier.size(20.dp), tint = Navy)
                                Spacer(Modifier.width(8.dp))
                                Text("Guardar ejemplo ($personalCount)")
                            }
                        }
                        Spacer(Modifier.height(6.dp))
                Spacer(Modifier.height(6.dp))
                ReferenceMedia(entry = t)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { nextFrom(entries.filter { it.inModel }) }, modifier = Modifier.weight(1f)) { Text("Reconocible", fontSize = 12.sp) }
                    OutlinedButton(onClick = { nextFrom(favorites.filter { it.inModel }) }, modifier = Modifier.weight(1f)) { Text("Favoritos", fontSize = 12.sp) }
                    OutlinedButton(onClick = { nextFrom(entries.filter { it.inModel && it.hasVisualReference }) }, modifier = Modifier.weight(1f)) { Text("Con referencia", fontSize = 12.sp) }
                }
                Spacer(Modifier.height(8.dp))
                Spacer(Modifier.height(8.dp))
                Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = Color.White), modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(10.dp)) {
                        val p = primary
                        Text(
                            "Resultado: " + when {
                                !running -> "cámara apagada."
                                diag?.modelStatus?.contains("no disponible") == true -> "modelo no disponible."
                                p == null -> "esperando detección de manos…"
                                p.status == "PREDICTED" && stableRun >= 2 -> "${p.label} (${"%.0f".format(p.conf * 100)}%)"
                                p.status == "PREDICTED" -> "${p.label} (inestable)"
                                else -> "sin reconocimiento suficiente (sugerencia: ${p.forced}, ${"%.0f".format(p.conf * 100)}%)"
                            },
                            fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = Navy
                        )
                        if (message != null) Text(message!!, fontSize = 12.sp, color = Color(0xFF0F766E))
                        if (diag != null) Text(
                            "Span: ${diag!!.spanFrames} frames · Inferencias: ${diag!!.inferences} · Errores: ${diag!!.errorsCount}" + (if (diag!!.lastError.isNotEmpty()) " (${diag!!.lastError})" else ""),
                            fontSize = 11.sp, color = Color(0xFF8A9BAE)
                        )
                        if (comparisonText != null) Text(comparisonText!!, fontSize = 11.sp, color = Color(0xFF33475B))
                        if (personalMatch != null) Text(personalMatch!!, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = Color(0xFF0F766E))
                        if (diag != null) Text(
                            "Manos detectadas ahora: izquierda ${if (diag!!.leftHand) "sí" else "no"} · derecha ${if (diag!!.rightHand) "sí" else "no"} · landmarks pose ${diag!!.poseLandmarks}",
                            fontSize = 11.sp, color = Color(0xFF63778A)
                        )
                        Text(
                            "Seg. $segmentState · Intentos $attempts · OK $correctCount",
                            fontSize = 11.sp, color = Color(0xFF8A9BAE)
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(onClick = ::registerAttempt, modifier = Modifier.weight(1f), colors = ButtonDefaults.buttonColors(containerColor = Navy)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    PlayMark(Modifier.size(17.dp), tint = Color.White)
                                    Spacer(Modifier.width(6.dp))
                                    Text("Registrar")
                                }
                            }
                            OutlinedButton(onClick = {
                                clearSignal++; primary = null; prevTop = ""; stableRun = 0; message = null
                                lastSpan = emptyList(); comparisonText = null
                            }, modifier = Modifier.weight(1f)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    RefreshMark(Modifier.size(18.dp), tint = Navy)
                                    Spacer(Modifier.width(6.dp))
                                    Text("Reintentar")
                                }
                            }
                        }
                    }
                }
                Spacer(Modifier.height(10.dp))
                        if (personalSamples.isNotEmpty()) {
                            Spacer(Modifier.height(10.dp))
                            Text("Mis ejemplos guardados de \u201C${target?.gloss}\u201D (${personalSamples.size})", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = Navy)
                            Spacer(Modifier.height(6.dp))
                            Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                personalSamples.indices.forEach { i ->
                                    OutlinedButton(
                                        onClick = { selectedSample = i },
                                        colors = if (i == selectedSample) ButtonDefaults.buttonColors(containerColor = Turquoise)
                                        else ButtonDefaults.outlinedButtonColors(contentColor = Navy)
                                    ) { Text("Ejemplo ${i + 1}") }
                                }
                            }
                            val selFlat = personalSamples.getOrNull(selectedSample)
                            if (selFlat != null) {
                                val selFrames = remember(selFlat) { (0 until 32).map { selFlat.sliceArray(it * 90 until (it + 1) * 90) } }
                                Spacer(Modifier.height(8.dp))
                                LandmarkSequencePlayer(
                                    frames = selFrames,
                                    sourceLabel = "Tu ejemplo guardado \u00B7 esqueleto de tu captura (bodyrel90, 32 frames) \u2014 no es un v\u00EDdeo",
                                    modifier = Modifier.fillMaxWidth(),
                                    canvasHeightDp = 190
                                )
                                if (sampleInfo != null) Text(sampleInfo!!, fontSize = 12.sp, color = Color(0xFF33475B), modifier = Modifier.padding(top = 6.dp))
                                Spacer(Modifier.height(8.dp))
                                OutlinedButton(onClick = { showDeleteConfirm = true }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFC62828))) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        TrashMark(Modifier.size(19.dp), tint = Color(0xFFC62828))
                                        Spacer(Modifier.width(8.dp))
                                        Text("Eliminar")
                                    }
                                }
                            }
                        }
            }
            Spacer(Modifier.height(16.dp))
        }
    }

    if (showDeleteConfirm) {
        androidx.compose.material3.AlertDialog(
            onDismissRequest = { showDeleteConfirm = false },
            title = { Text("Eliminar ejemplo ${selectedSample + 1}") },
            text = { Text("Se borrará de tu modelo personal en este teléfono. Tus demás ejemplos quedan intactos.") },
            confirmButton = {
                TextButton(onClick = {
                    val t3 = target
                    if (t3 != null) {
                        val keyD = PersonalModels.keyOf(t3.languageId, t3.datasets.firstOrNull() ?: "LSP", t3.gloss)
                        val n = PersonalModels.removeSample(context.applicationContext, keyD, selectedSample)
                        personalCount = n
                        selectedSample = (n - 1).coerceAtLeast(0)
                        message = "Ejemplo eliminado. Te quedan $n muestra(s) de ${t3.gloss} en tu modelo personal."
                    }
                    showDeleteConfirm = false
                }) { Text("Eliminar", color = Color(0xFFC62828)) }
            },
            dismissButton = { TextButton(onClick = { showDeleteConfirm = false }) { Text("Cancelar") } }
        )
    }

    if (showPicker) {
        PracticePickerDialog(
            entries = entries,
            onDismiss = { showPicker = false },
            onSelect = { e ->
                target = e; showPicker = false; primary = null; prevTop = ""; stableRun = 0; message = null; clearSignal++
            }
        )
    }
}

@Composable
private fun ReferenceMedia(entry: SignEntry) {
    val context = LocalContext.current
    var videoViewRef by remember(entry.id) { mutableStateOf<VideoView?>(null) }
    val imageBitmap by produceState<android.graphics.Bitmap?>(null, entry.id) {
        value = withContext(Dispatchers.IO) {
            val paths = mutableListOf<String>()
            if (entry.hasImage && entry.imageFile != null) paths += "asl_letters/${entry.imageFile}"
            paths += "asl_dyn_thumbs/${entry.gloss}.jpg"
            paths.firstNotNullOfOrNull { path ->
                try { context.assets.open(path).use { android.graphics.BitmapFactory.decodeStream(it) } }
                catch (_: Exception) { null }
            }
        }
    }
    val videoPath by produceState<File?>(null, entry.id) {
        value = if (entry.hasVideoInApp && entry.videoFile != null) {
            withContext(Dispatchers.IO) {
                try {
                    val names = context.assets.list("signs")?.toSet() ?: emptySet()
                    if (entry.videoFile in names) {
                        val tmp = File(context.cacheDir, entry.videoFile)
                        if (!tmp.exists()) context.assets.open("signs/${entry.videoFile}").use { input -> tmp.outputStream().use { input.copyTo(it) } }
                        tmp
                    } else null
                } catch (_: Exception) { null }
            }
        } else null
    }
    val refFrames by produceState<List<FloatArray>?>(null, entry.id) {
        value = withContext(Dispatchers.IO) {
            ReferenceSequences.preload(context.applicationContext)
            ReferenceSequences.get(entry.languageId, entry.datasets, entry.gloss)
        }
    }
    val showRef = imageBitmap == null && videoPath == null && refFrames != null
    Box(
        modifier = Modifier.fillMaxWidth().height(if (showRef) 205.dp else if (videoPath != null) 150.dp else 84.dp)
            .background(Color(0xFFE8EEF4), RoundedCornerShape(16.dp))
            .border(2.dp, Turquoise, RoundedCornerShape(16.dp)),
        contentAlignment = Alignment.Center
    ) {
        when {
            imageBitmap != null -> Image(
                bitmap = imageBitmap!!.asImageBitmap(), contentDescription = "Referencia ${entry.gloss}",
                modifier = Modifier.fillMaxSize().padding(8.dp), contentScale = ContentScale.Fit
            )
            videoPath != null -> AndroidView(
                factory = { ctx -> VideoView(ctx).also { vv -> videoViewRef = vv } },
                update = { vv ->
                    val path = videoPath!!.absolutePath
                    if (vv.tag != path) { vv.setTag(path); vv.setVideoURI(Uri.fromFile(videoPath!!)) }
                },
                modifier = Modifier.fillMaxSize()
            )
            refFrames != null -> LandmarkSequencePlayer(
                frames = refFrames!!,
                sourceLabel = "Referencia reconstruida desde landmarks reales (bodyrel90) · ${entry.id}",
                modifier = Modifier.fillMaxSize().padding(6.dp),
                compact = true, canvasHeightDp = 118
            )
            else -> Text(
                if (entry.hasVisualReference) "La referencia está marcada pero el archivo no está incluido."
                else "Sin referencia visual incluida: practica con el nombre de la seña y el modelo.",
                color = Color(0xFF63778A), fontSize = 13.sp, modifier = Modifier.padding(14.dp)
            )
        }
        if (videoPath != null) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.align(Alignment.BottomCenter).padding(6.dp)
            ) {
                OutlinedButton(onClick = { videoViewRef?.start() }) { Text("Ver", fontSize = 12.sp) }
                OutlinedButton(onClick = { videoViewRef?.pause() }) { Text("Pausar", fontSize = 12.sp) }
                OutlinedButton(onClick = { videoViewRef?.seekTo(0); videoViewRef?.start() }) { Text("Repetir", fontSize = 12.sp) }
            }
        }
    }
}

@Composable
private fun PracticePickerDialog(entries: List<SignEntry>, onDismiss: () -> Unit, onSelect: (SignEntry) -> Unit) {
    var q by remember { mutableStateOf("") }
    var onlyModel by remember { mutableStateOf(true) }
    val filtered = remember(entries, q, onlyModel) { filterSignEntries(entries, q, onlyInModel = onlyModel) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Seleccionar seña") },
        text = {
            Column {
                OutlinedTextField(value = q, onValueChange = { q = it }, placeholder = { Text("Buscar glosa…") }, singleLine = true)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    TextButton(onClick = { onlyModel = !onlyModel }) {
                        Text(if (onlyModel) "● Solo reconocibles (en modelo)" else "○ Solo reconocibles (en modelo)")
                    }
                }
                LazyColumn(modifier = Modifier.height(320.dp)) {
                    items(filtered.take(400), key = { it.id }) { e ->
                        TextButton(onClick = { onSelect(e) }, modifier = Modifier.fillMaxWidth()) {
                            Text(
                                "${e.gloss}" + (if (e.hasVisualReference) " · media" else "") + (if (e.inModel) " · en modelo" else ""),
                                color = Navy, modifier = Modifier.fillMaxWidth()
                            )
                        }
                    }
                    if (filtered.isEmpty()) item { Text("Sin resultados.", color = Color(0xFF63778A)) }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Cerrar") } }
    )
}
