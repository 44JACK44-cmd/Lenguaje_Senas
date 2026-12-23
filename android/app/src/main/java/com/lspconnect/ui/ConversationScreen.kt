package com.lspconnect.ui

import android.content.Intent
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.lspconnect.CameraMark
import com.lspconnect.CheckMark
import com.lspconnect.PauseMark
import com.lspconnect.PlayMark
import com.lspconnect.SpeakerMark
import com.lspconnect.TopBar
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.HistoryEntry
import com.lspconnect.data.Prefs
import com.lspconnect.linguistic.GlossPlanner
import com.lspconnect.linguistic.TranslationManager
import com.lspconnect.recognition.SignSequenceManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.util.Locale

data class ConvMessage(val role: String, val text: String, val glosses: List<String>, val detail: String, val ts: Long)

/**
 * Conversación continua bidireccional (V4): la cámara y el reconocimiento no se
 * detienen entre señas. Las glosas confirmadas forman el turno «provisional»;
 * «Confirmar turno» lo cierra y lo guarda. La traducción a español usa
 * TranslationManager (hoy NO DISPONIBLE, sin concatenación disfrazada).
 * El turno en español se introduce por texto/voz y se planifica a clips reales
 * (LSP) o deletreo (ASL) con lo faltante marcado.
 */
@Composable
fun ConversationScreen(onBack: () -> Unit, language: String = "LSP", onOpenEsSigns: () -> Unit) {
    val isAsl = language == "ASL"
    val context = LocalContext.current
    val planner = remember { GlossPlanner(context) }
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
    var clearSignal by remember { mutableIntStateOf(0) }
    var captureSignal by remember { mutableIntStateOf(0) }
    var confirmedFlash by remember { mutableStateOf<String?>(null) }
    var lastConf by remember { mutableStateOf(0f) }

    val seqManager = remember { SignSequenceManager() }
    var sequence by remember { mutableStateOf<List<String>>(emptyList()) }
    var messages by remember { mutableStateOf<List<ConvMessage>>(emptyList()) }
    var inputText by remember { mutableStateOf("") }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var lastTranslationMs by remember { mutableStateOf<Long?>(null) }

    val offline = remember { Prefs.offlineMode(context) }
    val provider = remember { Prefs.aiProvider(context) }
    val remoteConsent = remember { Prefs.remoteConsent(context) }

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

    fun primaryPred(): LivePred? = when {
        isAsl -> predAsl
        modelMode.startsWith("Aprendo") -> predApr
        else -> predDgi
    }

    fun modelIdForHistory(): String = when {
        isAsl -> "conversacion_asl"
        modelMode == "AprendoCont" -> "conversacion_aprendo_span"
        modelMode == "Aprendo" -> "conversacion_aprendo"
        else -> "conversacion_dgi156"
    }

    fun saveTurn() {
        val glosses = seqManager.items
        if (glosses.isEmpty()) { errorMsg = "Aún no hay señas confirmadas en este turno."; return }
        val t0 = System.nanoTime()
        val tr = TranslationManager.translateConfirmedSequence(glosses)
        lastTranslationMs = (System.nanoTime() - t0) / 1_000_000
        val text = glosses.joinToString(" ")
        messages = messages + ConvMessage(
            role = "SIGN", text = text, glosses = glosses,
            detail = "Traducción: ${tr.status.name.lowercase()} (no disponible) · ${modelIdForHistory()}",
            ts = System.currentTimeMillis()
        )
        CoroutineScope(Dispatchers.IO).launch {
            AppDatabase.get(context).historyDao().insert(
                HistoryEntry(timestampMs = System.currentTimeMillis(), direction = "SENAS_ES",
                    model = modelIdForHistory(), text = text, confidence = lastConf)
            )
        }
        synchronized(seqManager) { seqManager.clear() }
        sequence = emptyList(); confirmedFlash = null; errorMsg = null
    }

    fun sendSpanish() {
        val text = inputText.trim()
        if (text.isBlank()) { errorMsg = "Escribe o dicta un mensaje en español primero."; return }
        val (detail, glosses) = if (isAsl) {
            val accent = mapOf('Á' to 'A', 'É' to 'E', 'Í' to 'I', 'Ó' to 'O', 'Ú' to 'U', 'Ü' to 'U', 'Ñ' to 'N')
            val normalized = text.uppercase().map { accent[it] ?: it }.joinToString("")
            val wordMap = mapOf(
                "HOLA" to "HELLO", "GRACIAS" to "THANKYOU", "SI" to "YES", "YES" to "YES",
                "NO" to "NO", "PERDON" to "SORRY", "HELLO" to "HELLO", "THANKYOU" to "THANKYOU", "SORRY" to "SORRY"
            )
            val toks = mutableListOf<String>()
            normalized.split(Regex("[^A-Z]+")).filter { it.isNotBlank() }.forEach { w ->
                val mapped = wordMap[w]
                if (mapped != null) toks += mapped else w.forEach { ch -> if (ch in 'A'..'Z') toks += ch.toString() }
            }
            ("ASL: " + toks.joinToString(" ")) to toks
        } else {
            val steps = planner.plan(text)
            val d = steps.joinToString("  ") { if (it.available) it.gloss else it.gloss + " (sin media)" }
            d to steps.map { it.gloss }
        }
        messages = messages + ConvMessage("ES", text, glosses, detail, System.currentTimeMillis())
        CoroutineScope(Dispatchers.IO).launch {
            AppDatabase.get(context).historyDao().insert(
                HistoryEntry(timestampMs = System.currentTimeMillis(), direction = "ES_SENAS",
                    model = if (isAsl) "conversacion_es_asl" else "conversacion_es", text = text)
            )
        }
        inputText = ""; errorMsg = null
    }

    val voiceLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == android.app.Activity.RESULT_OK) {
            val heard = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
            if (!heard.isNullOrBlank()) inputText = heard else errorMsg = "No se escuchó texto. Inténtalo de nuevo."
        } else {
            errorMsg = "No se pudo reconocer la voz en este dispositivo."
        }
    }

    val scale = Prefs.textScale(context)
    Column(modifier = Modifier.fillMaxSize().background(Color(0xFF0D141B))) {
        TopBar("Conversación", language, onBack, dark = true)
        if (!isAsl) {
            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 14.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Modelo LSP:", fontSize = 13.sp, color = Color(0xFFA7B8C6))
                listOf("DGI156" to "DGI156", "Aprendo" to "Aprendo", "AprendoCont" to "Aprendo continuo (exp.)").forEach { (mode, label) ->
                    OutlinedButton(onClick = {
                        modelMode = mode; Prefs.setLspModel(context, mode)
                        predDgi = null; predApr = null; stableTop = null; prevTop = ""; stableRun = 0; clearSignal++
                    }, colors = ButtonDefaults.outlinedButtonColors(contentColor = if (modelMode == mode) Turquoise else Color.White)) {
                        Text((if (modelMode == mode) "● " else "○ ") + label, fontSize = 11.sp)
                    }
                }
            }
        }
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
                val dynConflictC = aslDynConflicts(predAslDyn, s?.label)
                if (isAsl && s != null && s.status == "PREDICTED" && s.label != null && stableRun >= 2 && !dynConflictC) {
                    synchronized(seqManager) {
                        if (seqManager.tryConfirm(s.label)) {
                            sequence = seqManager.items; confirmedFlash = s.label; lastConf = s.conf
                        }
                    }
                }
                if (isAsl) {
                    val winNow = aslWinnerLabel(dyn ?: predAslDyn, predAsl)
                    val prevC = confirmedFlash
                    if (winNow != null && prevC != null && winNow.first != prevC && sequence.lastOrNull() == prevC) {
                        synchronized(seqManager) {
                            seqManager.editAt(sequence.lastIndex, winNow.first)
                            sequence = seqManager.items
                        }
                        confirmedFlash = winNow.first; lastConf = winNow.second
                    }
                }
            },
            onSegmentState = { newState ->
                val prev = prevSegmentState
                if (newState == "ACTIVE" && prev != "ACTIVE") {
                    synchronized(seqManager) { seqManager.beginNewSegment() }
                    confirmedFlash = null
                    predDgi = null; predApr = null; predAsl = null; predAslDyn = null
                    stableTop = null; prevTop = ""; stableRun = 0
                }
                if (newState == "REST" && prev != "REST" && running) {
                    if (isAsl) {
                        val win = aslWinnerLabel(predAslDyn, predAsl)
                        if (win != null) {
                            synchronized(seqManager) {
                                if (seqManager.tryConfirm(win.first)) {
                                    sequence = seqManager.items; confirmedFlash = win.first; lastConf = win.second
                                } else if (confirmedFlash != null && win.first != confirmedFlash && sequence.lastOrNull() == confirmedFlash) {
                                    seqManager.editAt(sequence.lastIndex, win.first)
                                    sequence = seqManager.items; confirmedFlash = win.first; lastConf = win.second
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
                                    sequence = seqManager.items; confirmedFlash = prim.label; lastConf = prim.conf
                                }
                            }
                        }
                    }
                }
                segmentState = newState; prevSegmentState = newState
            },
            onDiagnostics = { diag = it },
            captureSignal = { captureSignal },
            onSpanCaptured = { span ->
                // Captura manual (o cierre de span): sumar la seña actual al turno al momento.
                if (span.size >= 8) {
                    val win = aslWinnerLabel(predAslDyn, predAsl)
                    if (win != null) {
                        synchronized(seqManager) {
                            if (seqManager.tryConfirm(win.first)) {
                                sequence = seqManager.items; confirmedFlash = win.first; lastConf = win.second
                            } else if (confirmedFlash != null && win.first != confirmedFlash && sequence.lastOrNull() == confirmedFlash) {
                                seqManager.editAt(sequence.lastIndex, win.first)
                                sequence = seqManager.items; confirmedFlash = win.first; lastConf = win.second
                            }
                        }
                    }
                }
            },
            clearSignal = clearSignal,
            modifier = Modifier.fillMaxWidth().height(290.dp).padding(horizontal = 14.dp, vertical = 8.dp)
        )
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp),
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF14202B))
        ) {
            Column(Modifier.padding(10.dp)) {
                val shown = primaryPred()
                val statusText = when {
                    !running -> "Conversación en pausa."
                    diag?.modelStatus?.contains("no disponible") == true -> "Modelo no disponible."
                    diag != null && !diag!!.leftHand && !diag!!.rightHand -> "Detectando manos… muestra tu mano al centro, con luz frontal"
                    confirmedFlash != null -> "Seña reconocida: $confirmedFlash"
                    segmentState == "ACTIVE" -> "Movimiento activo · procesando…"
                    else -> "Esperando movimiento…"
                }
                Text(statusText, fontSize = (15 * scale).sp, fontWeight = FontWeight.SemiBold, color = Color.White)
                val fusionAbstain = isAsl && aslFusionAbstains(predAslDyn, predAsl)
                val provTxt = if (fusionAbstain) "sin evidencia suficiente" else
                    ((if (isAsl) aslWinnerLabel(predAslDyn, predAsl)?.first else null)
                        ?: (stableTop ?: shown?.forced ?: "—"))
                Text(
                    "Provisional: " + provTxt +
                        (if (isAsl && predAslDyn != null && predAslDyn!!.conf >= 0.30f) " (dinámico)" else "") +
                        (if (sequence.isNotEmpty()) " · Turno: " + sequence.joinToString(" ") else ""),
                    fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = Color(0xFFC7D5E4)
                )
                val d = diag
                Text(
                    if (d != null) "Cám. ${"%.0f".format(d.fps)} FPS · Inf. ${"%.0f".format(d.inferenceFps)} FPS · MediaPipe ${d.mediaPipeMs} ms · Seg. ${d.segmentationMs} ms · Inf. ${d.inferenceMs} ms · ${d.modelStatus}"
                    else "Diagnóstico: —",
                    fontSize = 11.sp, color = Color(0xFFA7B8C6)
                )
                Text(
                    "Traducción: NO DISPONIBLE" + (lastTranslationMs?.let { " (${it} ms)" } ?: "") +
                        " · " + when {
                        offline -> "modo sin conexión (local)"
                        provider == "REMOTE" && !remoteConsent -> "proveedor remoto sin consentimiento: bloqueado"
                        provider == "REMOTE" -> "proveedor remoto sin endpoint configurado: bloqueado"
                        else -> "proveedor local"
                    },
                    fontSize = 11.sp, color = Color(0xFF8A9BAE)
                )
                if (errorMsg != null) Text(errorMsg!!, fontSize = 12.sp, color = Color(0xFFFF8A80))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { captureSignal++ }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Turquoise)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CameraMark(Modifier.size(19.dp), tint = Turquoise)
                            Spacer(Modifier.width(6.dp))
                            Text("Capturar")
                        }
                    }
                    Button(onClick = ::saveTurn, modifier = Modifier.weight(1f),
                        colors = ButtonDefaults.buttonColors(containerColor = Navy)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CheckMark(Modifier.size(19.dp), tint = Color.White)
                            Spacer(Modifier.width(6.dp))
                            Text("Confirmar")
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = {
                        val toSay = when {
                            sequence.isNotEmpty() -> sequence.joinToString(", ")
                            messages.lastOrNull()?.text?.isNotBlank() == true -> messages.last().text
                            stableTop != null -> stableTop!!
                            else -> "No hemos podido reconocer esta seña"
                        }
                        tts?.speak(toSay, TextToSpeech.QUEUE_FLUSH, null, "lsp-conv")
                    }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            SpeakerMark(Modifier.size(19.dp), tint = Color.White)
                            Spacer(Modifier.width(6.dp))
                            Text("Escuchar")
                        }
                    }
                    OutlinedButton(onClick = { running = !running }, modifier = Modifier.weight(1f), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (running) PauseMark(Modifier.size(18.dp), tint = Color.White) else PlayMark(Modifier.size(18.dp), tint = Color.White)
                            Spacer(Modifier.width(6.dp))
                            Text(if (running) "Pausar" else "Reanudar")
                        }
                    }
                }
            }
        }
        LazyColumn(
            modifier = Modifier.fillMaxWidth().weight(1f).padding(horizontal = 14.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (messages.isEmpty()) {
                item { Text("La conversación aparecerá aquí. Realiza señas o escribe/dicta en español.", color = Color(0xFFA7B8C6), fontSize = 13.sp) }
            }
            items(messages) { m ->
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = if (m.role == "ES") Arrangement.End else Arrangement.Start) {
                    Card(
                        shape = RoundedCornerShape(14.dp),
                        colors = CardDefaults.cardColors(containerColor = if (m.role == "ES") Color(0xFFD9F2EE) else Color.White),
                        modifier = Modifier.fillMaxWidth(if (m.role == "ES") 0.88f else 0.95f)
                    ) {
                        Column(Modifier.padding(10.dp)) {
                            Text(if (m.role == "ES") "ESPAÑOL" else "SEÑAS → (glosas)", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = Turquoise)
                            Text(m.text, fontSize = 15.sp, color = Color(0xFF10202E))
                            Text(m.detail, fontSize = 12.sp, color = Color(0xFFA7B8C6))
                        }
                    }
                }
            }
        }
        Column(Modifier.padding(horizontal = 14.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = inputText, onValueChange = { inputText = it },
                    placeholder = { Text("Escribe en español…", color = Color(0xFF8AA0B4)) },
                    modifier = Modifier.weight(1f), singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                        focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                        focusedContainerColor = Color(0xFF14202B), unfocusedContainerColor = Color(0xFF14202B),
                        cursorColor = Turquoise, focusedBorderColor = Turquoise, unfocusedBorderColor = Color(0xFF2B3F52)
                    )
                )
                OutlinedButton(onClick = {
                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE, "es-PE")
                        putExtra(RecognizerIntent.EXTRA_PROMPT, "Habla ahora…")
                    }
                    try { voiceLauncher.launch(intent) }
                    catch (e: Exception) { errorMsg = "El reconocimiento de voz no está disponible en este dispositivo." }
                }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text("Hablar") }
                Button(onClick = ::sendSpanish, colors = ButtonDefaults.buttonColors(containerColor = Turquoise)) { Text("Enviar") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(onClick = onOpenEsSigns, modifier = Modifier.weight(1f)) { Text("Español → señas", color = Turquoise) }
                TextButton(onClick = {
                    messages = emptyList()
                    synchronized(seqManager) { seqManager.clear() }
                    sequence = emptyList(); clearSignal++; errorMsg = null
                }, modifier = Modifier.weight(1f)) { Text("Limpiar conversación", color = Color.White) }
                TextButton(onClick = {
                    if (seqManager.items.isNotEmpty()) saveTurn()
                    running = false
                    onBack()
                }, modifier = Modifier.weight(1f)) { Text("Finalizar", color = Color(0xFFFF8A80)) }
            }
            Text(
                "La sesión visible se limpia sin borrar el historial guardado (role en Historial).",
                fontSize = 10.sp, color = Color(0xFF8A9BAE)
            )
            Spacer(Modifier.height(6.dp))
        }
    }
}
