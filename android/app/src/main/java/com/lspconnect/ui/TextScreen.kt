package com.lspconnect.ui

import android.content.Intent
import android.net.Uri
import android.speech.RecognizerIntent
import android.widget.VideoView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.produceState
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.lspconnect.HandMark
import com.lspconnect.MicMark
import com.lspconnect.PlayMark
import com.lspconnect.GlobeMark
import com.lspconnect.TopBar
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.HistoryEntry
import com.lspconnect.data.Prefs
import com.lspconnect.linguistic.GlossPlanner
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

@Composable
fun SpanishToSignsScreen(onBack: () -> Unit, language: String = "LSP", onLanguageChange: (String) -> Unit = {}) {
    val isAsl = language == "ASL"
    val context = LocalContext.current
    val planner = remember { GlossPlanner(context) }
    val scale = Prefs.textScale(context)
    var text by remember { mutableStateOf("") }
    var steps by remember { mutableStateOf<List<com.lspconnect.linguistic.SignStep>>(emptyList()) }
    var currentIndex by remember { mutableStateOf(0) }
    var playing by remember { mutableStateOf(false) }
    var repeat by remember { mutableStateOf(false) }
    var speed by remember { mutableStateOf(Prefs.playbackSpeed(context)) }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var aslLetters by remember { mutableStateOf<List<Char>>(emptyList()) }
    var aslIndex by remember { mutableStateOf(0) }
    var aslPlaying by remember { mutableStateOf(false) }
    var aslSteps by remember { mutableStateOf<List<String>>(emptyList()) }
    val aslClipClasses = remember {
        try { context.assets.list("asl_clips")?.map { it.removeSuffix(".mp4") }?.toSet() ?: emptySet() }
        catch (e: Exception) { emptySet<String>() }
    }
    var videoViewRef by remember { mutableStateOf<VideoView?>(null) }
    var fullScreen by remember { mutableStateOf(false) }
    var currentPlayer by remember { mutableStateOf<android.media.MediaPlayer?>(null) }

    val voiceLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == android.app.Activity.RESULT_OK) {
            val heard = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
            if (!heard.isNullOrBlank()) text = heard
        } else {
            errorMsg = "No se pudo reconocer la voz. Inténtalo de nuevo o escribe el texto."
        }
    }

    fun startPlayback(fromIndex: Int) {
        val vv = videoViewRef ?: return
        val available = steps.mapIndexedNotNull { i, s -> if (s.available) i to s else null }
        val target = available.firstOrNull { it.first >= fromIndex } ?: available.firstOrNull()
        if (target == null) { playing = false; return }
        currentIndex = target.first
        val step = target.second
        try {
            val tmp = File(context.cacheDir, step.fileName ?: "clip.mp4")
            if (!tmp.exists()) {
                context.assets.open("signs/${step.fileName}").use { input -> tmp.outputStream().use { input.copyTo(it) } }
            }
            vv.setVideoURI(Uri.fromFile(tmp))
            @Suppress("DEPRECATION")
            vv.setOnCompletionListener {
                if (repeat) { vv.seekTo(0); vv.start() }
                else {
                    val nextIdx = available.map { it.first }.firstOrNull { it > currentIndex }
                    if (nextIdx != null) startPlayback(nextIdx) else playing = false
                }
            }
            @Suppress("DEPRECATION")
            vv.setOnPreparedListener { mp -> currentPlayer = mp; mp.setPlaybackParams(mp.playbackParams.setSpeed(speed)) }
            vv.start(); playing = true
        } catch (e: Exception) {
            errorMsg = "No se pudo reproducir la seña ${step.gloss}."
            playing = false
        }
    }

    // Avance automático del deletreo ASL (1 letra por ~0,9 s / velocidad)
    LaunchedEffect(aslPlaying, aslIndex, aslSteps, speed) {
        if (isAsl && aslPlaying && aslSteps.isNotEmpty()) {
            val tok = aslSteps.getOrNull(aslIndex)
            if (tok != null && tok in aslClipClasses) return@LaunchedEffect // el clip avanza al terminar
            kotlinx.coroutines.delay((900 / speed).toLong())
            if (aslIndex < aslSteps.lastIndex) aslIndex++ else aslPlaying = false
        }
    }

    fun launchVoice() {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "es-PE")
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Habla ahora…")
        }
        try { voiceLauncher.launch(intent) } catch (e: Exception) {
            errorMsg = "El reconocimiento de voz no está disponible en este dispositivo."
        }
    }

    Column(modifier = Modifier.fillMaxSize().background(Color(0xFF0D141B))) {
        // Cabecera estilo imagen: X + título centrado + repetir + voz
        Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Text("✕", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold) }
            Text("VOZ → SEÑAS", modifier = Modifier.weight(1f), textAlign = TextAlign.Center, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.ExtraBold)
            IconButton(onClick = { repeat = !repeat }) { Icon(Icons.Filled.Refresh, contentDescription = "Repetir", tint = if (repeat) Turquoise else Color.White) }
            IconButton(onClick = { launchVoice() }) { MicMark(Modifier.size(24.dp), tint = Color.White) }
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
        Spacer(Modifier.height(8.dp))
        OutlinedTextField(
            value = text, onValueChange = { text = it },
            placeholder = { Text("Escribe lo que deseas comunicar…", color = Color(0xFF8AA0B4)) },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp), singleLine = true,
            shape = RoundedCornerShape(14.dp),
            colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                focusedContainerColor = Color(0xFF14202B), unfocusedContainerColor = Color(0xFF14202B),
                cursorColor = Turquoise, focusedBorderColor = Turquoise, unfocusedBorderColor = Color(0xFF2B3F52)
            )
        )
        if (errorMsg != null) {
            Text(errorMsg!!, color = Color(0xFFFF8A80), fontSize = 13.sp, modifier = Modifier.padding(horizontal = 14.dp, vertical = 4.dp))
        }
        Spacer(Modifier.height(8.dp))
        Button(
            onClick = {
                if (text.isBlank()) { errorMsg = "Escribe o dicta un mensaje primero."; return@Button }
                errorMsg = null
                if (isAsl) {
                    // Producción ASL: palabras con clip propio (ASL_dynamic) + deletreo letra a letra.
                    val accent = mapOf('Á' to 'A', 'É' to 'E', 'Í' to 'I', 'Ó' to 'O', 'Ú' to 'U', 'Ü' to 'U', 'Ñ' to 'N')
                    val normalized = text.uppercase().map { accent[it] ?: it }.joinToString("")
                    val wordMap = mapOf(
                        "HOLA" to "HELLO", "GRACIAS" to "THANKYOU", "SI" to "YES", "YES" to "YES",
                        "NO" to "NO", "PERDON" to "SORRY", "HELLO" to "HELLO", "THANKYOU" to "THANKYOU", "SORRY" to "SORRY"
                    )
                    val toks = mutableListOf<String>()
                    val omitted = mutableListOf<Char>()
                    normalized.split(Regex("[^A-Z]+")).filter { it.isNotBlank() }.forEach { w ->
                        val mapped = wordMap[w]
                        if (mapped != null) toks += mapped
                        else w.forEach { ch -> if (ch in 'A'..'Z') toks += ch.toString() else omitted += ch }
                    }
                    aslSteps = toks
                    aslLetters = toks.filter { it.length == 1 }.map { it.first() }
                    aslIndex = 0; aslPlaying = toks.isNotEmpty()
                    if (toks.isEmpty()) errorMsg = "En modo ASL se deletrea con el abecedario: escribe letras A-Z."
                    else if (omitted.isNotEmpty()) errorMsg = "Sin seña en el abecedario (se omiten): ${omitted.toList().joinToString(" ")}"
                    CoroutineScope(Dispatchers.IO).launch {
                        AppDatabase.get(context).historyDao().insert(
                            HistoryEntry(timestampMs = System.currentTimeMillis(), direction = "ES_SENAS",
                                model = "texto→ASL (clips ASL_dynamic)", text = text))
                    }
                    return@Button
                }
                steps = planner.plan(text)
                currentIndex = 0
                CoroutineScope(Dispatchers.IO).launch {
                    AppDatabase.get(context).historyDao().insert(
                        HistoryEntry(timestampMs = System.currentTimeMillis(), direction = "ES_SENAS",
                            model = "texto→señas", text = text))
                }
                startPlayback(0)
            },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp).height(50.dp),
            shape = RoundedCornerShape(50.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Turquoise)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                PlayMark(Modifier.size(20.dp), tint = Color.White)
                Spacer(Modifier.width(8.dp))
                Text("Procesar", fontWeight = FontWeight.Bold, fontSize = 16.sp)
            }
        }
        Spacer(Modifier.height(10.dp))
        // Franja superior de vídeo/imagen real (como la imagen: arriba se ve la seña)
        Box(modifier = Modifier.fillMaxWidth().then(if (fullScreen) Modifier.weight(1f) else Modifier.height(190.dp)).background(Color.Black), contentAlignment = Alignment.Center) {
            if (isAsl && aslSteps.isNotEmpty()) {
                val token = aslSteps.getOrNull(aslIndex) ?: "A"
                val clipFile by produceState<File?>(null, token) {
                    value = withContext(Dispatchers.IO) {
                        try {
                            if (token in aslClipClasses) {
                                val tmp = File(context.cacheDir, "asl_$token.mp4")
                                if (!tmp.exists()) context.assets.open("asl_clips/$token.mp4").use { input -> tmp.outputStream().use { input.copyTo(it) } }
                                tmp
                            } else null
                        } catch (e: Exception) { null }
                    }
                }
                if (clipFile != null) {
                    AndroidView(factory = { ctx ->
                        VideoView(ctx).also { vv -> videoViewRef = vv }
                    }, update = { vv ->
                        val path = clipFile!!.absolutePath
                        if (vv.tag != path) {
                            vv.tag = path
                            vv.setVideoURI(Uri.fromFile(clipFile!!))
                            vv.setOnCompletionListener {
                                if (aslPlaying) {
                                    if (aslIndex < aslSteps.lastIndex) aslIndex++ else aslPlaying = false
                                }
                            }
                            vv.setOnPreparedListener { mp -> currentPlayer = mp; mp.setPlaybackParams(mp.playbackParams.setSpeed(speed)) }
                            if (aslPlaying) vv.start()
                        } else if (aslPlaying && !vv.isPlaying) vv.start()
                        else if (!aslPlaying && vv.isPlaying) vv.pause()
                    }, modifier = Modifier.fillMaxSize())
                } else {
                    val letter = token.firstOrNull() ?: 'A'
                    val bmp = remember(letter) {
                        try {
                            context.assets.open("asl_letters/$letter.jpg").use { android.graphics.BitmapFactory.decodeStream(it) }
                        } catch (e: Exception) { null }
                    }
                    if (bmp != null) {
                        androidx.compose.foundation.Image(
                            bitmap = bmp.asImageBitmap(), contentDescription = "Seña $token",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = androidx.compose.ui.layout.ContentScale.Fit
                        )
                    } else Text("Seña: $token", color = Color.White, fontSize = 28.sp, fontWeight = FontWeight.Bold)
                }
            } else if (!isAsl && steps.any { it.available }) {
                AndroidView(factory = { ctx ->
                    VideoView(ctx).also { vv -> videoViewRef = vv }
                }, modifier = Modifier.fillMaxSize())
            } else {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    HandMark(Modifier.size(64.dp), tint = Turquoise)
                    Text("Tus señas aparecerán aquí", color = Color(0xFFA7B8C6), fontSize = 14.sp, modifier = Modifier.padding(top = 6.dp))
                }
            }
            Text(
                if (fullScreen) "Vista normal" else "Pantalla completa",
                color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold,
                modifier = Modifier.align(Alignment.TopEnd).padding(8.dp)
                    .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(50.dp))
                    .clickable { fullScreen = !fullScreen }
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )
        }
        // Escenario central: glosa actual / letra + controles. Sin avatar: esto es estado real.
        Column(
            modifier = Modifier.fillMaxWidth().then(if (fullScreen) Modifier else Modifier.weight(1f)).padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            HandMark(Modifier.size(96.dp), tint = Turquoise)
            Spacer(Modifier.height(10.dp))
            if (isAsl && aslSteps.isNotEmpty()) {
                val token = aslSteps.getOrNull(aslIndex) ?: "A"
                Text(if (token.length == 1) "Letra: $token" else token, fontSize = (26 * scale).sp, fontWeight = FontWeight.ExtraBold, color = Color.White)
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    OutlinedButton(onClick = { if (aslIndex > 0) aslIndex-- }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text("Anterior") }
                    OutlinedButton(onClick = { aslPlaying = !aslPlaying }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Text(if (aslPlaying) "Pausar" else "Reproducir")
                    }
                    OutlinedButton(onClick = { if (aslIndex < aslSteps.lastIndex) aslIndex++ }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) { Text("Siguiente") }
                }
                Text("Secuencia ASL: ${aslSteps.joinToString(" ")} (clips ASL_dynamic)", fontSize = (13 * scale).sp, color = Color(0xFF93A7BA), modifier = Modifier.padding(top = 6.dp))
            } else if (steps.isNotEmpty()) {
                val cur = steps.getOrNull(currentIndex)
                if (cur != null) Text("Glosa: ${cur.gloss.replace("_", " ")}", fontSize = (24 * scale).sp, fontWeight = FontWeight.ExtraBold, color = Color.White)
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                    OutlinedButton(onClick = {
                        val vv = videoViewRef
                        if (vv != null) {
                            if (vv.isPlaying) { vv.pause(); playing = false } else { vv.start(); playing = true }
                        }
                    }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Text(if (playing) "Pausar" else "Reproducir")
                    }
                    OutlinedButton(onClick = { repeat = !repeat }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                        Text(if (repeat) "Repetir: sí" else "Repetir: no")
                    }
                    Text("Velocidad ${"%.2f".format(speed)}×", fontSize = 12.sp, color = Color(0xFF93A7BA))
                }
                Slider(value = speed, onValueChange = { speed = it; Prefs.setPlaybackSpeed(context, it)
                    currentPlayer?.let { mp -> mp.setPlaybackParams(mp.playbackParams.setSpeed(speed)) }
                }, valueRange = 0.5f..1.5f, steps = 3)
                val missing = steps.filter { !it.available }
                if (missing.isNotEmpty()) {
                    Text("Esta seña todavía no está disponible: " + missing.joinToString(", ") { it.gloss.replace("_", " ") },
                        fontSize = (13 * scale).sp, color = Color(0xFFFF8A80))
                }
            } else {
                Text("Escribe o toca el micrófono y pulsa Procesar", color = Color(0xFF93A7BA), fontSize = 14.sp)
            }
            if (text.isNotBlank()) {
                Spacer(Modifier.height(12.dp))
                Row(
                    modifier = Modifier.background(Color(0xFF0B1116).copy(alpha = 0.9f), RoundedCornerShape(50.dp))
                        .border(1.dp, Turquoise, RoundedCornerShape(50.dp))
                        .padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(text.uppercase(), color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.width(10.dp))
                    Text("ES → señas", color = Turquoise, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                }
                Text("Tu mensaje: “$text”", fontSize = (12 * scale).sp, color = Color(0xFF63778A), modifier = Modifier.padding(top = 6.dp))
            }
        }
        // Zona inferior estilo imagen: ondas + micrófono grande de voz
        Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            WaveformBars(Modifier.weight(1f))
            Button(
                onClick = { launchVoice() }, shape = CircleShape,
                border = BorderStroke(2.dp, Color.White),
                modifier = Modifier.size(88.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Turquoise)
            ) { MicMark(Modifier.size(38.dp), tint = Color.White) }
            WaveformBars(Modifier.weight(1f))
        }
        Text(if (isAsl) "ASL: clips reales de ASL_dynamic (letras y HELLO/YES/NO/SORRY/THANKYOU) con respaldo de imágenes SignAlphaSet; no es traducción gramatical de frases."
        else "LSP: clips recuperados por diccionario (etiquetas provisionales, sin avatar validado ni traducción gramatical).",
            fontSize = 11.sp, color = Color(0xFF8A9BAE), modifier = Modifier.align(Alignment.CenterHorizontally).padding(horizontal = 14.dp, vertical = 6.dp))
    }
}

/** Barras de onda decorativas (como la imagen); no miden audio real. */
@Composable
fun WaveformBars(modifier: Modifier = Modifier) {
    androidx.compose.foundation.Canvas(modifier = modifier.height(44.dp)) {
        val bars = listOf(0.3f, 0.55f, 0.85f, 0.45f, 0.7f, 1f, 0.6f, 0.9f, 0.4f, 0.65f, 0.8f, 0.5f, 0.75f, 0.35f)
        val bw = size.width / bars.size
        bars.forEachIndexed { i, h ->
            val bh = size.height * h
            drawRoundRect(
                color = Turquoise.copy(alpha = 0.8f),
                topLeft = androidx.compose.ui.geometry.Offset(i * bw + bw * 0.28f, (size.height - bh) / 2f),
                size = androidx.compose.ui.geometry.Size(bw * 0.44f, bh),
                cornerRadius = androidx.compose.ui.geometry.CornerRadius(bw * 0.22f, bw * 0.22f)
            )
        }
    }
}
