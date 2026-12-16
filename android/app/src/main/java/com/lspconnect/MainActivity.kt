package com.lspconnect

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.lspconnect.core.LanguageManager
import com.lspconnect.data.Prefs
import com.lspconnect.data.SignEntry
import com.lspconnect.data.SignLibraryRepository
import com.lspconnect.ui.ConversationScreen
import com.lspconnect.ui.LibraryScreen
import com.lspconnect.ui.LSPConnectTheme
import com.lspconnect.ui.PracticeScreen
import com.lspconnect.ui.Navy
import com.lspconnect.ui.SignToSpanishScreen
import com.lspconnect.ui.SpanishToSignsScreen
import com.lspconnect.ui.Turquoise
import com.lspconnect.ui.HistoryScreen

enum class Screen { HOME, SIGN_ES, ES_SIGN, CONVERSATION, LIBRARY, PRACTICE, HISTORY, MODELS }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            LSPConnectTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    AppRoot()
                }
            }
        }
    }
}

@Composable
fun AppRoot() {
    val context = LocalContext.current
    var screen by remember { mutableStateOf(Screen.HOME) }
    var showSettings by remember { mutableStateOf(false) }
    var textScale by remember { mutableStateOf(Prefs.textScale(context)) }
    var lang by remember { mutableStateOf("ASL") } // ASL-only desde V6.0 (única lengua de la app)
    var practiceEntry by remember { mutableStateOf<SignEntry?>(null) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }
    LaunchedEffect(Unit) {
        val need = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) need += Manifest.permission.CAMERA
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) need += Manifest.permission.RECORD_AUDIO
        if (need.isNotEmpty()) permLauncher.launch(need.toTypedArray())
    }

    androidx.activity.compose.BackHandler(enabled = screen != Screen.HOME) { screen = Screen.HOME }

    Column(modifier = Modifier.fillMaxSize()) {
        // Selector de lengua persistente y visible en toda la app (contexto global).
        Row(
            modifier = Modifier.fillMaxWidth().background(Color(0xFF0D141B)).statusBarsPadding().padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            HandMark(Modifier.size(28.dp), tint = Color.White)
            Text(" LSP Connect", fontSize = 17.sp, fontWeight = FontWeight.Bold, color = Color.White)
            Spacer(Modifier.weight(1f))
            // ASL-only: sin botones de lengua en la barra superior.
            IconButton(onClick = { showSettings = true }) {
                Icon(Icons.Filled.Settings, contentDescription = "Configuración", tint = Color.White)
            }
        }
        Box(modifier = Modifier.fillMaxWidth().weight(1f)) {
            when (screen) {
                Screen.HOME -> HomeScreen(
                    language = lang,
                    onLanguageChange = {
                        if (lang != it) { lang = it; Prefs.setSignLanguage(context, it); practiceEntry = null }
                    },
                    onSignEs = { screen = Screen.SIGN_ES },
                    onConversation = { screen = Screen.CONVERSATION },
                    onEsSign = { screen = Screen.ES_SIGN },
                    onLibrary = { screen = Screen.LIBRARY },
                    onPractice = { practiceEntry = null; screen = Screen.PRACTICE },
                    onModels = { screen = Screen.MODELS },
                    onSettings = { showSettings = true }
                )
                Screen.SIGN_ES -> androidx.compose.runtime.key(lang) {
                    SignToSpanishScreen(onBack = { screen = Screen.HOME }, language = lang, onLanguageChange = { if (lang != it) { lang = it; Prefs.setSignLanguage(context, it); practiceEntry = null } })
                }
                Screen.CONVERSATION -> androidx.compose.runtime.key(lang) {
                    ConversationScreen(
                        onBack = { screen = Screen.HOME }, language = lang,
                        onOpenEsSigns = { screen = Screen.ES_SIGN }
                    )
                }
                Screen.ES_SIGN -> androidx.compose.runtime.key(lang) {
                    SpanishToSignsScreen(onBack = { screen = Screen.HOME }, language = lang, onLanguageChange = { if (lang != it) { lang = it; Prefs.setSignLanguage(context, it); practiceEntry = null } })
                }
                Screen.LIBRARY -> androidx.compose.runtime.key(lang) {
                    LibraryScreen(
                        language = lang,
                        onBack = { screen = Screen.HOME },
                        onPractice = { entry -> practiceEntry = entry; screen = Screen.PRACTICE }
                    )
                }
                Screen.PRACTICE -> androidx.compose.runtime.key(lang, practiceEntry?.id) {
                    PracticeScreen(
                        language = lang,
                        initialEntry = practiceEntry,
                        onBack = { screen = Screen.HOME },
                        onOpenLibrary = { screen = Screen.LIBRARY }
                    )
                }
                Screen.HISTORY -> HistoryScreen(onBack = { screen = Screen.HOME }, language = lang)
                Screen.MODELS -> ModelsScreen(language = lang, onBack = { screen = Screen.HOME })
            }
        }
        BottomNavBar(current = screen, onNavigate = { screen = it })
    }
    if (showSettings) {
        SettingsDialog(
            onDismiss = { showSettings = false; textScale = Prefs.textScale(context); lang = "ASL" },
            onOpenHistory = { showSettings = false; screen = Screen.HISTORY },
            onOpenModels = { showSettings = false; screen = Screen.MODELS }
        )
    }
}

@Composable
fun HomeScreen(
    language: String,
    onLanguageChange: (String) -> Unit,
    onSignEs: () -> Unit,
    onConversation: () -> Unit,
    onEsSign: () -> Unit,
    onLibrary: () -> Unit,
    onPractice: () -> Unit,
    onModels: () -> Unit,
    onSettings: () -> Unit
) {
    val context = LocalContext.current
    var recent by remember { mutableStateOf<List<com.lspconnect.data.HistoryEntry>>(emptyList()) }
    LaunchedEffect(Unit) {
        recent = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            com.lspconnect.data.AppDatabase.get(context).historyDao().latest().take(3)
        }
    }
    Column(
        modifier = Modifier.fillMaxSize().background(Color(0xFF0D141B)).padding(20.dp).verticalScroll(rememberScrollState())
    ) {
        // Selector estilo imagen: menú + título centrado
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("☰", color = Color.White, fontSize = 22.sp, modifier = Modifier.clickable { onSettings() }.padding(6.dp))
            Text("ASL · EE. UU.", modifier = Modifier.weight(1f), textAlign = TextAlign.Center, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.ExtraBold)
            Spacer(Modifier.width(34.dp))
        }
        Spacer(Modifier.height(14.dp))
        // ASL-only: única lengua de la app (EE. UU., nunca «global»).
        Card(
            modifier = Modifier.fillMaxWidth().border(2.dp, Turquoise, RoundedCornerShape(18.dp)),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = Color(0xFF16202A))
        ) {
            Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                GlobeMark(Modifier.size(54.dp))
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text("American Sign Language", color = Color.White, fontSize = 19.sp, fontWeight = FontWeight.Bold)
                    Text("EE. UU. · Español", color = Color(0xFF93A7BA), fontSize = 13.sp)
                    Text("● Activa (única lengua)", color = Turquoise, fontSize = 12.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 4.dp))
                }
                HandMark(Modifier.size(46.dp), tint = Turquoise)
            }
        }
        Spacer(Modifier.height(18.dp))
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Box(Modifier.weight(1f).height(1.dp).background(Color(0xFF26384A)))
            Text("  QUICK START  ", color = Color(0xFF8AA0B4), fontSize = 11.sp, fontWeight = FontWeight.Bold)
            Box(Modifier.weight(1f).height(1.dp).background(Color(0xFF26384A)))
        }
        Spacer(Modifier.height(12.dp))
        OutlinedButton(
            onClick = onSignEs, modifier = Modifier.fillMaxWidth().height(54.dp),
            shape = RoundedCornerShape(14.dp),
            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)
        ) { Text("COMENZAR", fontSize = 17.sp, fontWeight = FontWeight.Bold) }
        Spacer(Modifier.height(16.dp))
        Card(
            modifier = Modifier.fillMaxWidth().clickable { onConversation() },
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = Turquoise)
        ) {
            Column(Modifier.padding(20.dp)) {
                Box(
                    modifier = Modifier.size(46.dp).background(Color.White.copy(alpha = 0.22f), RoundedCornerShape(13.dp)),
                    contentAlignment = Alignment.Center
                ) { PeopleMark(Modifier.size(28.dp), tint = Color.White) }
                Spacer(Modifier.height(10.dp))
                Text("Conversación continua", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                Text(
                    "Cámara siempre activa: señas reconocidas en secuencia y turnos en español por texto/voz, sin reiniciar la cámara.",
                    color = Color(0xFFD9F5F0), fontSize = 14.sp
                )
                Spacer(Modifier.height(12.dp))
                Button(onClick = onConversation, shape = RoundedCornerShape(50.dp), colors = ButtonDefaults.buttonColors(containerColor = Navy)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        PlayMark(Modifier.size(18.dp), tint = Color.White)
                        Spacer(Modifier.width(7.dp))
                        Text("Iniciar")
                    }
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        Card(
            modifier = Modifier.fillMaxWidth().clickable { onSignEs() },
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = Navy)
        ) {
            Column(Modifier.padding(20.dp)) {
                HandMark(Modifier.size(44.dp), tint = Color.White)
                Spacer(Modifier.height(10.dp))
                Text(if (language == "ASL") "Señas (ASL) a español" else "Señas a español", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                Text("Comunica tus señas mediante la cámara y recibe el resultado en español.", color = Color(0xFFC7D5E4), fontSize = 14.sp)
                Text(
                    if (language == "ASL") "Disponible: abecedario ASL (26 letras) + dinámico"
                    else "Disponible: modelo experimental DGI156 (184 glosas)",
                    color = Color(0xFF9FB6CC), fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp)
                )
                Spacer(Modifier.height(12.dp))
                Button(onClick = onSignEs, shape = RoundedCornerShape(50.dp), colors = ButtonDefaults.buttonColors(containerColor = Turquoise)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        HandMark(Modifier.size(20.dp), tint = Color.White)
                        Spacer(Modifier.width(7.dp))
                        Text("Reconocer")
                    }
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        Card(
            modifier = Modifier.fillMaxWidth().clickable { onEsSign() },
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = Turquoise)
        ) {
            Column(Modifier.padding(20.dp)) {
                Box(
                    modifier = Modifier.size(44.dp).background(Color.White.copy(alpha = 0.22f), RoundedCornerShape(12.dp)),
                    contentAlignment = Alignment.Center
                ) { Text("ES", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 18.sp) }
                Spacer(Modifier.height(10.dp))
                Text(if (language == "ASL") "Español a señas (ASL)" else "Español a señas", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                Text("Escribe o habla y visualiza las señas disponibles.", color = Color(0xFFD9F5F0), fontSize = 14.sp)
                Text(
                    if (language == "ASL") "Disponible: deletreo con imágenes del abecedario ASL"
                    else "Disponible: clips de señas LSP del dataset (diccionario verificado)",
                    color = Color(0xFFBFEFE6), fontSize = 12.sp, modifier = Modifier.padding(top = 4.dp)
                )
                Spacer(Modifier.height(12.dp))
                Button(onClick = onEsSign, shape = RoundedCornerShape(50.dp), colors = ButtonDefaults.buttonColors(containerColor = Navy)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        PlayMark(Modifier.size(18.dp), tint = Color.White)
                        Spacer(Modifier.width(7.dp))
                        Text("Traducir")
                    }
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
            Card(
                modifier = Modifier.weight(1f).clickable { onLibrary() },
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = Color.White)
            ) {
                Column(Modifier.padding(16.dp)) {
                    BookMark(Modifier.size(27.dp), tint = Navy)
                    Spacer(Modifier.height(7.dp))
                    Text("Biblioteca", fontSize = 18.sp, fontWeight = FontWeight.Bold, color = Navy)
                    Text(
                        if (language == "ASL") "Abecedario y señas ASL dinámicas" else "Vocabulario LSP de DGI156 y Aprendo",
                        fontSize = 12.sp, color = Color(0xFF63778A)
                    )
                    Spacer(Modifier.height(8.dp))
                    Text("Explorar →", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Turquoise)
                }
            }
            Card(
                modifier = Modifier.weight(1f).clickable { onPractice() },
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = Color.White)
            ) {
                Column(Modifier.padding(16.dp)) {
                    HandMark(Modifier.size(27.dp), tint = Navy)
                    Spacer(Modifier.height(7.dp))
                    Text("Practicar", fontSize = 18.sp, fontWeight = FontWeight.Bold, color = Navy)
                    Text("Referencia + cámara + ejercicios", fontSize = 12.sp, color = Color(0xFF63778A))
                    Spacer(Modifier.height(8.dp))
                    Text("Comenzar →", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Turquoise)
                }
            }
        }
        Spacer(Modifier.height(10.dp))
        TextButton(onClick = onModels, modifier = Modifier.align(Alignment.CenterHorizontally)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ChartMark(Modifier.size(19.dp), tint = Turquoise)
                Spacer(Modifier.width(7.dp))
                Text("Registro de modelos (${LanguageManager.byCode(language).displayName})", color = Turquoise)
            }
        }
        if (recent.isNotEmpty()) {
            Spacer(Modifier.height(18.dp))
            Text("Actividad reciente", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = Color.White)
            Spacer(Modifier.height(6.dp))
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                recent.forEach { e ->
                    Row(modifier = Modifier.fillMaxWidth().background(Color.White, RoundedCornerShape(12.dp)).padding(10.dp)) {
                        Text(if (e.direction == "SENAS_ES") "→ ES" else "ES →", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Turquoise)
                        Text("  ${e.text}", fontSize = 14.sp, color = Color(0xFF10202E), maxLines = 1)
                    }
                }
            }
        }
        Spacer(Modifier.height(24.dp))
        Text(
            if (language == "ASL") "American Sign Language · Español" else "Lengua de Señas Peruana · Español",
            color = Color(0xFF8A9BAE), fontSize = 13.sp, modifier = Modifier.align(Alignment.CenterHorizontally)
        )
    }
}

/** Globo terráqueo dibujado con Canvas (océano + continentes), sin emojis. */
@Composable
fun GlobeMark(modifier: Modifier = Modifier) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val r = minOf(size.width, size.height) / 2f
        val c = center
        drawCircle(Color(0xFF1976D2), radius = r, center = c)
        drawOval(Color(0xFF43A047), topLeft = androidx.compose.ui.geometry.Offset(c.x - r * 0.78f, c.y - r * 0.58f), size = androidx.compose.ui.geometry.Size(r * 0.95f, r * 0.64f))
        drawOval(Color(0xFF43A047), topLeft = androidx.compose.ui.geometry.Offset(c.x + r * 0.06f, c.y + r * 0.10f), size = androidx.compose.ui.geometry.Size(r * 0.74f, r * 0.57f))
        drawOval(Color(0xFF43A047), topLeft = androidx.compose.ui.geometry.Offset(c.x - r * 0.38f, c.y + r * 0.34f), size = androidx.compose.ui.geometry.Size(r * 0.56f, r * 0.42f))
        drawCircle(Color.White.copy(alpha = 0.35f), radius = r * 0.15f, center = androidx.compose.ui.geometry.Offset(c.x - r * 0.42f, c.y - r * 0.48f))
    }
}

/** Micrófono dibujado con Canvas (cápsula + arco + base). */
@Composable
fun MicMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.36f, h * 0.06f),
            size = androidx.compose.ui.geometry.Size(w * 0.28f, h * 0.54f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.14f, w * 0.14f))
        drawArc(color = tint, startAngle = 0f, sweepAngle = 180f, useCenter = false,
            topLeft = androidx.compose.ui.geometry.Offset(w * 0.20f, h * 0.28f),
            size = androidx.compose.ui.geometry.Size(w * 0.60f, h * 0.60f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.10f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.5f, h * 0.74f), androidx.compose.ui.geometry.Offset(w * 0.5f, h * 0.92f), strokeWidth = w * 0.10f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.30f, h * 0.92f), androidx.compose.ui.geometry.Offset(w * 0.70f, h * 0.92f), strokeWidth = w * 0.10f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

/** Altavoz dibujado con Canvas (caja + cono + ondas). */
@Composable
fun SpeakerMark(modifier: Modifier = Modifier, tint: Color = Turquoise) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.06f, h * 0.38f),
            size = androidx.compose.ui.geometry.Size(w * 0.18f, h * 0.24f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.04f, w * 0.04f))
        val path = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.24f, h * 0.38f); lineTo(w * 0.62f, h * 0.12f); lineTo(w * 0.62f, h * 0.88f); close()
        }
        drawPath(path, tint)
        drawArc(color = tint, startAngle = -55f, sweepAngle = 110f, useCenter = false,
            topLeft = androidx.compose.ui.geometry.Offset(w * 0.44f, h * 0.22f),
            size = androidx.compose.ui.geometry.Size(w * 0.48f, h * 0.56f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
        drawArc(color = tint.copy(alpha = 0.55f), startAngle = -55f, sweepAngle = 110f, useCenter = false,
            topLeft = androidx.compose.ui.geometry.Offset(w * 0.56f, h * 0.10f),
            size = androidx.compose.ui.geometry.Size(w * 0.52f, h * 0.80f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
    }
}

/** Cámara dibujada con Canvas (cuerpo + visor + lente), sin emojis. */
@Composable
fun CameraMark(modifier: Modifier = Modifier, tint: Color = Navy) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.08f, h * 0.28f),
            size = androidx.compose.ui.geometry.Size(w * 0.84f, h * 0.58f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.10f, w * 0.10f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.08f))
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.34f, h * 0.12f),
            size = androidx.compose.ui.geometry.Size(w * 0.32f, h * 0.18f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.05f, w * 0.05f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.08f))
        drawCircle(color = tint, radius = w * 0.16f, center = androidx.compose.ui.geometry.Offset(w * 0.5f, h * 0.57f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.08f))
        drawCircle(color = tint, radius = w * 0.06f, center = androidx.compose.ui.geometry.Offset(w * 0.5f, h * 0.57f))
    }
}

/** Papelera dibujada con Canvas (tapa + contenedor), sin emojis. */
@Composable
fun TrashMark(modifier: Modifier = Modifier, tint: Color = Color(0xFFC62828)) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.40f, h * 0.10f), androidx.compose.ui.geometry.Offset(w * 0.60f, h * 0.10f), strokeWidth = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.12f, h * 0.20f), androidx.compose.ui.geometry.Offset(w * 0.88f, h * 0.20f), strokeWidth = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.22f, h * 0.30f),
            size = androidx.compose.ui.geometry.Size(w * 0.56f, h * 0.60f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.06f, w * 0.06f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.08f))
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.40f, h * 0.44f), androidx.compose.ui.geometry.Offset(w * 0.40f, h * 0.74f), strokeWidth = w * 0.07f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.60f, h * 0.44f), androidx.compose.ui.geometry.Offset(w * 0.60f, h * 0.74f), strokeWidth = w * 0.07f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

/** Triángulo de reproducción dibujado con Canvas. */
@Composable
fun PlayMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        val path = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.30f, h * 0.16f); lineTo(w * 0.82f, h * 0.50f); lineTo(w * 0.30f, h * 0.84f); close()
        }
        drawPath(path, tint)
    }
}

/** Dos barras de pausa dibujadas con Canvas. */
@Composable
fun PauseMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.20f, h * 0.16f),
            size = androidx.compose.ui.geometry.Size(w * 0.20f, h * 0.68f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.06f, w * 0.06f))
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.60f, h * 0.16f),
            size = androidx.compose.ui.geometry.Size(w * 0.20f, h * 0.68f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.06f, w * 0.06f))
    }
}

/** Check dibujado con Canvas (trazo grueso redondeado). */
@Composable
fun CheckMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        val path = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.14f, h * 0.54f); lineTo(w * 0.40f, h * 0.80f); lineTo(w * 0.88f, h * 0.22f)
        }
        drawPath(path, tint, style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.16f, cap = androidx.compose.ui.graphics.StrokeCap.Round, join = androidx.compose.ui.graphics.StrokeJoin.Round))
    }
}

/** Flecha circular de reintentar dibujada con Canvas (arco + cabeza). */
@Composable
fun RefreshMark(modifier: Modifier = Modifier, tint: Color = Navy) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawArc(color = tint, startAngle = -40f, sweepAngle = 280f, useCenter = false,
            topLeft = androidx.compose.ui.geometry.Offset(w * 0.16f, h * 0.16f),
            size = androidx.compose.ui.geometry.Size(w * 0.68f, h * 0.68f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.11f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
        val head = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.86f, h * 0.06f); lineTo(w * 0.98f, h * 0.34f); lineTo(w * 0.68f, h * 0.30f); close()
        }
        drawPath(head, tint)
    }
}

/** Lupa dibujada con Canvas (círculo + mango), para búsqueda. */
@Composable
fun SearchMark(modifier: Modifier = Modifier, tint: Color = Navy) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawCircle(color = tint, radius = w * 0.30f, center = androidx.compose.ui.geometry.Offset(w * 0.42f, h * 0.42f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.10f))
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.64f, h * 0.64f), androidx.compose.ui.geometry.Offset(w * 0.88f, h * 0.88f),
            strokeWidth = w * 0.12f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

/** Casita dibujada con Canvas (techo + paredes + puerta): Inicio. */
@Composable
fun HomeMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        val stroke = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round, join = androidx.compose.ui.graphics.StrokeJoin.Round)
        // techo
        val roof = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.08f, h * 0.48f); lineTo(w * 0.50f, h * 0.12f); lineTo(w * 0.92f, h * 0.48f)
        }
        drawPath(roof, tint, style = stroke)
        // paredes
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.20f, h * 0.42f),
            size = androidx.compose.ui.geometry.Size(w * 0.60f, h * 0.46f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.05f, w * 0.05f), style = stroke)
        // puerta
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.42f, h * 0.60f),
            size = androidx.compose.ui.geometry.Size(w * 0.16f, h * 0.28f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.06f, w * 0.06f))
    }
}

/** Dos personitas dibujadas con Canvas (cabezas + hombros): Conversación. */
@Composable
fun PeopleMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        // persona trasera (derecha, más pequeña)
        drawCircle(tint.copy(alpha = 0.65f), radius = w * 0.13f, center = androidx.compose.ui.geometry.Offset(w * 0.68f, h * 0.28f))
        drawRoundRect(color = tint.copy(alpha = 0.65f), topLeft = androidx.compose.ui.geometry.Offset(w * 0.52f, h * 0.50f),
            size = androidx.compose.ui.geometry.Size(w * 0.32f, h * 0.36f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.16f, w * 0.16f))
        // persona principal (frente, izquierda)
        drawCircle(tint, radius = w * 0.17f, center = androidx.compose.ui.geometry.Offset(w * 0.34f, h * 0.32f))
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.10f, h * 0.56f),
            size = androidx.compose.ui.geometry.Size(w * 0.48f, h * 0.38f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.20f, w * 0.20f))
    }
}

/** Libro abierto dibujado con Canvas: Biblioteca. */
@Composable
fun BookMark(modifier: Modifier = Modifier, tint: Color = Navy) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        val stroke = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.08f, cap = androidx.compose.ui.graphics.StrokeCap.Round, join = androidx.compose.ui.graphics.StrokeJoin.Round)
        val leftPage = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.50f, h * 0.28f)
            cubicTo(w * 0.36f, h * 0.16f, w * 0.20f, h * 0.14f, w * 0.08f, h * 0.20f)
            lineTo(w * 0.08f, h * 0.80f)
            cubicTo(w * 0.20f, h * 0.74f, w * 0.36f, h * 0.76f, w * 0.50f, h * 0.88f)
            close()
        }
        val rightPage = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.50f, h * 0.28f)
            cubicTo(w * 0.64f, h * 0.16f, w * 0.80f, h * 0.14f, w * 0.92f, h * 0.20f)
            lineTo(w * 0.92f, h * 0.80f)
            cubicTo(w * 0.80f, h * 0.74f, w * 0.64f, h * 0.76f, w * 0.50f, h * 0.88f)
            close()
        }
        drawPath(leftPage, tint, style = stroke)
        drawPath(rightPage, tint, style = stroke)
        drawLine(tint, androidx.compose.ui.geometry.Offset(w * 0.50f, h * 0.28f), androidx.compose.ui.geometry.Offset(w * 0.50f, h * 0.88f), strokeWidth = w * 0.08f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

/** Reloj con flecha dibujado con Canvas: Historial. */
@Composable
fun HistoryMark(modifier: Modifier = Modifier, tint: Color = Color.White) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawArc(color = tint, startAngle = -30f, sweepAngle = 300f, useCenter = false,
            topLeft = androidx.compose.ui.geometry.Offset(w * 0.18f, h * 0.18f),
            size = androidx.compose.ui.geometry.Size(w * 0.68f, h * 0.68f),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.10f, cap = androidx.compose.ui.graphics.StrokeCap.Round))
        val head = androidx.compose.ui.graphics.Path().apply {
            moveTo(w * 0.18f, h * 0.08f); lineTo(w * 0.34f, h * 0.10f); lineTo(w * 0.26f, h * 0.26f); close()
        }
        drawPath(head, tint)
        drawLine(tint, center, androidx.compose.ui.geometry.Offset(w * 0.52f, h * 0.34f), strokeWidth = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
        drawLine(tint, center, androidx.compose.ui.geometry.Offset(w * 0.64f, h * 0.56f), strokeWidth = w * 0.09f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

/** Barras dibujadas con Canvas: registro de modelos. */
@Composable
fun ChartMark(modifier: Modifier = Modifier, tint: Color = Turquoise) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.14f, h * 0.54f),
            size = androidx.compose.ui.geometry.Size(w * 0.18f, h * 0.34f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.04f, w * 0.04f))
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.41f, h * 0.28f),
            size = androidx.compose.ui.geometry.Size(w * 0.18f, h * 0.60f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.04f, w * 0.04f))
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.68f, h * 0.12f),
            size = androidx.compose.ui.geometry.Size(w * 0.18f, h * 0.76f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.04f, w * 0.04f))
    }
}

/** Marca de mano dibujada con Canvas (palma + dedos), sin emojis. */
@Composable
fun HandMark(modifier: Modifier = Modifier, tint: Color = Navy) {
    androidx.compose.foundation.Canvas(modifier = modifier) {
        val w = size.width; val h = size.height
        // palma
        drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * 0.28f, h * 0.42f),
            size = androidx.compose.ui.geometry.Size(w * 0.48f, h * 0.5f),
            cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.12f, w * 0.12f))
        // dedos (4 cápsulas)
        val fingerXs = listOf(0.30f, 0.45f, 0.60f, 0.73f)
        val fingerHs = listOf(0.34f, 0.42f, 0.40f, 0.30f)
        fingerXs.zip(fingerHs).forEach { (fx, fh) ->
            drawRoundRect(color = tint, topLeft = androidx.compose.ui.geometry.Offset(w * fx, h * (0.46f - fh)),
                size = androidx.compose.ui.geometry.Size(w * 0.11f, h * fh),
                cornerRadius = androidx.compose.ui.geometry.CornerRadius(w * 0.05f, w * 0.05f))
        }
        // pulgar
        drawLine(color = tint, start = androidx.compose.ui.geometry.Offset(w * 0.30f, h * 0.66f),
            end = androidx.compose.ui.geometry.Offset(w * 0.10f, h * 0.48f),
            strokeWidth = w * 0.13f, cap = androidx.compose.ui.graphics.StrokeCap.Round)
    }
}

@Composable
fun TopBar(title: String, badge: String, onBack: () -> Unit, dark: Boolean = false) {
    val fg = if (dark) Color.White else Navy
    Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onBack) { Icon(Icons.Filled.ArrowBack, contentDescription = "Regresar", tint = fg) }
        Text(title, fontSize = 19.sp, fontWeight = FontWeight.Bold, color = fg)
        Spacer(Modifier.weight(1f))
        Text(badge, fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Turquoise)
    }
    Box(Modifier.fillMaxWidth().height(1.dp).background(if (dark) Color(0xFF26384A) else Color(0xFFE3EAF1)))
}

@Composable
fun SettingsDialog(onDismiss: () -> Unit, onOpenHistory: () -> Unit, onOpenModels: () -> Unit) {
    val context = LocalContext.current
    var camera by remember { mutableStateOf(Prefs.cameraFacing(context)) }
    var speed by remember { mutableStateOf(Prefs.playbackSpeed(context)) }
    var ttsRate by remember { mutableStateOf(Prefs.ttsRate(context)) }
    var textScale by remember { mutableStateOf(Prefs.textScale(context)) }
    var lang by remember { mutableStateOf("ASL") } // ASL-only desde V6.0 (única lengua de la app)
    var offline by remember { mutableStateOf(Prefs.offlineMode(context)) }
    var provider by remember { mutableStateOf(Prefs.aiProvider(context)) }
    var consent by remember { mutableStateOf(Prefs.remoteConsent(context)) }
    var showDiag by remember { mutableStateOf(Prefs.showDiagnostics(context)) }
    androidx.compose.material3.AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Configuración") },
        text = {
            Column {
                Text("Lengua de la app: ASL · EE. UU. (edición ASL-only)", fontWeight = FontWeight.Bold)
                Text("Modo sin conexión: ${if (offline) "sí (local)" else "no"}", fontWeight = FontWeight.Bold)
                Row {
                    TextButton(onClick = { offline = true; Prefs.setOfflineMode(context, true) }) { Text(if (offline) "● Sí" else "○ Sí") }
                    TextButton(onClick = { offline = false; Prefs.setOfflineMode(context, false) }) { Text(if (!offline) "● No" else "○ No") }
                }
                Text("Proveedor de IA conversacional: $provider", fontWeight = FontWeight.Bold)
                Row {
                    TextButton(onClick = { provider = "LOCAL"; Prefs.setAiProvider(context, provider) }) { Text(if (provider == "LOCAL") "● Local" else "○ Local") }
                    TextButton(onClick = { provider = "REMOTE"; Prefs.setAiProvider(context, provider) }) { Text(if (provider == "REMOTE") "● Remoto" else "○ Remoto") }
                }
                Text("Consentimiento para proveedor remoto: ${if (consent) "sí" else "no"} (sin endpoint configurado no se envía nada)", fontSize = 12.sp)
                Row {
                    TextButton(onClick = { consent = true; Prefs.setRemoteConsent(context, true) }) { Text(if (consent) "● Autorizo" else "○ Autorizo") }
                    TextButton(onClick = { consent = false; Prefs.setRemoteConsent(context, false) }) { Text(if (!consent) "● No autorizo" else "○ No autorizo") }
                }
                Text("Panel de diagnóstico en Reconocer: ${if (showDiag) "visible" else "oculto"}")
                Row {
                    TextButton(onClick = { showDiag = true; Prefs.setShowDiagnostics(context, true) }) { Text(if (showDiag) "● Visible" else "○ Visible") }
                    TextButton(onClick = { showDiag = false; Prefs.setShowDiagnostics(context, false) }) { Text(if (!showDiag) "● Oculto" else "○ Oculto") }
                }
                Text("Cámara preferida: $camera", fontWeight = FontWeight.Bold)
                Row {
                    TextButton(onClick = { camera = "FRONT"; Prefs.setCameraFacing(context, camera) }) { Text("Frontal") }
                    TextButton(onClick = { camera = "BACK"; Prefs.setCameraFacing(context, camera) }) { Text("Trasera") }
                }
                Text("Velocidad de reproducción: ${"%.2f".format(speed)}×")
                Slider(value = speed, onValueChange = { speed = it; Prefs.setPlaybackSpeed(context, it) }, valueRange = 0.5f..1.5f, steps = 3)
                Text("Velocidad de voz: ${"%.2f".format(ttsRate)}×")
                Slider(value = ttsRate, onValueChange = { ttsRate = it; Prefs.setTtsRate(context, it) }, valueRange = 0.7f..1.4f, steps = 6)
                Text("Tamaño del texto: ${"%.1f".format(textScale)}×")
                Slider(value = textScale, onValueChange = { textScale = it; Prefs.setTextScale(context, it) }, valueRange = 0.9f..1.3f, steps = 3)
                Spacer(Modifier.height(8.dp))
                TextButton(onClick = onOpenHistory) { Text("Ver historial") }
                TextButton(onClick = onOpenModels) { Text("Ver registro de modelos") }
                Spacer(Modifier.height(4.dp))
                Text("LSP Connect V6.10 ASL-only — Datasets: SignAlphaSet (estático) + ASL_dynamic (dinámico); sin registro ni subida de datos por defecto.", fontSize = 12.sp, color = Color(0xFF63778A))
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Cerrar") } }
    )
}

@Composable
fun BottomNavBar(current: Screen, onNavigate: (Screen) -> Unit) {
    val items = listOf(
        Screen.HOME to "Inicio",
        Screen.CONVERSATION to "Conversación",
        Screen.LIBRARY to "Biblioteca",
        Screen.PRACTICE to "Practicar",
        Screen.HISTORY to "Historial"
    )
    Row(
        modifier = Modifier.fillMaxWidth().background(Color(0xFF0D141B)).padding(horizontal = 6.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.SpaceEvenly,
        verticalAlignment = Alignment.CenterVertically
    ) {
        items.forEach { (dest, label) ->
            val active = current == dest || (dest == Screen.CONVERSATION && current == Screen.SIGN_ES)
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.weight(1f).clickable { onNavigate(dest) }.padding(vertical = 4.dp)
            ) {
                Box(
                    Modifier.size(width = 26.dp, height = 4.dp)
                        .background(if (active) Turquoise else Color.Transparent, RoundedCornerShape(2.dp))
                )
                Spacer(Modifier.height(3.dp))
                val iconTint = if (active) Color.White else Color(0xFF8AA0B4)
                when (dest) {
                    Screen.HOME -> HomeMark(Modifier.size(23.dp), tint = iconTint)
                    Screen.CONVERSATION -> PeopleMark(Modifier.size(24.dp), tint = iconTint)
                    Screen.LIBRARY -> BookMark(Modifier.size(23.dp), tint = iconTint)
                    Screen.PRACTICE -> HandMark(Modifier.size(23.dp), tint = iconTint)
                    else -> HistoryMark(Modifier.size(23.dp), tint = iconTint)
                }
                Spacer(Modifier.height(2.dp))
                Text(
                    label, fontSize = 10.sp,
                    fontWeight = if (active) FontWeight.Bold else FontWeight.Normal,
                    color = if (active) Color.White else Color(0xFF8AA0B4)
                )
            }
        }
    }
}

@Composable
fun ModelsScreen(language: String, onBack: () -> Unit) {
    val context = LocalContext.current
    val langId = LanguageManager.byCode(language).id
    var models by remember(langId) { mutableStateOf<List<com.lspconnect.data.ModelInfo>>(emptyList()) }
    LaunchedEffect(langId) {
        models = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            SignLibraryRepository.registry(context).filter { it.languageId == langId }
        }
    }
    Column(modifier = Modifier.fillMaxSize().background(Color(0xFFF7F9FB))) {
        TopBar("Registro de modelos", language, onBack)
        if (models.isEmpty()) {
            Text("Cargando registro…", modifier = Modifier.padding(16.dp), color = Color(0xFF63778A))
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                items(models, key = { it.modelId }) { m ->
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(16.dp),
                        colors = CardDefaults.cardColors(containerColor = Color.White)
                    ) {
                        Column(Modifier.padding(14.dp)) {
                            Text(m.modelId, fontSize = 17.sp, fontWeight = FontWeight.Bold, color = Navy)
                            Text("Dataset: ${m.datasetId} · Versión: ${m.version} · Formato: ${m.format}", fontSize = 12.sp, color = Color(0xFF33475B))
                            Text("Clases: ${m.classes} · Entrada: ${m.inputDim} dims · Secuencia: ${m.seqLen}", fontSize = 12.sp, color = Color(0xFF33475B))
                            if (m.inputShape.isNotEmpty()) Text("Contrato ONNX: ${m.inputType} ${m.inputShape} → ${m.outputShape} (verificado al cargar)", fontSize = 11.sp, color = Color(0xFF0F766E))
                            Text("Normalización: ${m.normalization}", fontSize = 12.sp, color = Color(0xFF63778A))
                            Text("Umbral de abstención: ${m.threshold ?: "—"}", fontSize = 12.sp, color = Color(0xFF63778A))
                            Text("Métricas verificadas: ${m.metricsNote}", fontSize = 12.sp, color = Color(0xFF33475B))
                            Text("Archivo: ${m.file}", fontSize = 11.sp, color = Color(0xFF8A9BAE))
                            Text("SHA-256: ${m.sha256 ?: "—"}", fontSize = 10.sp, color = Color(0xFF8A9BAE))
                            Text("Origen: ${m.sourceExperiment}", fontSize = 11.sp, color = Color(0xFF8A9BAE))
                            Text("Fecha de entrenamiento: no registrada en el experimento de origen (ver informe de la fase)", fontSize = 11.sp, color = Color(0xFF8A9BAE))
                        }
                    }
                }
            }
        }
    }
}
