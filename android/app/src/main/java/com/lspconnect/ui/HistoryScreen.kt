package com.lspconnect.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.lspconnect.TopBar
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.HistoryEntry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(onBack: () -> Unit, language: String = "LSP") {
    val context = LocalContext.current
    var entries by remember { mutableStateOf<List<HistoryEntry>>(emptyList()) }
    var attempts by remember { mutableStateOf(0) }
    var correctMatches by remember { mutableStateOf(0) }
    var favorites by remember { mutableStateOf(0) }
    LaunchedEffect(Unit) {
        entries = withContext(Dispatchers.IO) { AppDatabase.get(context).historyDao().latest() }
        attempts = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().practiceCount() }
        correctMatches = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().practiceCorrectCount() }
        favorites = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().favorites().size }
    }
    Column(modifier = Modifier.fillMaxSize().background(Color(0xFFF7F9FB))) {
        TopBar("Historial", language, onBack)
        Column(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 8.dp)
                .background(Color.White, androidx.compose.foundation.shape.RoundedCornerShape(14.dp)).padding(12.dp)
        ) {
            Text("Progreso local de práctica", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Navy)
            Text(
                "Intentos registrados: $attempts · coincidencias modelo↔meta: $correctMatches · favoritos: $favorites",
                fontSize = 12.sp, color = Color(0xFF33475B)
            )
            Text("Sin niveles de dominio inventados: son conteos de tus registros locales.", fontSize = 11.sp, color = Color(0xFF8A9BAE))
        }
        Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Registros locales (sin vídeos ni audios)", fontSize = 13.sp, color = Color(0xFF63778A))
            Spacer(Modifier.weight(1f))
            TextButton(onClick = {
                CoroutineScope(Dispatchers.IO).launch {
                    AppDatabase.get(context).historyDao().clearAll()
                    withContext(Dispatchers.Main) { entries = emptyList() }
                }
            }) {
                Icon(Icons.Filled.Delete, contentDescription = "Borrar todo")
                Text(" Borrar todo")
            }
        }
        if (entries.isEmpty()) {
            Text("Todavía no hay registros.", modifier = Modifier.padding(16.dp), color = Color(0xFF63778A))
        } else {
            val fmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm", Locale("es", "PE")) }
            LazyColumn(modifier = Modifier.padding(horizontal = 14.dp), verticalArrangement = androidx.compose.foundation.layout.Arrangement.spacedBy(8.dp)) {
                items(entries) { e ->
                    Column(modifier = Modifier.fillMaxWidth().background(Color.White, androidx.compose.foundation.shape.RoundedCornerShape(14.dp)).padding(12.dp)) {
                        Text(
                            when (e.direction) { "SENAS_ES" -> "Señas → español"; else -> "Español → señas" },
                            fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Navy
                        )
                        Text(e.text, fontSize = 16.sp, color = Color(0xFF10202E))
                        Text("${fmt.format(Date(e.timestampMs))} · ${e.model}" +
                            if (e.confidence > 0f) " · confianza ${"%.0f".format(e.confidence * 100)}%" else "",
                            fontSize = 12.sp, color = Color(0xFF8A9BAE))
                    }
                }
                item { Spacer(Modifier.height(12.dp)) }
            }
        }
    }
}
