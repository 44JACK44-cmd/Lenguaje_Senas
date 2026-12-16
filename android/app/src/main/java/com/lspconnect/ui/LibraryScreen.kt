package com.lspconnect.ui

import android.net.Uri
import android.widget.VideoView
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.lspconnect.HandMark
import com.lspconnect.SearchMark
import com.lspconnect.TopBar
import com.lspconnect.data.AppDatabase
import com.lspconnect.data.FavoriteEntry
import com.lspconnect.data.DatasetInfo
import com.lspconnect.data.SignEntry
import com.lspconnect.data.SignLibraryRepository
import com.lspconnect.ml.ReferenceSequences
import com.lspconnect.data.filterSignEntries
import com.lspconnect.data.libraryCoverage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun LibraryScreen(
    language: String,
    onBack: () -> Unit,
    onPractice: (SignEntry) -> Unit
) {
    val context = LocalContext.current
    val isAsl = language == "ASL"
    val languageId = if (isAsl) "asl-US" else "lsp-PE"
    var entries by remember(language) { mutableStateOf<List<SignEntry>>(emptyList()) }
    var favoriteIds by remember(language) { mutableStateOf<Set<String>>(emptySet()) }
    var loading by remember(language) { mutableStateOf(true) }
    var query by remember(language) { mutableStateOf("") }
    var dataset by remember(language) { mutableStateOf<String?>(null) }
    var onlyVisual by remember(language) { mutableStateOf(false) }
    var onlyModel by remember(language) { mutableStateOf(false) }
    var favoritesOnly by remember(language) { mutableStateOf(false) }
    var selected by remember(language) { mutableStateOf<SignEntry?>(null) }
    var catalog by remember { mutableStateOf<List<DatasetInfo>>(emptyList()) }
    var refKeys by remember { mutableStateOf<Set<String>>(emptySet()) }
    var typeFilter by remember(language) { mutableStateOf("ALL") }
    var selectedDataset by remember { mutableStateOf<DatasetInfo?>(null) }

    LaunchedEffect(language) {
        loading = true
        val loaded = withContext(Dispatchers.IO) { SignLibraryRepository.forLanguage(context, languageId) }
        val favs = withContext(Dispatchers.IO) { AppDatabase.get(context).libraryDao().favoriteIds() }
        // Solo datasets con recursos reales en la app (Sesiones/FAHXZY/PUCP305 no aportan
        // material multimedia embarcado: fuera del explorador para no confundir).
        catalog = withContext(Dispatchers.IO) {
            SignLibraryRepository.datasetCatalog(context).filter {
                it.datasetId in setOf("DGI156", "Aprendo", "SignAlphaSet", "ASL_dynamic") && it.languageId == languageId
            }
        }
        withContext(Dispatchers.IO) { ReferenceSequences.preload(context.applicationContext) }
        refKeys = ReferenceSequences.keys()
        entries = loaded
        favoriteIds = favs.toSet().filter { it.startsWith(if (isAsl) "asl:" else "lsp:") }.toSet()
        loading = false
    }

    val refKeysNorm by remember(refKeys) { mutableStateOf(refKeys.map { it.lowercase() }.toSet()) }
    fun hasReference(e: SignEntry): Boolean =
        e.datasets.any { ds -> "$languageId|$ds|${e.gloss}".lowercase() in refKeysNorm }

    fun toggleFavorite(entry: SignEntry) {
        val currently = entry.id in favoriteIds
        favoriteIds = if (currently) favoriteIds - entry.id else favoriteIds + entry.id
        CoroutineScope(Dispatchers.IO).launch {
            val dao = AppDatabase.get(context).libraryDao()
            if (currently) dao.removeFavorite(entry.id)
            else dao.addFavorite(FavoriteEntry(entry.id, entry.languageId, entry.gloss, System.currentTimeMillis()))
        }
    }

    if (selected != null) {
        val entry = selected!!
        BackHandler { selected = null }
        SignDetailScreen(
            entry = entry,
            isFavorite = entry.id in favoriteIds,
            onToggleFavorite = { toggleFavorite(entry) },
            onPractice = { onPractice(entry) },
            onBack = { selected = null }
        )
        return
    }

    val filtered = remember(entries, query, dataset, onlyVisual, onlyModel, favoritesOnly, favoriteIds, typeFilter, refKeys) {
        val base = filterSignEntries(entries, query, dataset, onlyVisual, onlyModel, favoritesOnly, favoriteIds)
        when (typeFilter) {
            "VIDEO" -> base.filter { it.hasVideoInApp }
            "IMAGE" -> base.filter { it.hasImage }
            "COORDS" -> base.filter { e -> hasReference(e) }
            else -> base
        }
    }
    val coverage = remember(entries) { libraryCoverage(entries) }
    val datasetOptions = remember(entries) { listOf<String?>(null) + entries.flatMap { it.datasets }.distinct().sorted() }

    Column(modifier = Modifier.fillMaxSize().background(Color(0xFFF7F9FB))) {
        TopBar("Biblioteca", language, onBack)
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
            OutlinedTextField(
                value = query, onValueChange = { query = it },
                placeholder = { Text("Buscar por glosa o nombre…") },
                modifier = Modifier.fillMaxWidth(), singleLine = true,
                shape = RoundedCornerShape(14.dp)
            )
            Spacer(Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                datasetOptions.forEach { ds ->
                    val label = ds ?: "Todos"
                    val active = dataset == ds
                    Button(
                        onClick = { dataset = ds },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (active) Navy else Color(0xFFDCE6F0),
                            contentColor = if (active) Color.White else Navy
                        ),
                        shape = RoundedCornerShape(12.dp)
                    ) { Text(label) }
                }
            }
            Spacer(Modifier.height(6.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChipToggle("Con media", onlyVisual) { onlyVisual = it }
                FilterChipToggle("Reconocibles", onlyModel) { onlyModel = it }
                FilterChipToggle("Favoritos", favoritesOnly) { favoritesOnly = it }
            }
            Spacer(Modifier.height(6.dp))
            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                listOf("ALL" to "Todo recurso", "VIDEO" to "Video", "IMAGE" to "Imagen", "COORDS" to "Coordenadas").forEach { (code, label) ->
                    Button(
                        onClick = { typeFilter = code },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (typeFilter == code) Navy else Color(0xFFDCE6F0),
                            contentColor = if (typeFilter == code) Color.White else Navy
                        ),
                        shape = RoundedCornerShape(12.dp)
                    ) { Text(if (typeFilter == code) "● $label" else label, fontSize = 12.sp) }
                }
            }
            Spacer(Modifier.height(8.dp))
            if (catalog.isNotEmpty()) {
                Text("Datasets (explorador)", fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Navy)
                Row(
                    modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(top = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    catalog.forEach { ds ->
                        val activeDs = selectedDataset?.datasetId == ds.datasetId
                        Card(
                            modifier = Modifier.clickable {
                                selectedDataset = ds
                                if (ds.datasetId in listOf("DGI156", "Aprendo", "SignAlphaSet", "ASL_dynamic")) dataset = ds.datasetId
                            }.border(if (activeDs) 2.dp else 1.dp, if (activeDs) Turquoise else Color(0xFFC9D6E3), RoundedCornerShape(12.dp)),
                            shape = RoundedCornerShape(12.dp),
                            colors = CardDefaults.cardColors(containerColor = Color.White)
                        ) {
                            Column(Modifier.padding(10.dp)) {
                                Text(ds.displayName, fontSize = 13.sp, fontWeight = FontWeight.Bold, color = Navy)
                                Text("${ds.languageId} · ${ds.status}", fontSize = 11.sp, color = Color(0xFF63778A))
                            }
                        }
                    }
                }
                selectedDataset?.let { ds ->
                    Spacer(Modifier.height(8.dp))
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFFF0F6FB))
                    ) {
                        Column(Modifier.padding(12.dp)) {
                            Text("${ds.displayName} — ${ds.status}", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Navy)
                            Text("Licencia: ${ds.license}", fontSize = 12.sp, color = Color(0xFF33475B))
                            ds.counts.forEach { (k, v) -> Text("$k: $v", fontSize = 12.sp, color = Color(0xFF33475B)) }
                            Text("Recursos: ${ds.resourceTypes.joinToString(", ")}", fontSize = 12.sp, color = Color(0xFF33475B))
                            Text(ds.note, fontSize = 11.sp, color = Color(0xFF63778A))
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
            }
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                colors = CardDefaults.cardColors(containerColor = Color.White)
            ) {
                Column(Modifier.padding(12.dp)) {
                    Text("Cobertura (${if (isAsl) "ASL" else "LSP"})", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Navy)
                    Text(
                        "Clases en biblioteca: ${coverage.total} · con referencia visual: ${coverage.withVisualReference} " +
                            "(video ${coverage.withVideo}, imagen ${coverage.withImage}) · en algún modelo: ${coverage.inModel} · " +
                            "verificadas por humanos: ${coverage.verified} · pendientes: ${coverage.pending}",
                        fontSize = 12.sp, color = Color(0xFF33475B)
                    )
                    Text(
                        "Tener datos/referencia NO significa que el modelo reconozca la seña.",
                        fontSize = 11.sp, color = Color(0xFF8A9BAE)
                    )
                }
            }
        }
        if (loading) {
            Text("Cargando biblioteca…", modifier = Modifier.padding(16.dp), color = Color(0xFF63778A))
        } else if (filtered.isEmpty()) {
            Text("Sin resultados para los filtros actuales.", modifier = Modifier.padding(16.dp), color = Color(0xFF63778A))
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(horizontal = 14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(filtered, key = { it.id }) { e ->
                    Card(
                        modifier = Modifier.fillMaxWidth().clickable { selected = e },
                        shape = RoundedCornerShape(14.dp),
                        colors = CardDefaults.cardColors(containerColor = Color.White)
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val thumb by produceState<android.graphics.Bitmap?>(null, e.id) {
                                value = withContext(Dispatchers.IO) {
                                    try {
                                        val path = when {
                                            e.hasVideoInApp && e.videoFile != null -> "signs_thumbs/${e.videoFile.removeSuffix(".mp4")}.jpg"
                                            e.hasImage && e.imageFile != null -> "asl_letters/${e.imageFile}"
                                            else -> "asl_dyn_thumbs/${e.gloss}.jpg"
                                        }
                                        context.assets.open(path).use { android.graphics.BitmapFactory.decodeStream(it) }
                                    } catch (_: Exception) { null }
                                }
                            }
                            if (thumb != null) {
                                Image(
                                    bitmap = thumb!!.asImageBitmap(), contentDescription = "Miniatura de ${e.gloss}",
                                    modifier = Modifier.size(56.dp).clip(RoundedCornerShape(10.dp)),
                                    contentScale = ContentScale.Crop
                                )
                                Spacer(Modifier.width(10.dp))
                            }
                            Column(Modifier.weight(1f)) {
                                Text(e.gloss, fontSize = 16.sp, fontWeight = FontWeight.Bold, color = Navy)
                                Text(
                                    e.datasets.joinToString(" · ") + " · " + e.status.replace("_", " "),
                                    fontSize = 12.sp, color = Color(0xFF63778A)
                                )
                            }
                            if (e.hasVisualReference) Badge(if (e.hasVideoInApp) "Video" else "Imagen", Color(0xFF0F766E))
                            if (e.inModel) Badge("En modelo", Color(0xFF1565C0))
                            TextButton(onClick = { toggleFavorite(e) }) {
                                Text(if (e.id in favoriteIds) "★" else "☆", color = Color(0xFFF9A825), fontSize = 20.sp)
                            }
                        }
                    }
                }
                item { Spacer(Modifier.height(16.dp)) }
            }
        }
    }
}

@Composable
private fun FilterChipToggle(label: String, active: Boolean, onChange: (Boolean) -> Unit) {
    Button(
        onClick = { onChange(!active) },
        colors = ButtonDefaults.buttonColors(
            containerColor = if (active) Turquoise else Color(0xFFD9F2EE),
            contentColor = if (active) Color.White else Navy
        ),
        shape = RoundedCornerShape(12.dp)
    ) { Text(if (active) "● $label" else "○ $label", fontSize = 13.sp) }
}

@Composable
fun Badge(text: String, color: Color) {
    Text(
        text, fontSize = 11.sp, fontWeight = FontWeight.Bold, color = Color.White,
        modifier = Modifier.background(color, RoundedCornerShape(8.dp)).padding(horizontal = 8.dp, vertical = 3.dp)
    )
}

@Composable
fun SignDetailScreen(
    entry: SignEntry,
    isFavorite: Boolean,
    onToggleFavorite: () -> Unit,
    onPractice: () -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val isAsl = entry.languageId == "asl-US"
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
                    val fileNames = context.assets.list("signs")?.toSet() ?: emptySet()
                    if (entry.videoFile in fileNames) {
                        val tmp = File(context.cacheDir, entry.videoFile)
                        if (!tmp.exists()) context.assets.open("signs/${entry.videoFile}").use { input -> tmp.outputStream().use { input.copyTo(it) } }
                        tmp
                    } else null
                } catch (_: Exception) { null }
            }
        } else null
    }

    Column(modifier = Modifier.fillMaxSize().background(Color(0xFFF7F9FB)).verticalScroll(rememberScrollState())) {
        TopBar("Detalle de seña", if (isAsl) "ASL" else "LSP", onBack)
        Column(Modifier.padding(16.dp)) {
            Text(entry.gloss, fontSize = 28.sp, fontWeight = FontWeight.Bold, color = Navy)
            Text("ID: ${entry.id}", fontSize = 12.sp, color = Color(0xFF63778A))
            Spacer(Modifier.height(8.dp))
            Card(shape = RoundedCornerShape(16.dp), colors = CardDefaults.cardColors(containerColor = Color.White)) {
                Column(Modifier.padding(14.dp)) {
                    DetailLine("Lengua", if (isAsl) "American Sign Language (asl-US)" else "Lengua de Señas Peruana (lsp-PE)")
                    DetailLine("Dataset(s)", entry.datasets.joinToString(", "))
                    DetailLine("Glosa original", entry.gloss)
                    DetailLine("Referencia visual", if (entry.hasVisualReference) "Disponible en la app" else "Sin video/imagen incluido")
                    DetailLine("Reconstrucción de landmarks", if (entry.inModel) "Disponible (secuencia real bodyrel90)" else "No disponible")
                    DetailLine("En modelo de reconocimiento", if (entry.inModel) "Sí" else "No")
                    if (!isAsl) {
                        DetailLine("En modelo DGI156", if (entry.inModelDgi) "Sí" else "No")
                        DetailLine("En modelo Aprendo", if (entry.inModelAprendo) "Sí" else "No")
                    }
                    DetailLine("Verificación humana", if (entry.verified) "Verificada" else "Pendiente (etiqueta provisional)")
                    DetailLine("Estado", entry.status)
                }
            }
            Spacer(Modifier.height(12.dp))
            Box(
                modifier = Modifier.fillMaxWidth().aspectRatio(4f / 3f)
                    .background(Color(0xFFE8EEF4), RoundedCornerShape(16.dp))
                    .border(2.dp, Turquoise, RoundedCornerShape(16.dp)),
                contentAlignment = Alignment.Center
            ) {
                when {
                    imageBitmap != null -> Image(
                        bitmap = imageBitmap!!.asImageBitmap(),
                        contentDescription = "Imagen de referencia de ${entry.gloss}",
                        modifier = Modifier.fillMaxSize().padding(8.dp),
                        contentScale = ContentScale.Fit
                    )
                    videoPath != null -> AndroidView(
                        factory = { ctx ->
                            VideoView(ctx).also { vv -> videoViewRef = vv }
                        },
                        update = { vv ->
                            val path = videoPath!!.absolutePath
                            if (vv.tag != path) {
                                vv.setTag(path)
                                vv.setVideoURI(Uri.fromFile(videoPath!!))
                            }
                        },
                        modifier = Modifier.fillMaxSize()
                    )
                    else -> Text(
                        if (entry.hasVisualReference) "La referencia está marcada pero el archivo no está incluido en esta versión."
                        else "Sin referencia visual incluida para esta seña.",
                        color = Color(0xFF63778A), fontSize = 14.sp, modifier = Modifier.padding(16.dp)
                    )
                }
            }
            if (videoPath != null) {
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { videoViewRef?.start() }) { Text("Reproducir") }
                    OutlinedButton(onClick = { videoViewRef?.pause() }) { Text("Pausar") }
                    OutlinedButton(onClick = { videoViewRef?.seekTo(0); videoViewRef?.start() }) { Text("Repetir") }
                }
            }
            val refFrames by produceState<List<FloatArray>?>(null, entry.id) {
                value = withContext(Dispatchers.IO) {
                    ReferenceSequences.preload(context.applicationContext)
                    ReferenceSequences.get(entry.languageId, entry.datasets, entry.gloss)
                }
            }
            if (refFrames != null) {
                Spacer(Modifier.height(14.dp))
                Text("Reconstrucción desde landmarks reales", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = Navy)
                Spacer(Modifier.height(6.dp))
                LandmarkSequencePlayer(
                    frames = refFrames!!,
                    sourceLabel = "Fuente: ${ReferenceSequences.sourceOf(entry.languageId, entry.datasets, entry.gloss) ?: entry.id} · features bodyrel90 (32 frames)",
                    modifier = Modifier.fillMaxWidth(),
                    canvasHeightDp = 200
                )
            }
            Spacer(Modifier.height(14.dp))
            Button(onClick = onPractice, modifier = Modifier.fillMaxWidth(), colors = ButtonDefaults.buttonColors(containerColor = Navy)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    HandMark(Modifier.size(21.dp), tint = Color.White)
                    Spacer(Modifier.width(8.dp))
                    Text("Practicar")
                }
            }
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = {
                val q = java.net.URLEncoder.encode(
                    if (isAsl) "American Sign Language ${entry.gloss} sign" else "lengua de señas peruana ${entry.gloss.replace("_", " ")}",
                    "UTF-8")
                try {
                    context.startActivity(android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse("https://www.google.com/search?q=$q")))
                } catch (_: Exception) { }
            }, modifier = Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    SearchMark(Modifier.size(19.dp), tint = Navy)
                    Spacer(Modifier.width(8.dp))
                    Text("Buscar en la web")
                }
            }
            Text("Abre tu navegador con una búsqueda sobre esta glosa. La app no envía tu cámara ni tus datos.", fontSize = 11.sp, color = Color(0xFF63778A))
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onToggleFavorite, modifier = Modifier.fillMaxWidth()) {
                Text(if (isFavorite) "★ En favoritos" else "☆ Añadir a favoritos")
            }
            Spacer(Modifier.height(8.dp))
            Text(
                "Las etiquetas proceden de los datasets y aún no han sido verificadas por revisores humanos.",
                fontSize = 12.sp, color = Color(0xFF8A9BAE)
            )
        }
    }
}

@Composable
private fun DetailLine(label: String, value: String) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 3.dp)) {
        Text(label + ": ", fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Navy, modifier = Modifier.weight(1f))
        Text(value, fontSize = 14.sp, color = Color(0xFF10202E), modifier = Modifier.weight(1.4f))
    }
}
