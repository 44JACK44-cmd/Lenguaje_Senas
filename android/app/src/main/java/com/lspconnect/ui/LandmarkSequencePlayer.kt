package com.lspconnect.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.lspconnect.ml.LandmarkRenderer
import kotlinx.coroutines.delay

/**
 * Reproductor de una secuencia real de landmarks (bodyrel90) con controles:
 * reproducir/pausar, paso de frame, velocidad y scrub. La etiqueta de
 * reconstrucción es siempre visible: no es un vídeo de la persona.
 */
@Composable
fun LandmarkSequencePlayer(
    frames: List<FloatArray>,
    sourceLabel: String,
    modifier: Modifier = Modifier,
    compact: Boolean = false,
    canvasHeightDp: Int = 180
) {
    if (frames.isEmpty()) {
        Text("Sin secuencia de landmarks disponible.", color = Color(0xFF63778A), fontSize = 13.sp)
        return
    }
    var idx by remember(frames) { mutableIntStateOf(0) }
    var playing by remember(frames) { mutableStateOf(false) }
    var speed by remember(frames) { mutableStateOf(1f) }
    val bounds = remember(frames) { LandmarkRenderer.sequenceBounds(frames) }

    LaunchedEffect(playing, speed, frames) {
        if (playing) {
            while (true) {
                delay((1000.0 / (12.0 * speed)).toLong().coerceAtLeast(16))
                idx = (idx + 1) % frames.size
            }
        }
    }

    Column(modifier = modifier) {
        Box(
            modifier = Modifier.fillMaxWidth().height(canvasHeightDp.dp)
                .background(Color(0xFF0D141B), RoundedCornerShape(14.dp))
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val fr = LandmarkRenderer.framePoints(frames[idx.coerceIn(0, frames.lastIndex)])
                fun view(pts: List<FloatArray>): List<Offset> =
                    LandmarkRenderer.mapToView(pts, bounds, size.width, size.height).map { Offset(it[0], it[1]) }
                val shL = view(listOf(LandmarkRenderer.SHOULDER_LEFT))[0]
                val shR = view(listOf(LandmarkRenderer.SHOULDER_RIGHT))[0]
                val lw = view(listOf(fr.leftWrist))[0]
                val rw = view(listOf(fr.rightWrist))[0]
                drawCircle(Color(0xFFFFC400), radius = 6f, center = shL)
                drawCircle(Color(0xFFFFC400), radius = 6f, center = shR)
                drawLine(Color(0xFF90A4AE), shL, shR, strokeWidth = 5f, cap = StrokeCap.Round)
                if (fr.leftPresent) drawLine(Color(0xFF90A4AE), shL, lw, strokeWidth = 5f, cap = StrokeCap.Round)
                if (fr.rightPresent) drawLine(Color(0xFF90A4AE), shR, rw, strokeWidth = 5f, cap = StrokeCap.Round)
                fun drawHand(pts: List<Offset>, color: Color) {
                    for ((a, b) in LandmarkRenderer.HAND_CONNECTIONS) {
                        if (a < pts.size && b < pts.size) drawLine(color, pts[a], pts[b], strokeWidth = 3.5f, cap = StrokeCap.Round)
                    }
                    for (p in pts) drawCircle(color, radius = 4.5f, center = p)
                }
                if (fr.leftPresent) drawHand(view(fr.leftHand), Color(0xFF00C853))
                if (fr.rightPresent) drawHand(view(fr.rightHand), Color(0xFF2979FF))
            }
            Text(
                "Representación reconstruida de landmarks",
                color = Color.White, fontSize = 10.sp, fontWeight = FontWeight.Bold,
                modifier = Modifier.align(Alignment.TopStart).padding(8.dp)
                    .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
            Text(
                if (frPresent(frames[idx.coerceIn(0, frames.lastIndex)])) "muñecas detectadas en la muestra" else "sin manos en este frame (muestra real)",
                color = Color(0xFFC7D5E4), fontSize = 10.sp,
                modifier = Modifier.align(Alignment.TopEnd).padding(8.dp)
                    .background(Color.Black.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            OutlinedButton(onClick = { playing = !playing }) { Text(if (playing) "Pausar" else "Reproducir", fontSize = 12.sp) }
            OutlinedButton(onClick = { playing = false; idx = (idx - 1).coerceAtLeast(0) }) { Text("−1 frame", fontSize = 12.sp) }
            OutlinedButton(onClick = { playing = false; idx = (idx + 1).coerceAtMost(frames.lastIndex) }) { Text("+1 frame", fontSize = 12.sp) }
            TextButton(onClick = { speed = when (speed) { 0.5f -> 1f; 1f -> 2f; else -> 0.5f } }) {
                Text("Velocidad ${speed}×", fontSize = 12.sp)
            }
            Text("Frame ${idx + 1}/${frames.size}", fontSize = 12.sp, color = Color(0xFF63778A))
        }
        if (!compact) {
            Slider(
                value = idx.toFloat(),
                onValueChange = { playing = false; idx = it.toInt().coerceIn(0, frames.lastIndex) },
                valueRange = 0f..frames.lastIndex.toFloat()
            )
            Text(sourceLabel, fontSize = 11.sp, color = Color(0xFF8A9BAE))
        }
    }
}

private fun frPresent(frame: FloatArray): Boolean = frame.size > 89 && (frame[44] != 0f || frame[89] != 0f)
