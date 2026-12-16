package com.lspconnect.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val Navy = Color(0xFF0B2C4A)
val Turquoise = Color(0xFF14B8A6)
val TurquoiseDark = Color(0xFF0F766E)
val CardBlue = Color(0xFF123A5F)

private val LightColors = lightColorScheme(
    primary = Navy,
    secondary = Turquoise,
    background = Color(0xFFF7F9FB),
    surface = Color.White,
    onPrimary = Color.White,
    onSecondary = Color.White,
    onBackground = Color(0xFF10202E),
    onSurface = Color(0xFF10202E)
)

@Composable
fun LSPConnectTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = LightColors, content = content)
}
