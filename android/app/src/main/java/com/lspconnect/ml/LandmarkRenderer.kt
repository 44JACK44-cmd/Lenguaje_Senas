package com.lspconnect.ml

/**
 * Reconstrucción visual desde features bodyrel90 reales (una muestra del dataset).
 * Honestidad de la reconstrucción:
 * - Las formas de mano (21 puntos) salen de las dims de forma normalizadas por
 *   muñeca, reescaladas a una longitud fija alrededor de la muñeca.
 * - Las muñecas salen de las dims body-relative (centro de hombros / ancho).
 * - La pose se dibuja esquemáticamente (hombros en ±0,5 y muñecas): NO hay
 *   codos ni rostro en bodyrel90 y no se inventan.
 * - Si una mano tiene máscara 0, se dibuja ausente (sin coordenadas inventadas).
 * Todo el cálculo es puro (testeable en JVM).
 */
object LandmarkRenderer {
    const val HAND_SCALE = 0.16f

    val HAND_CONNECTIONS = listOf(
        0 to 1, 1 to 2, 2 to 3, 3 to 4, 0 to 5, 5 to 6, 6 to 7, 7 to 8,
        5 to 9, 9 to 10, 10 to 11, 11 to 12, 9 to 13, 13 to 14, 14 to 15, 15 to 16,
        13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
    )

    data class RenderFrame(
        val leftHand: List<FloatArray>,   // 21 puntos (x,y) en unidades bodyrel, vacío si ausente
        val rightHand: List<FloatArray>,
        val leftWrist: FloatArray,        // (x,y) bodyrel
        val rightWrist: FloatArray,
        val leftPresent: Boolean,
        val rightPresent: Boolean
    )

    fun framePoints(frame: FloatArray): RenderFrame {
        fun hand(shapeStart: Int, wristIdx: Int, maskIdx: Int): Pair<List<FloatArray>, FloatArray> {
            val wrist = floatArrayOf(frame[wristIdx], frame[wristIdx + 1])
            if (frame[maskIdx] == 0f) return emptyList<FloatArray>() to wrist
            val pts = (0 until 21).map { i ->
                floatArrayOf(
                    wrist[0] + frame[shapeStart + i * 2] * HAND_SCALE,
                    wrist[1] + frame[shapeStart + i * 2 + 1] * HAND_SCALE
                )
            }
            return pts to wrist
        }
        val (left, lw) = hand(0, 42, 44)
        val (right, rw) = hand(45, 87, 89)
        return RenderFrame(left, right, lw, rw, frame[44] != 0f, frame[89] != 0f)
    }

    /** Esquema de hombros en unidades bodyrel (ancho total = 1). */
    val SHOULDER_LEFT = floatArrayOf(-0.5f, 0f)
    val SHOULDER_RIGHT = floatArrayOf(0.5f, 0f)

    data class Bounds(val minX: Float, val minY: Float, val maxX: Float, val maxY: Float)

    fun sequenceBounds(frames: List<FloatArray>): Bounds {
        var minX = Float.POSITIVE_INFINITY; var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        fun upd(p: FloatArray) {
            if (p[0] < minX) minX = p[0]; if (p[1] < minY) minY = p[1]
            if (p[0] > maxX) maxX = p[0]; if (p[1] > maxY) maxY = p[1]
        }
        upd(SHOULDER_LEFT); upd(SHOULDER_RIGHT)
        for (f in frames) {
            val r = framePoints(f)
            upd(r.leftWrist); upd(r.rightWrist)
            r.leftHand.forEach { upd(it) }; r.rightHand.forEach { upd(it) }
        }
        if (minX == Float.POSITIVE_INFINITY) return Bounds(-1f, -0.5f, 1f, 1f)
        // padding
        val padX = (maxX - minX) * 0.08f + 0.05f
        val padY = (maxY - minY) * 0.08f + 0.05f
        return Bounds(minX - padX, minY - padY, maxX + padX, maxY + padY)
    }

    /** Mapea puntos de unidades bodyrel a píxeles de vista (escala uniforme, centrado; y hacia abajo como en imagen). */
    fun mapToView(pts: List<FloatArray>, b: Bounds, viewW: Float, viewH: Float): List<FloatArray> {
        val bw = (b.maxX - b.minX).coerceAtLeast(1e-4f)
        val bh = (b.maxY - b.minY).coerceAtLeast(1e-4f)
        val scale = minOf(viewW / bw, viewH / bh)
        val ox = (viewW - bw * scale) / 2f
        val oy = (viewH - bh * scale) / 2f
        return pts.map { floatArrayOf(ox + (it[0] - b.minX) * scale, oy + (it[1] - b.minY) * scale) }
    }
}
