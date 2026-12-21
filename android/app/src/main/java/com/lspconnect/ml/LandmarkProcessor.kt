package com.lspconnect.ml

/**
 * Transformaciones SOLO para dibujar el esqueleto. Nunca se aplican al vector
 * de inferencia: el modelo siempre recibe los landmarks tal como los entrega
 * MediaPipe (ver Preprocessing.frameToBodyrel90).
 */
object LandmarkDisplayTransform {
    /**
     * Mapea un punto normalizado (0..1) de la imagen de análisis a coordenadas
     * de pantalla con la misma lógica de PreviewView.ScaleType.FILL_CENTER:
     * escala para cubrir la vista y recorta el excedente centrado.
     * Si [mirrorX] (cámara frontal), se refleja X como hace PreviewView.
     */
    fun mapNormalized(
        x: Float, y: Float,
        imageWidth: Int, imageHeight: Int,
        viewWidth: Float, viewHeight: Float,
        mirrorX: Boolean
    ): FloatArray {
        if (imageWidth <= 0 || imageHeight <= 0 || viewWidth <= 0f || viewHeight <= 0f) {
            return floatArrayOf(((if (mirrorX) 1f - x else x) * viewWidth), y * viewHeight)
        }
        val scale = maxOf(viewWidth / imageWidth, viewHeight / imageHeight)
        val scaledW = imageWidth * scale
        val scaledH = imageHeight * scale
        val offsetX = (viewWidth - scaledW) / 2f
        val offsetY = (viewHeight - scaledH) / 2f
        val mx = if (mirrorX) 1f - x else x
        return floatArrayOf(offsetX + mx * scaledW, offsetY + y * scaledH)
    }

    fun mapArray(
        pts: FloatArray?,
        imageWidth: Int, imageHeight: Int,
        viewWidth: Float, viewHeight: Float,
        mirrorX: Boolean
    ): List<FloatArray> {
        if (pts == null) return emptyList()
        val out = ArrayList<FloatArray>(pts.size / 2)
        for (i in 0 until pts.size / 2) {
            out += mapNormalized(pts[i * 2], pts[i * 2 + 1], imageWidth, imageHeight, viewWidth, viewHeight, mirrorX)
        }
        return out
    }
}

/**
 * Suavizado exponencial exclusivamente visual (no toca los datos del modelo).
 * Además RETIENE el último esqueleto hasta [holdMs] cuando MediaPipe parpadea:
 * a 5-8 FPS un solo frame sin detección ya no borra el mapeo de la mano.
 */
class LandmarkSmoother(private val alpha: Float = 0.60f, private val holdMs: Long = 1500) {
    private var left: FloatArray? = null
    private var right: FloatArray? = null
    private var pose: FloatArray? = null
    private var leftSeen = 0L
    private var rightSeen = 0L
    private var poseSeen = 0L

    fun smooth(frame: FrameLandmarks): FrameLandmarks {
        val now = System.currentTimeMillis()
        val (nl, nlt) = hold(left, frame.leftHand, leftSeen, now); left = nl; leftSeen = nlt
        val (nr, nrt) = hold(right, frame.rightHand, rightSeen, now); right = nr; rightSeen = nrt
        val (np, npt) = hold(pose, frame.pose, poseSeen, now); pose = np; poseSeen = npt
        return FrameLandmarks(
            leftHand = left?.copyOf(), rightHand = right?.copyOf(), pose = pose?.copyOf(),
            faceCount = frame.faceCount,
            leftPresent = left != null, rightPresent = right != null,
            imageWidth = frame.imageWidth, imageHeight = frame.imageHeight
        )
    }

    fun reset() {
        left = null; right = null; pose = null
        leftSeen = 0L; rightSeen = 0L; poseSeen = 0L
    }

    private fun hold(prev: FloatArray?, curr: FloatArray?, seenAt: Long, now: Long): Pair<FloatArray?, Long> {
        return if (curr != null) blend(prev, curr) to now
        else if (prev != null && now - seenAt <= holdMs) prev to seenAt
        else null to seenAt
    }

    private fun blend(prev: FloatArray?, curr: FloatArray): FloatArray {
        if (prev == null || prev.size != curr.size) return curr.copyOf()
        val out = FloatArray(curr.size)
        for (i in curr.indices) out[i] = prev[i] * (1f - alpha) + curr[i] * alpha
        return out
    }
}
