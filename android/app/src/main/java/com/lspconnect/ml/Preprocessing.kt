package com.lspconnect.ml

import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Port fiel del preprocesamiento de entrenamiento (M1/M5/M6):
 * normalize_hands por frame + ensamblado hands_pose + derivación body-relative.
 * Entrada por frame: landmarks normalizados x/y de manos (21) y pose (33).
 */
object Preprocessing {
    const val N_FRAMES = 32
    const val N_FEATURES = 90

    data class NormHands(
        val leftShape: FloatArray, // 42
        val leftWrist: FloatArray, // 2
        val leftMask: Float,
        val rightShape: FloatArray, // 42
        val rightWrist: FloatArray, // 2
        val rightMask: Float
    )

    private fun normHand(pts: FloatArray?, maskPresent: Boolean): Triple<FloatArray, FloatArray, Float> {
        val shape = FloatArray(42)
        val wrist = FloatArray(2)
        if (!maskPresent || pts == null) return Triple(shape, wrist, 0f)
        // pts: 21*2 (x,y por punto). wrist=0, middle_mcp=9
        val wx = pts[0]; val wy = pts[1]
        val mx = pts[18]; val my = pts[19]
        val scale = maxOf(hypot((mx - wx).toDouble(), (my - wy).toDouble()).toFloat(), 1e-3f)
        for (i in 0 until 21) {
            shape[i * 2] = (pts[i * 2] - wx) / scale
            shape[i * 2 + 1] = (pts[i * 2 + 1] - wy) / scale
        }
        wrist[0] = wx; wrist[1] = wy
        return Triple(shape, wrist, 1f)
    }

    /** Convierte landmarks de un frame a vector bodyrel90 (90 dims). */
    fun frameToBodyrel90(
        leftPts: FloatArray?, rightPts: FloatArray?,
        posePts: FloatArray?
    ): FloatArray {
        val lm = leftPts != null && leftPts.any { it != 0f }
        val rm = rightPts != null && rightPts.any { it != 0f }
        val (ls, lw, lmask) = normHand(leftPts, lm)
        val (rs, rw, rmask) = normHand(rightPts, rm)
        val out = FloatArray(90)
        System.arraycopy(ls, 0, out, 0, 42)
        System.arraycopy(lw, 0, out, 42, 2)
        out[44] = lmask
        System.arraycopy(rs, 0, out, 45, 42)
        System.arraycopy(rw, 0, out, 87, 2)
        out[89] = rmask
        // body-relative: muñecas relativas al centro de hombros / ancho de hombros
        if (posePts != null && posePts.size >= 26 * 2) {
            val slx = posePts[22]; val sly = posePts[23]
            val srx = posePts[24]; val sry = posePts[25]
            val cx = (slx + srx) / 2f; val cy = (sly + sry) / 2f
            val width = hypot((slx - srx).toDouble(), (sly - sry).toDouble()).toFloat()
            val valid = width > 1e-4f && (slx != 0f || sly != 0f)
            if (valid) {
                val safe = if (width > 1e-6f) width else 1f
                out[42] = (lw[0] - cx) / safe; out[43] = (lw[1] - cy) / safe
                out[87] = (rw[0] - cx) / safe; out[88] = (rw[1] - cy) / safe
            } else {
                out[42] = 0f; out[43] = 0f; out[87] = 0f; out[88] = 0f
            }
        }
        return out
    }

    /**
     * Compensación para cámara TRASERA (experimental): los modelos se entrenaron con vistas
     * frontales del signante; desde la trasera la imagen es especular (izq↔der) y se ve el
     * dorso de la mano. Se espeja x (1−x) y se intercambian manos; en pose se espejan x y se
     * intercambian los pares simétricos. Solo afecta a las features de inferencia, nunca al
     * dibujo. Debe validarse en dispositivo físico antes de considerarse correcta.
     */
    fun mirrorForBackCamera(
        leftPts: FloatArray?, rightPts: FloatArray?, posePts: FloatArray?
    ): Triple<FloatArray?, FloatArray?, FloatArray?> {
        fun mirror(pts: FloatArray?): FloatArray? = pts?.let {
            val out = it.copyOf()
            var i = 0
            while (i + 1 < out.size) {
                out[i] = 1f - out[i]
                i += 2
            }
            out
        }
        val newPose = mirror(posePts)
        if (newPose != null && newPose.size >= 66) {
            val pairs = listOf(11 to 12, 13 to 14, 15 to 16, 17 to 18, 19 to 20, 21 to 22, 23 to 24, 25 to 26, 27 to 28, 29 to 30, 31 to 32)
            for ((a, b) in pairs) {
                val ax = newPose[a * 2]; val ay = newPose[a * 2 + 1]
                newPose[a * 2] = newPose[b * 2]; newPose[a * 2 + 1] = newPose[b * 2 + 1]
                newPose[b * 2] = ax; newPose[b * 2 + 1] = ay
            }
        }
        return Triple(mirror(rightPts), mirror(leftPts), newPose)
    }

    /** Remuestrea (T,90) -> (32,90) por interpolación lineal (igual que M1 resample). */
    fun resample32(frames: List<FloatArray>): FloatArray {
        if (frames.isEmpty()) return FloatArray(N_FRAMES * N_FEATURES)
        val out = FloatArray(N_FRAMES * N_FEATURES)
        val t = frames.size
        for (i in 0 until N_FRAMES) {
            val src = if (t == 1) 0f else i.toFloat() * (t - 1) / (N_FRAMES - 1).toFloat()
            val lo = src.toInt().coerceIn(0, t - 1)
            val hi = minOf(lo + 1, t - 1)
            val frac = src - lo
            val a = frames[lo]; val b = frames[hi]
            for (d in 0 until N_FEATURES) {
                out[i * N_FEATURES + d] = a[d] * (1 - frac) + b[d] * frac
            }
        }
        return out
    }
}
