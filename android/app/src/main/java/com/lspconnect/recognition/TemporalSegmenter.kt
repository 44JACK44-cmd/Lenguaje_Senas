package com.lspconnect.recognition

import kotlin.math.sqrt

/**
 * Segmentador temporal EXPERIMENTAL basado en energía de movimiento (heurístico,
 * no es un modelo lingüístico). Detecta inicio/fin de movimiento desde la energía
 * de las muñecas en el buffer de features bodyrel90 y habilita la confirmación
 * de una seña solo al terminar el gesto (con bloqueo anti-duplicado).
 */
class TemporalSegmenter(
    private val highThr: Double = 0.012,
    private val lowThr: Double = 0.004,
    private val restFramesToEnd: Int = 3,
    private val minActiveFrames: Int = 4
) {
    enum class State { WAITING, ACTIVE, REST }

    var state: State = State.WAITING
        private set

    private var restStreak = 0
    private var activeStreak = 0

    /** Energía media de movimiento entre frames consecutivos (muñecas dim 42,43,87,88). */
    fun update(energy: Double): State {
        state = when (state) {
            State.WAITING -> {
                if (energy > highThr) {
                    activeStreak = 1; restStreak = 0; State.ACTIVE
                } else State.WAITING
            }
            State.ACTIVE -> {
                if (energy <= lowThr) {
                    restStreak++
                    if (restStreak >= restFramesToEnd && activeStreak >= minActiveFrames) {
                        activeStreak = 0; restStreak = 0; State.REST
                    } else State.ACTIVE
                } else {
                    restStreak = 0; activeStreak++; State.ACTIVE
                }
            }
            State.REST -> {
                // Tras confirmar, vuelve a WAITING (la misma clase puede rehabilitarse con un gesto nuevo)
                if (energy > highThr) {
                    activeStreak = 1; State.ACTIVE
                } else State.WAITING
            }
        }
        return state
    }

    companion object {
        /** Energía media por frame par de muñecas sobre un buffer (T,90) bodyrel sin escalar. */
        fun motionEnergy(frames: List<FloatArray>): Double {
            if (frames.size < 2) return 0.0
            var sum = 0.0; var n = 0
            for (i in 1 until frames.size) {
                val a = frames[i - 1]; val b = frames[i]
                val d1 = sqrt(((b[42] - a[42]) * (b[42] - a[42]) + (b[43] - a[43]) * (b[43] - a[43])).toDouble())
                val d2 = sqrt(((b[87] - a[87]) * (b[87] - a[87]) + (b[88] - a[88]) * (b[88] - a[88])).toDouble())
                sum += (d1 + d2) / 2.0; n++
            }
            return if (n == 0) 0.0 else sum / n
        }
    }
}
