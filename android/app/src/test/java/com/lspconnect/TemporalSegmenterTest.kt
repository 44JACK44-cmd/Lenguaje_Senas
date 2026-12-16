package com.lspconnect

import com.lspconnect.recognition.TemporalSegmenter
import org.junit.Assert.assertEquals
import org.junit.Test

class TemporalSegmenterTest {
    @Test
    fun transitionsWaitingActiveRest() {
        val s = TemporalSegmenter()
        assertEquals(TemporalSegmenter.State.WAITING, s.update(0.0))
        assertEquals(TemporalSegmenter.State.ACTIVE, s.update(0.05))
        repeat(3) { s.update(0.05) }
        assertEquals(TemporalSegmenter.State.ACTIVE, s.state)
        // 3 frames de reposo -> REST (fin de segmento)
        s.update(0.0); s.update(0.0)
        assertEquals(TemporalSegmenter.State.ACTIVE, s.state)
        assertEquals(TemporalSegmenter.State.REST, s.update(0.0))
        // tras REST vuelve a WAITING si no hay movimiento (rehabilita la misma clase)
        assertEquals(TemporalSegmenter.State.WAITING, s.update(0.0))
        assertEquals(TemporalSegmenter.State.ACTIVE, s.update(0.05))
    }

    @Test
    fun shortBurstDoesNotCompleteSegment() {
        val s = TemporalSegmenter()
        s.update(0.05) // ACTIVE (activeStreak=1 < minActiveFrames=4)
        s.update(0.0); s.update(0.0)
        val st = s.update(0.0)
        // no debe pasar a REST con solo 1 frame activo
        assertEquals(TemporalSegmenter.State.ACTIVE, st)
    }

    @Test
    fun motionEnergyZeroForStaticBuffer() {
        val frames = List(10) { FloatArray(90) { 0.5f } }
        assertEquals(0.0, TemporalSegmenter.motionEnergy(frames), 1e-9)
    }
}
