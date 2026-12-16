package com.lspconnect

import com.lspconnect.ml.FrameLandmarks
import com.lspconnect.ml.LandmarkDisplayTransform
import com.lspconnect.ml.LandmarkSmoother
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LandmarkProcessorTest {
    @Test
    fun fillCenterNoCropMapsProportionally() {
        // imagen 100x100 en vista 200x200: escala 2, sin recorte
        val p = LandmarkDisplayTransform.mapNormalized(0.5f, 0.25f, 100, 100, 200f, 200f, mirrorX = false)
        assertEquals(100f, p[0], 1e-3f)
        assertEquals(50f, p[1], 1e-3f)
    }

    @Test
    fun fillCenterCropsExcessSymmetrically() {
        // imagen 400x100 en vista 100x100: escala 1 (alto manda), recorte horizontal centrado
        // x=0.5 debe caer al centro (50); x=0.25 -> 50 - 0.25*400 = -50 (fuera, recortado)
        val center = LandmarkDisplayTransform.mapNormalized(0.5f, 0.5f, 400, 100, 100f, 100f, mirrorX = false)
        assertEquals(50f, center[0], 1e-3f)
        val left = LandmarkDisplayTransform.mapNormalized(0.25f, 0.5f, 400, 100, 100f, 100f, mirrorX = false)
        assertEquals(-50f, left[0], 1e-3f)
    }

    @Test
    fun mirrorOnlyAffectsXForDisplay() {
        val plain = LandmarkDisplayTransform.mapNormalized(0.25f, 0.5f, 100, 100, 100f, 100f, mirrorX = false)
        val mirrored = LandmarkDisplayTransform.mapNormalized(0.25f, 0.5f, 100, 100, 100f, 100f, mirrorX = true)
        assertEquals(25f, plain[0], 1e-3f)
        assertEquals(75f, mirrored[0], 1e-3f)
        assertEquals(plain[1], mirrored[1], 1e-3f)
    }

    @Test
    fun smootherBlendsAndHoldsLostHandBriefly() {
        val s = LandmarkSmoother(alpha = 0.5f)
        val f1 = FrameLandmarks(floatArrayOf(0f, 0f), null, null, 0, true, false, 100, 100)
        val o1 = s.smooth(f1)
        assertEquals(0f, o1.leftHand!![0], 1e-6f)
        val f2 = FrameLandmarks(floatArrayOf(1f, 1f), null, null, 0, true, false, 100, 100)
        val o2 = s.smooth(f2)
        assertEquals(0.5f, o2.leftHand!![0], 1e-6f)
        val f3 = FrameLandmarks(null, null, null, 0, false, false, 100, 100)
        // V6.3: dentro de la ventana de retención el mapeo NO desaparece al instante.
        assertEquals(0.5f, s.smooth(f3).leftHand!![0], 1e-6f)
        // Con ventana 0 y tiempo transcurrido, sí expira.
        val s0 = LandmarkSmoother(alpha = 0.5f, holdMs = 0)
        s0.smooth(f1)
        Thread.sleep(10)
        assertNull(s0.smooth(f3).leftHand)
    }

    @Test
    fun smootherPreservesPresenceFlagsAndDims() {
        val s = LandmarkSmoother()
        val f = FrameLandmarks(FloatArray(42), FloatArray(42), FloatArray(66), 1, true, true, 640, 480)
        val o = s.smooth(f)
        assertTrue(o.leftPresent && o.rightPresent)
        assertEquals(640, o.imageWidth)
        assertEquals(480, o.imageHeight)
        assertEquals(42, o.leftHand!!.size)
    }
}
