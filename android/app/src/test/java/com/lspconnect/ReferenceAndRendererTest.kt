package com.lspconnect

import com.lspconnect.ml.FrameLandmarks
import com.lspconnect.ml.LandmarkRenderer
import com.lspconnect.ml.LandmarkSmoother
import com.lspconnect.ml.Preprocessing
import com.lspconnect.ml.ReferenceSequences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ReferenceAndRendererTest {
    private fun frame(v: Float): FloatArray = FloatArray(90) { v }

    @Test
    fun dtwZeroForIdentical() {
        val a = listOf(frame(0f), frame(1f), frame(2f))
        assertEquals(0.0, ReferenceSequences.dtwDistance(a, a), 1e-9)
    }

    @Test
    fun dtwSymmetricAndPositiveForDifferent() {
        val a = listOf(frame(0f), frame(1f))
        val b = listOf(frame(2f), frame(3f), frame(4f))
        val ab = ReferenceSequences.dtwDistance(a, b)
        val ba = ReferenceSequences.dtwDistance(b, a)
        assertTrue(ab > 0.0)
        assertEquals(ab, ba, 1e-9)
    }

    @Test
    fun dtwEmptyIsLarge() {
        assertEquals(Double.MAX_VALUE, ReferenceSequences.dtwDistance(emptyList(), listOf(frame(0f))), 0.0)
    }

    private fun bodyrelFrame(leftMask: Float, rightMask: Float): FloatArray {
        val f = FloatArray(90)
        f[44] = leftMask; f[89] = rightMask
        f[42] = -0.3f; f[43] = 0.4f
        f[87] = 0.3f; f[88] = 0.5f
        // left hand shape: wrist(0,0), fingers spread upward in image coords worth of points
        for (i in 0 until 21) {
            f[i * 2] = i * 0.1f
            f[i * 2 + 1] = -i * 0.05f
        }
        return f
    }

    @Test
    fun rendererHandPointsCountAndAbsence() {
        val both = LandmarkRenderer.framePoints(bodyrelFrame(1f, 1f))
        assertEquals(21, both.leftHand.size)
        assertEquals(21, both.rightHand.size)
        assertTrue(both.leftPresent && both.rightPresent)
        val none = LandmarkRenderer.framePoints(bodyrelFrame(0f, 0f))
        assertTrue(none.leftHand.isEmpty() && none.rightHand.isEmpty())
        assertTrue(!none.leftPresent && !none.rightPresent)
    }

    @Test
    fun smootherHoldsHandWhenDetectionBlinks() {
        val sm = LandmarkSmoother()
        val hand = FloatArray(42) { it.toFloat() }
        val f1 = FrameLandmarks(
            leftHand = hand.copyOf(), rightHand = null, pose = null, faceCount = 0,
            leftPresent = true, rightPresent = false, imageWidth = 640, imageHeight = 480
        )
        val o1 = sm.smooth(f1)
        assertEquals(42, o1.leftHand?.size)
        // Frame siguiente sin detección: el mapeo se retiene (no desaparece al instante).
        val f2 = FrameLandmarks(
            leftHand = null, rightHand = null, pose = null, faceCount = 0,
            leftPresent = false, rightPresent = false, imageWidth = 640, imageHeight = 480
        )
        val o2 = sm.smooth(f2)
        assertNotNull(o2.leftHand)
        assertTrue(o2.leftPresent)
    }

    @Test
    fun mirrorForBackCameraSwapsAndMirrors() {
        val left = floatArrayOf(0.2f, 0.5f, 0.3f, 0.6f)
        val right = floatArrayOf(0.8f, 0.5f, 0.7f, 0.6f)
        val pose = FloatArray(66)
        pose[22] = 0.4f; pose[23] = 0.3f   // hombro izq (idx11)
        pose[24] = 0.6f; pose[25] = 0.3f   // hombro der (idx12)
        val (nl, nr, np) = Preprocessing.mirrorForBackCamera(left, right, pose)
        // nueva izquierda = espejo de la derecha original
        assertEquals(0.2f, nl!![0], 1e-6f)
        assertEquals(0.5f, nl[1], 1e-6f)
        // nueva derecha = espejo de la izquierda original
        assertEquals(0.8f, nr!![0], 1e-6f)
        // pose: hombro izq tras espejo+swap = (1-0.6, 0.3) = (0.4, 0.3); der = (1-0.4,0.3)=(0.6,0.3)
        assertEquals(0.4f, np!![22], 1e-6f)
        assertEquals(0.6f, np[24], 1e-6f)
    }

    @Test
    fun rendererBoundsContainHandsAndMapFitsView() {
        val frames = listOf(bodyrelFrame(1f, 1f), bodyrelFrame(1f, 0f))
        val b = LandmarkRenderer.sequenceBounds(frames)
        assertTrue(b.maxX > b.minX && b.maxY > b.minY)
        val mapped = LandmarkRenderer.mapToView(listOf(floatArrayOf(b.minX, b.minY), floatArrayOf(b.maxX, b.maxY)), b, 200f, 100f)
        for (p in mapped) {
            assertTrue(p[0] in 0f..200f)
            assertTrue(p[1] in 0f..100f)
        }
    }
}
