package com.lspconnect

import com.lspconnect.ml.Preprocessing
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PreprocessingTest {
    @Test
    fun resample32_identityFor32Frames() {
        val frames = (0 until 32).map { t -> FloatArray(90) { it.toFloat() + t * 1000f } }
        val out = Preprocessing.resample32(frames)
        assertEquals(32 * 90, out.size)
        for (t in 0 until 32) {
            assertEquals(t * 1000f, out[t * 90], 0.001f)
        }
    }

    @Test
    fun resample32_downsamples() {
        val frames = (0 until 64).map { t -> FloatArray(90) { t.toFloat() } }
        val out = Preprocessing.resample32(frames)
        assertEquals(32 * 90, out.size)
        assertTrue(out[0] == 0f)
        assertTrue(out[31 * 90] > 60f) // último frame cerca del final
    }

    @Test
    fun bodyrel_wristRelativeToShoulders() {
        // mano derecha con muñeca en (0.6,0.5); hombros en x=0.4/0.6,y=0.3 -> centro (0.5,0.3), ancho 0.2
        val right = FloatArray(42) { 0f }
        right[0] = 0.6f; right[1] = 0.5f          // muñeca (punto 0)
        right[18] = 0.7f; right[19] = 0.45f       // middle_mcp (punto 9)
        val pose = FloatArray(66)
        pose[22] = 0.4f; pose[23] = 0.3f          // hombro izq (11)
        pose[24] = 0.6f; pose[25] = 0.3f          // hombro der (12)
        val out = Preprocessing.frameToBodyrel90(null, right, pose)
        assertEquals(90, out.size)
        assertEquals((0.6f - 0.5f) / 0.2f, out[87], 0.001f)
        assertEquals((0.5f - 0.3f) / 0.2f, out[88], 0.001f)
        assertEquals(1f, out[89], 0.001f)         // máscara mano derecha
        assertEquals(0f, out[44], 0.001f)         // máscara mano izquierda ausente
    }
}
