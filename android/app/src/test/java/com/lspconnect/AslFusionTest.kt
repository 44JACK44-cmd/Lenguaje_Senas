package com.lspconnect

import com.lspconnect.ui.LivePred
import com.lspconnect.ui.aslFusionAbstains
import com.lspconnect.ui.aslWinnerLabel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AslFusionTest {
    private fun pred(label: String, conf: Float, status: String = "PREDICTED") =
        LivePred(label = label, forced = label, conf = conf, status = status)

    @Test
    fun dynamicWinsAtThirtyPercentEvenIfStaticDisagrees() {
        val dyn = pred("C", 0.30f, status = "ABSTAIN")
        val stat = pred("F", 0.95f)
        assertEquals("C", aslWinnerLabel(dyn, stat)?.first)
        assertFalse(aslFusionAbstains(dyn, stat))
    }

    @Test
    fun bothBelowThresholdAbstains() {
        val dyn = pred("C", 0.21f, status = "ABSTAIN")
        val stat = pred("F", 0.18f, status = "ABSTAIN")
        assertNull(aslWinnerLabel(dyn, stat))
        assertTrue(aslFusionAbstains(dyn, stat))
    }

    @Test
    fun predictedStaticWinsWhenDynamicAbsent() {
        assertEquals("A", aslWinnerLabel(null, pred("A", 0.10f))?.first)
        assertFalse(aslFusionAbstains(null, pred("A", 0.10f)))
    }

    @Test
    fun noPredictionsDoesNotAbstain() {
        assertFalse(aslFusionAbstains(null, null))
        assertFalse(aslFusionAbstains(LivePred(null, "", 0f, "ABSTAIN"), null))
    }
}
