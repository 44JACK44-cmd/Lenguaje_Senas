package com.lspconnect

import com.lspconnect.data.SignEntry
import com.lspconnect.data.filterSignEntries
import com.lspconnect.data.libraryCoverage
import com.lspconnect.linguistic.TranslationManager
import com.lspconnect.linguistic.TranslationStatus
import com.lspconnect.recognition.SignSequenceManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SequenceAndLibraryTest {
    @Test
    fun sequenceLocksSameLabelUntilNewSegment() {
        val m = SignSequenceManager()
        assertTrue(m.tryConfirm("HOLA"))
        assertFalse(m.tryConfirm("HOLA")) // misma posición sostenida: no duplica
        m.beginNewSegment()
        assertTrue(m.tryConfirm("HOLA")) // gesto nuevo: sí
        assertEquals(listOf("HOLA", "HOLA"), m.items)
    }

    @Test
    fun sequenceEditRemoveClearManual() {
        val m = SignSequenceManager()
        assertTrue(m.addManual("  GRACIAS "))
        assertTrue(m.tryConfirm("AYUDAR"))
        assertTrue(m.editAt(0, "HOLA"))
        assertEquals(listOf("HOLA", "AYUDAR"), m.items)
        assertEquals("AYUDAR", m.removeLast())
        assertTrue(m.removeAt(0))
        assertFalse(m.removeAt(5))
        assertTrue(m.items.isEmpty())
    }

    @Test
    fun translationUnavailableByDesign() {
        val r = TranslationManager.translateConfirmedSequence(listOf("HOLA", "GRACIAS"))
        assertEquals(TranslationStatus.NOT_AVAILABLE, r.status)
        assertEquals(null, r.spanishText)
        assertEquals("HOLA GRACIAS", TranslationManager.provisionalGlossText(r))
    }

    private fun entry(gloss: String, ds: String, video: Boolean = false, model: Boolean = false, id: String = "lsp:$gloss") =
        SignEntry(id, gloss, "lsp-PE", listOf(ds), video, if (video) "$gloss.mp4" else null, false, null, model, false, "PROVISIONAL_UNVERIFIED")

    @Test
    fun libraryFilterAndCoverage() {
        val entries = listOf(
            entry("HOLA", "DGI156", video = true, model = true),
            entry("GRACIAS", "Aprendo", model = true),
            entry("AYUDAR", "DGI156")
        )
        assertEquals(3, filterSignEntries(entries, "").size)
        assertEquals(listOf("HOLA"), filterSignEntries(entries, "hol").map { it.gloss }.toList())
        assertEquals(2, filterSignEntries(entries, "", dataset = "DGI156").size)
        assertEquals(1, filterSignEntries(entries, "", onlyVisual = true).size)
        assertEquals(2, filterSignEntries(entries, "", onlyInModel = true).size)
        assertEquals(1, filterSignEntries(entries, "", favoritesOnly = true, favoriteIds = setOf("lsp:GRACIAS")).size)
        val cov = libraryCoverage(entries)
        assertEquals(3, cov.total)
        assertEquals(1, cov.withVideo)
        assertEquals(2, cov.inModel)
        assertEquals(3, cov.pending)
    }
}
