package com.lspconnect.linguistic

enum class TranslationStatus { NOT_AVAILABLE, PROVISIONAL_GLOSS_SEQUENCE }

/**
 * Resultado de traducir una secuencia confirmada a español.
 * Hoy NO existe un traductor validado integrado en la app: los modelos
 * M18/M19 de traducción son experimentales (corpus paralelo pequeño,
 * BLEU de prueba bajo, sin evaluación humana). Por tanto este gestor
 * devuelve NOT_AVAILABLE y la UI muestra la secuencia de glosas como
 * tal, sin concatenarla como si fuera una frase en español.
 */
data class TranslationResult(
    val status: TranslationStatus,
    val glossSequence: List<String>,
    val spanishText: String?,
    val reason: String
)

object TranslationManager {
    fun translateConfirmedSequence(glosses: List<String>): TranslationResult =
        TranslationResult(
            status = TranslationStatus.NOT_AVAILABLE,
            glossSequence = glosses.toList(),
            spanishText = null,
            reason = "Traducción lingüística no disponible: faltan un corpus paralelo anotado de mayor tamaño, " +
                "segmentación temporal validada y evaluación humana. La secuencia de glosas se muestra sin traducir."
        )

    /** Texto provisional = glosas confirmadas (NO es traducción al español). */
    fun provisionalGlossText(result: TranslationResult): String =
        result.glossSequence.joinToString(" ")
}
