package com.lspconnect.core

/** Registro extensible de lenguas de señas. Cada lengua tiene recursos/modelos propios y aislados. */
data class SignLanguageInfo(
    val id: String,            // lsp-PE | asl-US
    val code: String,          // LSP | ASL
    val displayName: String,
    val datasets: List<String>,
    val modelIds: List<String>
)

object LanguageManager {
    val LSP = SignLanguageInfo(
        id = "lsp-PE", code = "LSP", displayName = "Lengua de Señas Peruana",
        datasets = listOf("DGI156", "Aprendo"),
        modelIds = listOf("lsp-dgi156-tcn", "lsp-aprendo-tcn")
    )
    val ASL = SignLanguageInfo(
        id = "asl-US", code = "ASL", displayName = "American Sign Language",
        datasets = listOf("SignAlphaSet", "ASL_dynamic"),
        modelIds = listOf("asl-signalpha-robust", "asl-dynamic-tcn")
    )

    /** Futuras lenguas (LSM, LSE...) se agregan aquí SOLO cuando existan datos/modelos compatibles. */
    val all: List<SignLanguageInfo> = listOf(LSP, ASL)

    fun byCode(code: String): SignLanguageInfo = if (code == "ASL") ASL else LSP
}
