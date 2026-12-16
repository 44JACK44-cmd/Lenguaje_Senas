package com.lspconnect.linguistic

import android.content.Context
import org.json.JSONObject
import java.text.Normalizer

data class SignStep(val gloss: String, val fileName: String?, val available: Boolean)

/**
 * Planificador español -> secuencias de señas por recuperación de clips existentes.
 * Diccionario palabra->glosa derivado de la co-ocurrencia en el corpus paralelo
 * verificado (M18/M19). Sin sustituciones silenciosas: lo que no está, se reporta.
 */
class GlossPlanner(context: Context) {
    private val dictionary: Map<String, String> = try {
        val txt = context.assets.open("sign_dictionary.json").bufferedReader().readText()
        val obj = JSONObject(txt)
        val map = mutableMapOf<String, String>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            map[k] = obj.optString(k)
        }
        map
    } catch (e: Exception) {
        emptyMap()
    }
    private val availableFiles: Set<String> = try {
        context.assets.list("signs")?.toSet() ?: emptySet()
    } catch (e: Exception) {
        emptySet()
    }

    fun plan(spanishText: String): List<SignStep> {
        val tokens = Regex("[a-záéíóúñ0-9]+").findAll(spanishText.lowercase()).map { it.value }.toList()
        val steps = mutableListOf<SignStep>()
        for (tok in tokens) {
            val gloss = dictionary[tok]
            if (gloss == null) {
                steps += SignStep(tok, null, false)
            } else {
                val file = sanitize(gloss) + ".mp4"
                steps += SignStep(gloss, if (file in availableFiles) file else null, file in availableFiles)
            }
        }
        return steps
    }

    companion object {
        fun sanitize(gloss: String): String {
            val up = gloss.uppercase()
            val sb = StringBuilder()
            for (ch in up) {
                sb.append(if (ch.isLetterOrDigit() || ch == 'Á' || ch == 'É' || ch == 'Í' || ch == 'Ó' || ch == 'Ú' || ch == 'Ñ') ch else '_')
            }
            return sb.toString()
        }

        fun stripAccents(s: String): String {
            val n = Normalizer.normalize(s, Normalizer.Form.NFD)
            return n.replace(Regex("\\p{Mn}+"), "")
        }
    }
}
