package com.lspconnect.ml

import android.content.Context
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Secuencias de referencia reales (bodyrel90, 32×90) derivadas de las caches
 * M14/M18, una por glosa de los vocabularios embarcados. Se usan para:
 * (a) reconstrucción visual de landmarks en Biblioteca/Práctica y
 * (b) distancia DTW práctica (mismo espacio de features que la captura).
 * Nunca se inventan coordenadas: proceden de muestras reales del workspace.
 */
object ReferenceSequences {
    data class RefEntry(val key: String, val language: String, val dataset: String, val gloss: String,
                        val sourceSample: String, val offsetFloats: Int)

    @Volatile private var data: FloatArray? = null
    @Volatile private var entries: List<RefEntry>? = null

    fun preload(context: Context) {
        if (data != null) return
        synchronized(this) {
            if (data != null) return
            val idxTxt = context.assets.open("library/reference_index.json").bufferedReader().readText()
            val arr = JSONObject(idxTxt).optJSONArray("entries") ?: org.json.JSONArray()
            val list = mutableListOf<RefEntry>()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                list += RefEntry(
                    key = o.optString("key"), language = o.optString("language"),
                    dataset = o.optString("dataset"), gloss = o.optString("gloss"),
                    sourceSample = o.optString("source_sample"), offsetFloats = o.optInt("offset_floats")
                )
            }
            val bytes = context.assets.open("library/reference_sequences.bin").readBytes()
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val floats = FloatArray(bytes.size / 4)
            buf.asFloatBuffer().get(floats)
            entries = list; data = floats
        }
    }

    fun keys(): Set<String> = entries?.map { it.key }?.toSet() ?: emptySet()

    /** Frames (32×90) de la referencia para una glosa; prueba cada dataset en orden. */
    fun get(language: String, datasets: List<String>, gloss: String): List<FloatArray>? {
        val all = entries ?: return null
        val flat = data ?: return null
        val entry = datasets.firstNotNullOfOrNull { ds ->
            all.firstOrNull { it.language == language && it.dataset == ds && it.gloss.equals(gloss, ignoreCase = true) }
        } ?: all.firstOrNull { it.language == language && it.gloss.equals(gloss, ignoreCase = true) }
        ?: return null
        val out = ArrayList<FloatArray>(32)
        for (f in 0 until 32) {
            val start = entry.offsetFloats + f * 90
            if (start + 90 > flat.size) return null
            out += flat.sliceArray(start until start + 90)
        }
        return out
    }

    fun sourceOf(language: String, datasets: List<String>, gloss: String): String? {
        val all = entries ?: return null
        return datasets.firstNotNullOfOrNull { ds ->
            all.firstOrNull { it.language == language && it.dataset == ds && it.gloss.equals(gloss, ignoreCase = true) }
        }?.sourceSample ?: all.firstOrNull { it.language == language && it.gloss.equals(gloss, ignoreCase = true) }?.sourceSample
    }

    /**
     * Distancia DTW entre dos secuencias de frames bodyrel90 (mismo espacio de
     * features; coste local = raíz del error cuadrático medio por dimensión).
     * Devuelve la distancia media por paso (0 idénticas; menor = más similar).
     * Es una métrica experimental de comparación temporal: NO es una puntuación
     * de precisión ni un nivel de dominio.
     */
    fun dtwDistance(a: List<FloatArray>, b: List<FloatArray>): Double {
        if (a.isEmpty() || b.isEmpty()) return Double.MAX_VALUE
        val n = a.size; val m = b.size
        var prev = DoubleArray(m + 1) { Double.MAX_VALUE / 4 }
        var cur = DoubleArray(m + 1) { Double.MAX_VALUE / 4 }
        prev[0] = 0.0
        for (i in 1..n) {
            cur[0] = Double.MAX_VALUE / 4
            for (j in 1..m) {
                val cost = frameCost(a[i - 1], b[j - 1])
                cur[j] = cost + minOf(prev[j], cur[j - 1], prev[j - 1])
            }
            val tmp = prev; prev = cur; cur = tmp
        }
        return prev[m] / (n + m)
    }

    private fun frameCost(a: FloatArray, b: FloatArray): Double {
        val dims = minOf(a.size, b.size)
        if (dims == 0) return Double.MAX_VALUE / 4
        var s = 0.0
        for (i in 0 until dims) {
            val d = (a[i] - b[i]).toDouble()
            s += d * d
        }
        return sqrt(s / dims)
    }
}
