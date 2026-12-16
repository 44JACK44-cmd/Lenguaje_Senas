package com.lspconnect.ml

import android.content.Context
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Modelo PERSONAL en el dispositivo: guarda spans reales del usuario (bodyrel90
 * remuestreados a 32×90) etiquetados por glosa y predice por DTW contra el
 * centroide de SUS muestras. Es específico de la persona que lo captura (su
 * mano, distancia y luz): no es un modelo general ni sustituye a los modelos
 * científicos. Todo queda en el dispositivo (filesDir), sin subir nada.
 */
object PersonalModels {
    private const val FILE = "personal_spans.bin"
    private const val PREFS = "personal_index"
    private val lock = Any()
    @Volatile private var loaded = false
    private val samples = mutableMapOf<String, MutableList<FloatArray>>() // key -> lista de planos 2880
    private val timestamps = mutableMapOf<String, MutableList<Long>>() // key -> hora de cada guardado
    @Volatile private var metaLoaded = false

    private fun loadMeta(ctx: Context) {
        synchronized(lock) {
            if (metaLoaded) return
            val raw = ctx.getSharedPreferences("personal_meta", Context.MODE_PRIVATE).getString("ts", "") ?: ""
            for (entry in raw.split(";")) {
                if (entry.isBlank()) continue
                // La clave contiene '|' (lengua|dataset|glosa): las marcas van tras el ÚLTIMO '|'.
                val cut = entry.lastIndexOf('|')
                if (cut <= 0) continue
                val k = entry.substring(0, cut)
                timestamps[k] = entry.substring(cut + 1).split(",").mapNotNull { it.toLongOrNull() }.toMutableList()
            }
            metaLoaded = true
        }
    }

    private fun persistMeta(ctx: Context) {
        val sb = StringBuilder()
        for ((k, v) in timestamps) {
            if (sb.isNotEmpty()) sb.append(";")
            sb.append(k).append("|").append(v.joinToString(","))
        }
        ctx.getSharedPreferences("personal_meta", Context.MODE_PRIVATE).edit().putString("ts", sb.toString()).apply()
    }

    /** Copias de las muestras guardadas para una clave (vacío si no hay). */
    fun samplesOf(ctx: Context, key: String): List<FloatArray> {
        loadIndex(ctx)
        return synchronized(lock) { samples[key]?.map { it.copyOf() } ?: emptyList() }
    }

    fun timestampsOf(ctx: Context, key: String): List<Long> {
        loadMeta(ctx)
        return synchronized(lock) { timestamps[key]?.toList() ?: emptyList() }
    }

    fun keysFor(ctx: Context, languageId: String, dataset: String): List<String> {
        loadIndex(ctx)
        return synchronized(lock) { samples.keys.filter { it.startsWith("$languageId|$dataset|") } }
    }

    fun keyOf(language: String, dataset: String, gloss: String) = "$language|$dataset|$gloss"

    private fun loadIndex(ctx: Context) {
        synchronized(lock) {
            if (loaded) return
            val prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val idx = prefs.getString("index", "") ?: ""
            val file = File(ctx.filesDir, FILE)
            if (idx.isNotEmpty() && file.exists()) {
                val bytes = file.readBytes()
                val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                val floats = FloatArray(bytes.size / 4)
                if (floats.isNotEmpty()) buf.asFloatBuffer().get(floats)
                for (entry in idx.split(";")) {
                    if (entry.isBlank()) continue
                    val parts = entry.split("|")
                    if (parts.size < 4) continue
                    val key = "${parts[0]}|${parts[1]}|${parts[2]}"
                    val offset = parts[3].toIntOrNull() ?: continue
                    val count = parts[4].toIntOrNull() ?: continue
                    val list = mutableListOf<FloatArray>()
                    for (i in 0 until count) {
                        val start = offset + i * 2880
                        if (start + 2880 <= floats.size) list += floats.sliceArray(start until start + 2880)
                    }
                    if (list.isNotEmpty()) samples[key] = list
                }
            }
            loaded = true
        }
    }

    fun count(ctx: Context, key: String): Int {
        loadIndex(ctx)
        return synchronized(lock) { samples[key]?.size ?: 0 }
    }

    fun glossCount(ctx: Context): Int {
        loadIndex(ctx)
        return synchronized(lock) { samples.size }
    }

    /** Guarda una muestra (plano 32×90 ya remuestreado) para la clave dada. */
    fun addSample(ctx: Context, key: String, flat32: FloatArray): Int {
        require(flat32.size == 2880) { "se espera plano 32x90 (2880)" }
        loadIndex(ctx); loadMeta(ctx)
        return synchronized(lock) {
            val file = File(ctx.filesDir, FILE)
            val offset = if (file.exists()) (file.length() / 4).toInt() else 0
            val buf = ByteBuffer.allocate(flat32.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            buf.asFloatBuffer().put(flat32)
            file.appendBytes(buf.array())
            val list = samples.getOrPut(key) { mutableListOf() }
            list += flat32.copyOf()
            timestamps.getOrPut(key) { mutableListOf() } += System.currentTimeMillis()
            persistMeta(ctx)
            persistIndex(ctx)
            list.size
        }
    }

    private fun persistIndex(ctx: Context) {
        // offsets acumulados en orden de inserción del mapa
        var offset = 0
        val sb = StringBuilder()
        for ((k, v) in samples) {
            if (sb.isNotEmpty()) sb.append(";")
            sb.append(k).append("|").append(offset).append("|").append(v.size)
            offset += v.size * 2880
        }
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString("index", sb.toString()).apply()
    }

    /**
     * Borra la muestra [index] de [key] y reescribe el binario sin ella.
     * Devuelve el nuevo conteo de esa clave (0 si ya no quedan).
     */
    fun removeSample(ctx: Context, key: String, index: Int): Int {
        loadIndex(ctx); loadMeta(ctx)
        return synchronized(lock) {
            val list = samples[key] ?: return 0
            if (index !in list.indices) return list.size
            list.removeAt(index)
            timestamps[key]?.let { if (index in it.indices) it.removeAt(index) }
            if (list.isEmpty()) {
                samples.remove(key)
                timestamps.remove(key)
            }
            // Reescribir el binario en el orden del mapa (el mismo que usa persistIndex).
            val file = File(ctx.filesDir, FILE)
            val fos = java.io.FileOutputStream(file)
            try {
                for ((_, v) in samples) {
                    for (s in v) {
                        val buf = ByteBuffer.allocate(s.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                        buf.asFloatBuffer().put(s)
                        fos.write(buf.array())
                    }
                }
            } finally {
                fos.close()
            }
            persistIndex(ctx)
            persistMeta(ctx)
            samples[key]?.size ?: 0
        }
    }

    fun centroidFrames(ctx: Context, key: String): List<FloatArray>? {
        loadIndex(ctx)
        return synchronized(lock) {
            val list = samples[key] ?: return null
            if (list.isEmpty()) return null
            val mean = FloatArray(2880)
            for (s in list) for (i in mean.indices) mean[i] += s[i]
            for (i in mean.indices) mean[i] /= list.size
            (0 until 32).map { mean.sliceArray(it * 90 until (it + 1) * 90) }
        }
    }

    /** Glosa personal más cercana por DTW para un plano 32×90. Null si no hay muestras. */
    fun nearest(ctx: Context, flat32: FloatArray): Pair<String, Double>? {
        loadIndex(ctx)
        val keys = synchronized(lock) { samples.keys.toList() }
        if (keys.isEmpty() || flat32.size != 2880) return null
        val userFrames = (0 until 32).map { flat32.sliceArray(it * 90 until (it + 1) * 90) }
        var bestKey: String? = null
        var bestDist = Double.MAX_VALUE
        for (k in keys) {
            val cen = centroidFrames(ctx, k) ?: continue
            val d = ReferenceSequences.dtwDistance(userFrames, cen)
            if (d < bestDist) {
                bestDist = d; bestKey = k
            }
        }
        val bk = bestKey ?: return null
        val gloss = bk.substringAfterLast("|")
        return gloss to bestDist
    }
}
