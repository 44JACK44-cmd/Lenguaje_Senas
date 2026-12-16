package com.lspconnect.ml

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer

data class ModelConfig(
    val temperature: Double = 1.0,
    val threshold: Double? = null,
    val mean: FloatArray? = null,
    val std: FloatArray? = null,
    val eps: Float = 1e-6f
)

/** Modelo aislado congelado (ONNX) con su scaler/vocabulario propios. Sin mezclar corpus. */
class IsolatedOnnxModel(
    private val session: OrtSession,
    val vocabulary: List<String>,
    val config: ModelConfig,
    val isImage: Boolean,
    val inputShape: List<Long> = emptyList(),
    val outputShape: List<Long> = emptyList(),
    val sha256: String = ""
) {
    fun predictProba(input: FloatArray, shape: LongArray): FloatArray {
        val env = OrtEnvironment.getEnvironment()
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape)
        tensor.use {
            val out = session.run(mapOf("input" to tensor))
            out.use {
                @Suppress("UNCHECKED_CAST")
                val arr = out[0].value as Array<FloatArray>
                val logits = arr[0].map { it.toDouble() / config.temperature.coerceAtLeast(1e-6) }.toDoubleArray()
                val max = logits.maxOrNull() ?: 0.0
                val exps = DoubleArray(logits.size) { 0.0.also { } }
                var sum = 0.0
                for (i in logits.indices) {
                    exps[i] = kotlin.math.exp(logits[i] - max)
                    sum += exps[i]
                }
                return FloatArray(logits.size) { (exps[it] / sum).toFloat() }
            }
        }
    }

    /** Aplica el scaler (si es de keypoints) y predice probabilidades calibradas (temperatura de validación). */
    fun predictSequence(rawBodyrel: FloatArray): FloatArray {
        val scaled = FloatArray(rawBodyrel.size)
        val mean = config.mean; val std = config.std
        if (mean != null && std != null) {
            for (i in rawBodyrel.indices) {
                val d = i % mean.size
                scaled[i] = (rawBodyrel[i] - mean[d]) / (std[d] + config.eps)
            }
        } else {
            System.arraycopy(rawBodyrel, 0, scaled, 0, rawBodyrel.size)
        }
        return predictProba(scaled, longArrayOf(1, 32, 90))
    }

    fun predictImage(gray32: FloatArray): FloatArray =
        predictProba(gray32, longArrayOf(1, 1, 32, 32))

    fun predictWithAbstention(probs: FloatArray): Pair<String?, String> {
        val j = probs.indices.maxByOrNull { probs[it] } ?: 0
        val label = vocabulary[j]
        val thr = config.threshold
        val abstain = thr != null && probs[j] < thr
        return (if (abstain) null else label) to label
    }

    companion object {
        fun load(context: Context, modelFile: String, configFile: String, vocabFile: String, isImage: Boolean): IsolatedOnnxModel {
            val env = OrtEnvironment.getEnvironment()
            val bytes = context.assets.open("models/$modelFile").readBytes()
            val sha = java.security.MessageDigest.getInstance("SHA-256").digest(bytes)
                .joinToString("") { "%02x".format(it) }
            val session = env.createSession(bytes)
            // Contrato ONNX verificado al cargar: forma de entrada/salida vs. lo esperado por el pipeline.
            // OJO: la API Java de ORT Android puede no exponer la forma (lista vacía). Solo se
            // rechaza una forma POSITIVA incompatible; forma desconocida = cargar igualmente
            // (la inferencia real validará) pero registrar el contrato como no verificado.
            val inShape: List<Long> = try { (session.inputInfo.values.firstOrNull() as? ai.onnxruntime.TensorInfo)?.shape?.toList() ?: emptyList() } catch (_: Exception) { emptyList() }
            val outShape: List<Long> = try { (session.outputInfo.values.firstOrNull() as? ai.onnxruntime.TensorInfo)?.shape?.toList() ?: emptyList() } catch (_: Exception) { emptyList() }
            val expectedTail = if (isImage) listOf(1L, 32L, 32L) else listOf(32L, 90L)
            val tail = if (inShape.size >= expectedTail.size) inShape.subList(inShape.size - expectedTail.size, inShape.size) else inShape
            if (inShape.isNotEmpty() && tail != expectedTail) {
                throw IllegalStateException("Contrato ONNX incompatible en $modelFile: entrada $inShape, esperado tail $expectedTail")
            }
            val cfgJson = JSONObject(context.assets.open("models/$configFile").bufferedReader().readText())
            fun FloatArrayFromJs(key: String): FloatArray? {
                val a = cfgJson.optJSONArray(key) ?: return null
                return FloatArray(a.length()) { a.optDouble(it).toFloat() }
            }
            val config = ModelConfig(
                temperature = cfgJson.optDouble("temperature", 1.0),
                threshold = if (cfgJson.has("threshold") && !cfgJson.isNull("threshold")) cfgJson.optDouble("threshold") else null,
                mean = FloatArrayFromJs("mean"),
                std = FloatArrayFromJs("std"),
                eps = cfgJson.optDouble("eps", 1e-6).toFloat()
            )
            val vocab = context.assets.open("models/$vocabFile").bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
            if (outShape.size >= 2 && outShape[1] > 0 && outShape[1] != vocab.size.toLong()) {
                throw IllegalStateException("Contrato ONNX incompatible en $modelFile: salida $outShape vs vocabulario ${vocab.size}")
            }
            return IsolatedOnnxModel(session, vocab, config, isImage, inShape, outShape, sha)
        }
    }
}

object ModelRegistry {
    private var dgi: IsolatedOnnxModel? = null
    private var aprendo: IsolatedOnnxModel? = null
    private var asl: IsolatedOnnxModel? = null

    @Synchronized
    fun dgi(context: Context): IsolatedOnnxModel {
        if (dgi == null) dgi = IsolatedOnnxModel.load(context, "dgi156.onnx", "dgi156_config.json", "dgi156_vocab.txt", false)
        return dgi!!
    }

    private var aprendoSpan: IsolatedOnnxModel? = null

    /** Span-TCN continuo de Aprendo (V4.1, experimental; 126 clases de spans continuos). */
    @Synchronized
    fun aprendoSpan(context: Context): IsolatedOnnxModel {
        if (aprendoSpan == null) aprendoSpan = IsolatedOnnxModel.load(context, "aprendo_span.onnx", "aprendo_span_config.json", "aprendo_span_vocab.txt", false)
        return aprendoSpan!!
    }

    @Synchronized
    fun aprendo(context: Context): IsolatedOnnxModel {
        if (aprendo == null) aprendo = IsolatedOnnxModel.load(context, "aprendo.onnx", "aprendo_config.json", "aprendo_vocab.txt", false)
        return aprendo!!
    }

    @Synchronized
    fun asl(context: Context): IsolatedOnnxModel {
        if (asl == null) asl = IsolatedOnnxModel.load(context, "asl_robust.onnx", "asl_robust_config.json", "asl_robust_vocab.txt", true)
        return asl!!
    }

    private var aslDyn: IsolatedOnnxModel? = null

    @Synchronized
    fun aslDyn(context: Context): IsolatedOnnxModel {
        if (aslDyn == null) aslDyn = IsolatedOnnxModel.load(context, "asl_dynamic.onnx", "asl_dynamic_config.json", "asl_dynamic_vocab.txt", false)
        return aslDyn!!
    }
}
