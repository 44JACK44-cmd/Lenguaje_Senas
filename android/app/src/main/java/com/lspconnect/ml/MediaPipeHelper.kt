package com.lspconnect.ml

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker
import java.io.File

data class FrameLandmarks(
    val leftHand: FloatArray?,   // 21*2 normalizado (x,y) o null si no detecta
    val rightHand: FloatArray?,
    val pose: FloatArray?,       // 33*2
    val faceCount: Int,
    val leftPresent: Boolean,
    val rightPresent: Boolean,
    val imageWidth: Int = 0,     // dimensiones del bitmap analizado (para mapear el overlay)
    val imageHeight: Int = 0
)

/** Envuelve Holistic Landmarker (VIDEO mode) con timestamps monótonos. */
class MediaPipeHelper(context: Context) {
    private val landmarker: HolisticLandmarker
    private var lastTs = 0L

    init {
        val modelFile = File(context.cacheDir, "holistic_landmarker.task")
        if (!modelFile.exists()) {
            context.assets.open("holistic_landmarker.task").use { input ->
                modelFile.outputStream().use { input.copyTo(it) }
            }
        }
        val options = HolisticLandmarker.HolisticLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(modelFile.absolutePath).build())
            .setRunningMode(RunningMode.VIDEO)
            .setOutputFaceBlendshapes(false)
            .setOutputPoseSegmentationMasks(false)
            // Umbrales mas sensibles que los de fabrica (0.5): en el telefono la mano
            // se pierde mucho por luz/distancia; preferimos detectar de mas (la retencion
            // visual y la fusion descartan) a quedarnos sin esqueleto.
            .setMinHandLandmarksConfidence(0.35f)
            .setMinPoseDetectionConfidence(0.4f)
            .setMinPosePresenceConfidence(0.4f)
            .build()
        landmarker = HolisticLandmarker.createFromOptions(context, options)
    }

    fun detect(frameBitmap: Bitmap): FrameLandmarks {
        val ts = maxOf(System.currentTimeMillis(), lastTs + 1)
        lastTs = ts
        val image = BitmapImageBuilder(frameBitmap).build()
        val result = landmarker.detectForVideo(image, ts)
        fun toArray(list: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>?): FloatArray? {
            if (list.isNullOrEmpty()) return null
            val out = FloatArray(list.size * 2)
            list.forEachIndexed { i, p -> out[i * 2] = p.x(); out[i * 2 + 1] = p.y() }
            return out
        }
        val left = toArray(result.leftHandLandmarks())
        val right = toArray(result.rightHandLandmarks())
        val pose = toArray(result.poseLandmarks())
        val faceCount = result.faceLandmarks().size
        return FrameLandmarks(
            left, right, pose, faceCount, left != null, right != null,
            imageWidth = frameBitmap.width, imageHeight = frameBitmap.height
        )
    }

    fun close() {
        landmarker.close()
    }
}
