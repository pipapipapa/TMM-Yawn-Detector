package com.example.tmmyawn

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.sqrt

class MainActivity : AppCompatActivity() {

    private lateinit var viewFinder: PreviewView
    private lateinit var tvState: TextView
    private lateinit var tvMor: TextView
    private lateinit var tvStats: TextView

    private lateinit var cameraExecutor: ExecutorService
    private var faceLandmarker: FaceLandmarker? = null

    // Характеристики зевоты
    private var isYawning = false
    private var yawnStartTime = 0L
    private val yawnTimestamps = mutableListOf<Long>() // Для частотно-временного анализа

    // Настройки для алгоритма
    private val MOR_THRESHOLD = 0.1f // Порог открытого рта
    private val ASLEEP_YAWN_COUNT = 3 // Сколько зевков за минуту считать засыпанием
    private val TIME_WINDOW_MS = 60000L // Окно в 1 минуту

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        tvState = findViewById(R.id.tvState)
        tvMor = findViewById(R.id.tvMor)
        tvStats = findViewById(R.id.tvStats)

        cameraExecutor = Executors.newSingleThreadExecutor()

        if (allPermissionsGranted()) {
            setupFaceLandmarker()
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
        }
    }

    private fun setupFaceLandmarker() {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setResultListener(this::returnLivestreamResult)
            .setErrorListener { error -> Log.e("FaceLandmarker", "Error: ${error.message}") }
            .setNumFaces(1)
            .build()

        faceLandmarker = FaceLandmarker.createFromOptions(this, options)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        processImageProxy(imageProxy)
                    }
                }

            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            } catch (exc: Exception) {
                Log.e("CameraX", "Use case binding failed", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        val bitmapBuffer = imageProxy.toBitmap()
        val mpImage = BitmapImageBuilder(bitmapBuffer).build()
        val timestampMs = imageProxy.imageInfo.timestamp / 1000000

        faceLandmarker?.detectAsync(mpImage, timestampMs)
        imageProxy.close()
    }

    // Обработка результатов от нейросети
    private fun returnLivestreamResult(result: FaceLandmarkerResult, input: com.google.mediapipe.framework.image.MPImage) {
        if (result.faceLandmarks().isNotEmpty()) {
            val landmarks = result.faceLandmarks()[0]

            // Индексы точек MediaPipe Face Mesh:
            // 13 - верхняя губа (внутр), 14 - нижняя губа (внутр)
            // 10 - лоб (вверху), 152 - подбородок (внизу)
            val topLip = landmarks[13]
            val bottomLip = landmarks[14]
            val topFace = landmarks[10]
            val bottomFace = landmarks[152]

            // Дистанция между губами
            val mouthDist = sqrt(Math.pow((topLip.x() - bottomLip.x()).toDouble(), 2.0) +
                    Math.pow((topLip.y() - bottomLip.y()).toDouble(), 2.0))

            // Дистанция от лба до подбородка (для нормализации)
            val faceDist = sqrt(Math.pow((topFace.x() - bottomFace.x()).toDouble(), 2.0) +
                    Math.pow((topFace.y() - bottomFace.y()).toDouble(), 2.0))

            val currentMor = (mouthDist / faceDist).toFloat()
            val currentTime = System.currentTimeMillis()

            analyzeYawn(currentMor, currentTime)

            // Вывод в UI (Logcat также получает данные для "кошки")
            runOnUiThread {
                tvMor.text = String.format("Раскрытие рта (MOR): %.3f", currentMor)
                Log.d("YAWN_DEBUG", "MOR: $currentMor")
            }
        }
    }

    private fun analyzeYawn(mor: Float, currentTime: Long) {
        // Очистка старых зевков (старше 1 минуты)
        yawnTimestamps.removeAll { it < currentTime - TIME_WINDOW_MS }

        if (mor > MOR_THRESHOLD) {
            if (!isYawning) {
                isYawning = true
                yawnStartTime = currentTime
                Log.i("YAWN_DEBUG", "Зевок начался!")
            }
        } else {
            if (isYawning) {
                isYawning = false
                val yawnDuration = currentTime - yawnStartTime
                if (yawnDuration > 1000) { // Считаем зевком только если рот открыт дольше 1 секунды
                    yawnTimestamps.add(currentTime)
                    Log.i("YAWN_DEBUG", "Зевок завершен. Длительность: ${yawnDuration}мс")
                }
            }
        }

        val yawnDurationSec = if (isYawning) (currentTime - yawnStartTime) / 1000.0 else 0.0
        val yawnsPerMin = yawnTimestamps.size

        runOnUiThread {
            tvStats.text = String.format("Зевков за минуту: %d\nДлительность текущего: %.1fс", yawnsPerMin, yawnDurationSec)

            if (yawnsPerMin >= ASLEEP_YAWN_COUNT || yawnDurationSec > 4.0) {
                tvState.text = "Состояние: ЗАСЫПАЕТ"
                tvState.setTextColor(android.graphics.Color.RED)
            } else if (yawnsPerMin > 0) {
                tvState.text = "Состояние: УСТАЛОСТЬ"
                tvState.setTextColor(android.graphics.Color.YELLOW)
            } else {
                tvState.text = "Состояние: БОДР"
                tvState.setTextColor(android.graphics.Color.GREEN)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        faceLandmarker?.close()
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                setupFaceLandmarker()
                startCamera()
            }
        }
    }

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }
}