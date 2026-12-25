package com.tttracker.ov9281

import android.graphics.Bitmap
import android.os.Bundle
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: ImageView
    private lateinit var statusText: TextView

    // Ball detection parameters (tune for your 850nm IR LED distance)
    private val brightnessThreshold = 200.0
    private val minBallArea = 150.0
    private val maxBallArea = 45000.0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        statusText = findViewById(R.id.statusText)

        if (OpenCVLoader.initLocal()) {
            statusText.text = "OpenCV Ready — Connect OV9281 via OTG"
        } else {
            statusText.text = "ERROR: OpenCV failed to initialize"
        }
    }

    /**
     * Core table tennis ball detector.
     * Call this on each frame delivered by the UVC camera callback (RGBA or grayscale Bitmap).
     */
    fun processFrame(inputBitmap: Bitmap): Bitmap {
        val rgba = Mat()
        val gray = Mat()
        val thresh = Mat()
        Utils.bitmapToMat(inputBitmap, rgba)

        // Convert to grayscale & blur slightly to suppress sensor noise
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)

        // Isolate bright 850nm IR reflection of the white ball
        Imgproc.threshold(gray, thresh, brightnessThreshold, 255.0, Imgproc.THRESH_BINARY)

        val contours = mutableListOf<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(
            thresh,
            contours,
            hierarchy,
            Imgproc.RETR_EXTERNAL,
            Imgproc.CHAIN_APPROX_SIMPLE
        )

        var bestCenter: Point? = null
        var bestRadius = 0f
        var bestArea = 0.0

        for (contour in contours) {
            val area = Imgproc.contourArea(contour)
            if (area < minBallArea || area > maxBallArea) continue

            val contour2f = MatOfPoint2f(*contour.toArray())
            val perimeter = Imgproc.arcLength(contour2f, true)
            if (perimeter == 0.0) continue

            // Filter by circularity (1.0 = perfect circle)
            val circularity = 4.0 * Math.PI * area / (perimeter * perimeter)
            if (circularity > 0.65 && area > bestArea) {
                val center = Point()
                val radius = FloatArray(1)
                Imgproc.minEnclosingCircle(contour2f, center, radius)
                bestCenter = center
                bestRadius = radius[0]
                bestArea = area
            }
            contour2f.release()
        }

        // Draw green target circle on the detected ball
        if (bestCenter != null) {
            Imgproc.circle(rgba, bestCenter, bestRadius.toInt(), Scalar(0.0, 255.0, 0.0, 255.0), 4)
            Imgproc.circle(rgba, bestCenter, 4, Scalar(255.0, 0.0, 0.0, 255.0), -1)

            val cx = bestCenter.x.toInt()
            val cy = bestCenter.y.toInt()
            runOnUiThread {
                statusText.text = "BALL DETECTED | X: $cx  Y: $cy  R: ${bestRadius.toInt()}px"
            }
        } else {
            runOnUiThread {
                statusText.text = "Searching for ball..."
            }
        }

        val outBitmap = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, outBitmap)

        // Free native OpenCV memory every frame
        rgba.release()
        gray.release()
        thresh.release()
        hierarchy.release()
        contours.forEach { it.release() }

        return outBitmap
    }
}
