package com.filo.vision;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaRecorder;
import android.media.ToneGenerator;
import android.media.AudioManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
import android.text.SpannableString;
import android.text.Spanned;
import android.text.style.RelativeSizeSpan;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.util.Log;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.MediaController;
import android.widget.TextView;
import android.widget.VideoView;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends Activity {
    private static final String TAG = "FiloVision";
    private static final int INPUT = 300;
    private static final float SCORE_MIN = 0.5f;
    private static final long INFER_INTERVAL_MS = 220; // ~4.5 fps max
    private static final long WARN_COOLDOWN_MS = 3000;
    private static final long SEGMENT_MS = 3 * 60 * 1000L; // 3-minute segments
    private static final int KEEP_SEGMENTS = 10;           // non-ALARM segments kept

    private FrameLayout rootLayout;
    private TextureView textureView;
    private OverlayView overlay;
    private TextView statusView;
    private TextView bannerView;
    private TextView recTimerView;
    private Button soundButton;
    private Button flipButton;
    private Button recordButton;
    private Button photoButton;
    private Button recordsButton;
    private View flashView;
    private volatile boolean photoRequested = false;

    // --- Records viewer (own MediaStore files, no extra permissions) ---
    private FrameLayout recordsPanel;
    private ListView recordsList;
    private TextView recordsTitle;
    private FrameLayout playerPanel;
    private VideoView videoView;
    private ImageView photoView;
    private final List<MediaItem> mediaItems = new ArrayList<>();

    static class MediaItem {
        Uri uri;            // MediaStore uri (API 29+) or file:// fallback
        File file;          // fallback file (API 26-28), else null
        String name;
        long dateMs;
        long durationMs;    // video only
        long size;
        boolean isVideo;
        boolean alarm;
    }

    // --- Dashcam recording state (all recorder ops serialized on recLock, bg thread) ---
    private final Object recLock = new Object();
    private volatile boolean recording = false;       // user asked to record (incl. segment rollover)
    private volatile boolean recorderStarted = false; // current segment actually rolling
    private MediaRecorder recorder;
    private Size recordSize = new Size(1920, 1080);
    private Uri segmentUri;                  // MediaStore entry (API 29+)
    private ParcelFileDescriptor segmentPfd;
    private File segmentFile;                // fallback file (API 26-28)
    private String segmentName;              // FiloVision_yyyyMMdd_HHmmss.mp4
    private volatile boolean segmentAlarm = false; // «БЛИЗКО!» seen in current segment
    private long recordStartedAt = 0;        // total recording start, for the timer
    private volatile String statusNote = null;
    private volatile long statusNoteUntil = 0;
    private final Runnable segmentRollover = () -> rolloverSegment("3 минуты");
    private boolean soundOn = true;
    private volatile boolean flip180 = false; // manual extra 180-degree turn, persisted

    private HandlerThread bgThread;
    private Handler bgHandler;
    private CameraDevice camera;
    private CameraCaptureSession session;
    private ImageReader imageReader;
    private volatile Size previewSize = new Size(1280, 720);
    private volatile int sensorOrientation = 90;
    // Diagnostics shown in the status line (filled by configureTransform).
    private volatile int diagRootW = 0, diagRootH = 0;
    private volatile int diagViewW = 0, diagViewH = 0;
    private volatile int diagFitW = 0, diagFitH = 0;
    private volatile int diagPrevRot = 0; // rotation applied to preview texture (0 or flip 180)
    private volatile int relativeRotation = 0; // degrees to rotate sensor frame CW to upright
    private volatile int lastDispDeg = -1;

    /** Rotation actually applied everywhere: automatic + manual flip. */
    private int effectiveRotation() {
        return (relativeRotation + (flip180 ? 180 : 0)) % 360;
    }

    private Interpreter interpreter;
    private ByteBuffer modelBuffer; // keep alive for interpreter lifetime
    private List<String> labels = new ArrayList<>();
    private final Map<String, String> ru = new HashMap<>();
    private volatile boolean inferBusy = false;
    private long lastInferStart = 0;
    private long lastWarnAt = 0;
    private double fpsEma = 0;
    private ToneGenerator tone;

    static class Detection {
        float top, left, bottom, right, score;
        String label; // russian
        boolean vehicleOrPerson;
    }

    class OverlayView extends View {
        volatile List<Detection> dets = new ArrayList<>();
        volatile int uprightW = 1280, uprightH = 720;
        private final Paint box = new Paint();
        private final Paint text = new Paint();
        private final Paint bg = new Paint();
        OverlayView(Context c) {
            super(c);
            box.setStyle(Paint.Style.STROKE); box.setStrokeWidth(6f); box.setColor(Color.GREEN);
            text.setColor(Color.WHITE); text.setTextSize(44f); text.setFakeBoldText(true);
            bg.setColor(Color.argb(170, 0, 120, 0));
        }
        @Override protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            int vw = getWidth(), vh = getHeight();
            if (vw == 0 || vh == 0) return;
            // Letterbox mapping: upright image scaled to fit INSIDE the view,
            // centered, never stretched and never cropped. This is exactly the
            // rectangle configureTransform sizes the TextureView to, so boxes
            // land on the objects.
            float scale = Math.min((float) vw / uprightW, (float) vh / uprightH);
            float dw = uprightW * scale, dh = uprightH * scale;
            float ox = (vw - dw) / 2f, oy = (vh - dh) / 2f;
            for (Detection d : dets) {
                float l = ox + d.left * dw, t = oy + d.top * dh;
                float r = ox + d.right * dw, b = oy + d.bottom * dh;
                boolean close = d.vehicleOrPerson && (d.bottom - d.top) > 0.45f;
                box.setColor(close ? Color.RED : Color.GREEN);
                bg.setColor(close ? Color.argb(190, 180, 0, 0) : Color.argb(170, 0, 120, 0));
                canvas.drawRect(l, t, r, b, box);
                String s = d.label + " " + Math.round(d.score * 100) + "%";
                float tw = text.measureText(s);
                float ty = Math.max(t, 50f);
                canvas.drawRect(l, ty - 50f, l + tw + 16f, ty + 8f, bg);
                canvas.drawText(s, l + 8f, ty - 8f, text);
            }
        }
    }

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        // Key from 0.4.0: a flip180 saved by older versions must not turn the
        // picture upside down again. Default is the correct automatic rotation;
        // the button remains as a manual fallback and saves under the new key.
        flip180 = getSharedPreferences("filo_vision", MODE_PRIVATE).getBoolean("flip180_v4", false);
        ru.put("person", "человек"); ru.put("bicycle", "велосипед"); ru.put("car", "машина");
        ru.put("motorcycle", "мотоцикл"); ru.put("bus", "автобус"); ru.put("truck", "грузовик");
        ru.put("train", "поезд"); ru.put("traffic light", "светофор"); ru.put("stop sign", "знак STOP");

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK); // letterbox bars
        rootLayout = root;
        textureView = new TextureView(this);
        FrameLayout.LayoutParams texLp = new FrameLayout.LayoutParams(-2, -2);
        texLp.gravity = Gravity.CENTER;
        root.addView(textureView, texLp);
        // Re-fit the preview whenever the window size is known/changes.
        root.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, orr, ob) -> {
            if (r - l != orr - ol || b - t != ob - ot) configureTransform(r - l, b - t);
        });
        overlay = new OverlayView(this);
        root.addView(overlay, new FrameLayout.LayoutParams(-1, -1));

        statusView = new TextView(this);
        statusView.setTextColor(Color.WHITE); statusView.setTextSize(18f);
        statusView.setBackgroundColor(Color.argb(140, 0, 0, 0));
        statusView.setPadding(24, 12, 24, 12);
        statusView.setText("Filo Vision 0.6.1 — запуск…");
        FrameLayout.LayoutParams slp = new FrameLayout.LayoutParams(-1, -2);
        slp.gravity = Gravity.TOP | Gravity.START; slp.setMargins(16, 16, 16, 16);
        root.addView(statusView, slp);

        recTimerView = new TextView(this);
        recTimerView.setTextColor(Color.WHITE); recTimerView.setTextSize(24f);
        recTimerView.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        recTimerView.setBackgroundColor(Color.argb(190, 180, 0, 0));
        recTimerView.setPadding(28, 10, 28, 10);
        recTimerView.setText("● REC 00:00");
        recTimerView.setVisibility(View.GONE);
        FrameLayout.LayoutParams rlp = new FrameLayout.LayoutParams(-2, -2);
        rlp.gravity = Gravity.TOP | Gravity.CENTER_HORIZONTAL; rlp.setMargins(16, 220, 16, 16);
        root.addView(recTimerView, rlp);

        // Two rows of buttons at the bottom (portrait, narrow screen):
        // row 1: ЗАПИСЬ / ФОТО / ЗАПИСИ, row 2: ПЕРЕВЕРНУТЬ / ЗВУК.
        LinearLayout buttons = new LinearLayout(this);
        buttons.setOrientation(LinearLayout.VERTICAL);
        buttons.setGravity(Gravity.CENTER_HORIZONTAL);
        LinearLayout row1 = new LinearLayout(this);
        row1.setOrientation(LinearLayout.HORIZONTAL);
        row1.setGravity(Gravity.CENTER_HORIZONTAL);
        LinearLayout row2 = new LinearLayout(this);
        row2.setOrientation(LinearLayout.HORIZONTAL);
        row2.setGravity(Gravity.CENTER_HORIZONTAL);
        buttons.addView(row1);
        buttons.addView(row2);
        recordButton = new Button(this);
        recordButton.setText("● Запись");
        recordButton.setTextColor(Color.rgb(200, 0, 0));
        recordButton.setTextSize(20f);
        recordButton.setOnClickListener(v -> {
            if (recording) stopRecordingAsync();
            else startRecordingAsync();
        });
        row1.addView(recordButton);
        photoButton = new Button(this);
        photoButton.setText("📷 Фото");
        photoButton.setTextSize(20f);
        photoButton.setOnClickListener(v -> takePhoto());
        row1.addView(photoButton);
        recordsButton = new Button(this);
        recordsButton.setText("▶ Записи");
        recordsButton.setTextSize(20f);
        recordsButton.setOnClickListener(v -> openRecords());
        row1.addView(recordsButton);
        flipButton = new Button(this);
        flipButton.setText("Перевернуть");
        flipButton.setOnClickListener(v -> {
            flip180 = !flip180;
            getSharedPreferences("filo_vision", MODE_PRIVATE).edit()
                    .putBoolean("flip180_v4", flip180).apply();
            overlay.dets = new ArrayList<>();
            overlay.invalidate();
            configureTransform(textureView.getWidth(), textureView.getHeight());
            // Orientation hint is baked into the segment at its start: roll to a
            // fresh segment so the video turns with the preview.
            if (recording && bgHandler != null) bgHandler.post(() -> rolloverSegment("переворот"));
        });
        row2.addView(flipButton);
        soundButton = new Button(this);
        soundButton.setText("Звук: вкл");
        soundButton.setOnClickListener(v -> {
            soundOn = !soundOn;
            soundButton.setText(soundOn ? "Звук: вкл" : "Звук: выкл");
        });
        row2.addView(soundButton);
        FrameLayout.LayoutParams blp = new FrameLayout.LayoutParams(-2, -2);
        blp.gravity = Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL; blp.setMargins(16, 16, 16, 32);
        root.addView(buttons, blp);

        bannerView = new TextView(this);
        bannerView.setText("БЛИЗКО!");
        bannerView.setTextColor(Color.WHITE); bannerView.setTextSize(56f);
        bannerView.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        bannerView.setBackgroundColor(Color.argb(210, 200, 0, 0));
        bannerView.setPadding(48, 16, 48, 16);
        bannerView.setVisibility(View.GONE);
        FrameLayout.LayoutParams wlp = new FrameLayout.LayoutParams(-2, -2);
        wlp.gravity = Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL; wlp.setMargins(16, 16, 16, 340);
        root.addView(bannerView, wlp);

        // White flash shown briefly after a photo is taken.
        flashView = new View(this);
        flashView.setBackgroundColor(Color.WHITE);
        flashView.setAlpha(0f);
        flashView.setVisibility(View.GONE);
        root.addView(flashView, new FrameLayout.LayoutParams(-1, -1));

        buildRecordsPanels(root);

        setContentView(root);
        tone = new ToneGenerator(AudioManager.STREAM_ALARM, 100);
        // Recording timer tick (UI thread via view handler).
        final Runnable[] tick = new Runnable[1];
        tick[0] = () -> {
            if (recording && recordStartedAt > 0) {
                long sec = (System.currentTimeMillis() - recordStartedAt) / 1000;
                recTimerView.setText(String.format(Locale.US, "● REC %02d:%02d", sec / 60, sec % 60));
            }
            recTimerView.postDelayed(tick[0], 500);
        };
        recTimerView.postDelayed(tick[0], 500);

        textureView.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            public void onSurfaceTextureAvailable(SurfaceTexture st, int w, int h) {
                if (camera == null) { maybeOpenCamera(); return; }
                // Surface was recreated (e.g. display flipped 180): rebind session to it.
                if (bgHandler != null) bgHandler.post(() -> {
                    try { if (session != null) { session.close(); session = null; } }
                    catch (Exception ignored) {}
                    startSession();
                });
            }
            public void onSurfaceTextureSizeChanged(SurfaceTexture st, int w, int h) {
                updateDisplayRotation();
                configureTransform(w, h);
            }
            public boolean onSurfaceTextureDestroyed(SurfaceTexture st) { return true; }
            public void onSurfaceTextureUpdated(SurfaceTexture st) {}
        });

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
        }
        new Thread(this::loadModel).start();
    }

    @Override public void onRequestPermissionsResult(int code, String[] perms, int[] res) {
        super.onRequestPermissionsResult(code, perms, res);
        if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) maybeOpenCamera();
        else setStatus("Filo Vision — нет доступа к камере. Разрешите камеру в настройках приложения.");
    }

    private void setStatus(final String s) {
        runOnUiThread(() -> statusView.setText(s));
    }

    private void loadModel() {
        try {
            BufferedReader br = new BufferedReader(new InputStreamReader(getAssets().open("labelmap.txt"), "UTF-8"));
            String line; while ((line = br.readLine()) != null) labels.add(line.trim());
            br.close();
            InputStream is = getAssets().open("detect.tflite");
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[65536]; int n;
            while ((n = is.read(buf)) > 0) bos.write(buf, 0, n);
            is.close();
            modelBuffer = ByteBuffer.allocateDirect(bos.size()).order(ByteOrder.nativeOrder());
            modelBuffer.put(bos.toByteArray()); modelBuffer.rewind();
            Interpreter.Options opts = new Interpreter.Options();
            opts.setNumThreads(4);
            interpreter = new Interpreter(modelBuffer, opts);
            setStatus("Filo Vision — модель готова, жду камеру…");
        } catch (Exception e) {
            Log.e(TAG, "model load failed", e);
            setStatus("Filo Vision — ОШИБКА модели: " + e.getMessage());
        }
    }

    @Override public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        // display rotation changed: recompute rotation, keep camera running.
        updateDisplayRotation();
        configureTransform(textureView.getWidth(), textureView.getHeight());
    }

    private int displayDegrees() {
        int rot = getWindowManager().getDefaultDisplay().getRotation();
        return rot == Surface.ROTATION_90 ? 90 : rot == Surface.ROTATION_180 ? 180
                : rot == Surface.ROTATION_270 ? 270 : 0;
    }

    /** Recompute relativeRotation from current display rotation. UI thread. */
    private void updateDisplayRotation() {
        int dispDeg = displayDegrees();
        int rel = (sensorOrientation - dispDeg + 360) % 360;
        if (dispDeg != lastDispDeg || rel != relativeRotation) {
            boolean relChanged = rel != relativeRotation && lastDispDeg != -1;
            lastDispDeg = dispDeg;
            relativeRotation = rel;
            overlay.dets = new ArrayList<>(); // stale boxes are in the old orientation
            overlay.invalidate();
            Log.i(TAG, "dispDeg=" + dispDeg + " relRot=" + rel + " flip180=" + flip180);
            configureTransform(0, 0);
            if (relChanged && recording && bgHandler != null)
                bgHandler.post(() -> rolloverSegment("поворот телефона"));
        }
    }

    @Override protected void onResume() {
        super.onResume();
        updateDisplayRotation();
        bgThread = new HandlerThread("filo-vision");
        bgThread.start();
        bgHandler = new Handler(bgThread.getLooper());
        if (textureView.isAvailable()) maybeOpenCamera();
    }

    @Override protected void onPause() {
        if (playerPanel != null && playerPanel.getVisibility() == View.VISIBLE) closePlayer();
        if (recording) { // finalize the segment before the camera goes away
            recording = false;
            if (bgHandler != null) bgHandler.removeCallbacks(segmentRollover);
            synchronized (recLock) { finalizeSegmentLocked(); }
            updateRecUi();
        }
        closeCamera();
        if (bgThread != null) { bgThread.quitSafely(); bgThread = null; bgHandler = null; }
        super.onPause();
    }

    private void maybeOpenCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
        if (!textureView.isAvailable() || camera != null || bgHandler == null) return;
        openCamera();
    }

    private void openCamera() {
        try {
            CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            String chosenId = null;
            CameraCharacteristics chosenChars = null;
            for (String id : cm.getCameraIdList()) {
                CameraCharacteristics ch = cm.getCameraCharacteristics(id);
                Integer facing = ch.get(CameraCharacteristics.LENS_FACING);
                if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                    chosenId = id; chosenChars = ch; break;
                }
            }
            if (chosenId == null) { setStatus("Filo Vision — задняя камера не найдена"); return; }
            Integer so = chosenChars.get(CameraCharacteristics.SENSOR_ORIENTATION);
            sensorOrientation = so != null ? so : 90;
            int dispDeg = displayDegrees();
            lastDispDeg = dispDeg;
            relativeRotation = (sensorOrientation - dispDeg + 360) % 360;

            StreamConfigurationMap map = chosenChars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            Size[] texSizes = map.getOutputSizes(SurfaceTexture.class);
            Size[] yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888);
            previewSize = chooseSize(texSizes, yuvSizes);
            recordSize = chooseRecordSize(map.getOutputSizes(MediaRecorder.class));
            Log.i(TAG, "preview=" + previewSize + " record=" + recordSize
                    + " sensor=" + sensorOrientation + " relRot=" + relativeRotation);
            configureTransform(0, 0); // posts to UI thread; fit view to real buffer aspect

            imageReader = ImageReader.newInstance(previewSize.getWidth(), previewSize.getHeight(),
                    ImageFormat.YUV_420_888, 2);
            imageReader.setOnImageAvailableListener(this::onFrame, bgHandler);

            cm.openCamera(chosenId, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice dev) { camera = dev; startSession(); }
                public void onDisconnected(CameraDevice dev) { dev.close(); camera = null; }
                public void onError(CameraDevice dev, int err) {
                    dev.close(); camera = null;
                    setStatus("Filo Vision — ошибка камеры " + err);
                }
            }, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "openCamera failed", e);
            setStatus("Filo Vision — ошибка камеры: " + e.getMessage());
        }
    }

    private Size chooseSize(Size[] a, Size[] b) {
        List<Size> common = new ArrayList<>();
        for (Size s : a) for (Size t : b)
            if (s.getWidth() == t.getWidth() && s.getHeight() == t.getHeight()) common.add(s);
        // Prefer 16:9 (matches the 1080p recording; upright in portrait it
        // is 9:16 and fills the screen width, letterbox bars top/bottom);
        // among those, the largest <=1280x720.
        // Fallback: closest aspect to 16:9, then largest.
        Size best = null;
        double bestAspectDiff = Double.MAX_VALUE;
        for (Size s : common) {
            if (s.getWidth() > 1280 || s.getHeight() > 720) continue;
            double diff = Math.abs((double) s.getWidth() / s.getHeight() - 16.0 / 9.0);
            long area = (long) s.getWidth() * s.getHeight();
            if (best == null || diff < bestAspectDiff - 0.01
                    || (diff <= bestAspectDiff + 0.01
                        && area > (long) best.getWidth() * best.getHeight())) {
                best = s; bestAspectDiff = diff;
            }
        }
        if (best != null) return best;
        return new Size(1280, 720);
    }

    /**
     * Recording size in SENSOR coordinates: 1920x1080 if offered, else
     * 1280x720, else largest <=1080p. With the phone upright,
     * setOrientationHint(90) in prepareSegmentLocked() makes players show
     * it as 1080x1920 portrait video — vertical and unstretched.
     */
    private Size chooseRecordSize(Size[] sizes) {
        if (sizes != null) {
            for (Size s : sizes) if (s.getWidth() == 1920 && s.getHeight() == 1080) return s;
            for (Size s : sizes) if (s.getWidth() == 1280 && s.getHeight() == 720) return s;
            Size best = null;
            for (Size s : sizes) {
                if (s.getWidth() > 1920 || s.getHeight() > 1080) continue;
                if (best == null || (long) s.getWidth() * s.getHeight()
                        > (long) best.getWidth() * best.getHeight()) best = s;
            }
            if (best != null) return best;
        }
        return new Size(1280, 720);
    }

    /** Preview+inference session; if a segment is rolling, keep its surface attached. */
    private void startSession() {
        createSession(recording && recorder != null, null);
    }

    /**
     * (Re)build the capture session: preview + ImageReader always, plus the
     * MediaRecorder surface when withRecorder. onReady runs on bgHandler once
     * frames are flowing (used to start the recorder exactly then).
     */
    private void createSession(boolean withRecorder, final Runnable onReady) {
        if (camera == null || imageReader == null || !textureView.isAvailable()) return;
        try {
            if (session != null) { session.close(); session = null; }
            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            Surface previewSurface = new Surface(st);
            configureTransform(textureView.getWidth(), textureView.getHeight());
            final CaptureRequest.Builder req = camera.createCaptureRequest(
                    withRecorder ? CameraDevice.TEMPLATE_RECORD : CameraDevice.TEMPLATE_PREVIEW);
            req.addTarget(previewSurface);
            req.addTarget(imageReader.getSurface());
            List<Surface> surfaces = new ArrayList<>(Arrays.asList(previewSurface, imageReader.getSurface()));
            if (withRecorder && recorder != null) {
                Surface recSurface = recorder.getSurface();
                req.addTarget(recSurface);
                surfaces.add(recSurface);
            }
            camera.createCaptureSession(surfaces,
                    new CameraCaptureSession.StateCallback() {
                        public void onConfigured(CameraCaptureSession s) {
                            session = s;
                            try {
                                req.set(CaptureRequest.CONTROL_AF_MODE,
                                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
                                s.setRepeatingRequest(req.build(), null, bgHandler);
                                if (onReady != null) onReady.run();
                                else setStatus("Filo Vision 0.6.1 — камера работает, смотрю на дорогу");
                            } catch (Exception e) {
                                Log.e(TAG, "repeating", e);
                                if (withRecorder) failRecording("ошибка запуска записи: " + e.getMessage());
                            }
                        }
                        public void onConfigureFailed(CameraCaptureSession s) {
                            if (withRecorder) {
                                // 1080p+preview+YUV may exceed stream combos on some
                                // phones: drop record size to 720p and retry once.
                                if (recordSize.getWidth() > 1280) {
                                    recordSize = new Size(1280, 720);
                                    setNote("запись переведена на 1280x720");
                                    if (bgHandler != null) bgHandler.post(() -> rolloverSegment("720p"));
                                } else {
                                    failRecording("камера не приняла запись");
                                }
                            } else {
                                setStatus("Filo Vision — не удалось запустить камеру");
                            }
                        }
                    }, bgHandler);
        } catch (Exception e) {
            Log.e(TAG, "createSession failed", e);
            if (withRecorder) failRecording("ошибка записи: " + e.getMessage());
            else setStatus("Filo Vision — ошибка запуска: " + e.getMessage());
        }
    }

    /**
     * Fit the preview WITHOUT stretching, letterbox (fit-inside) style,
     * in PORTRAIT (0.5.0: the user does not want to hold the phone sideways).
     *
     * The sensor buffer is landscape (1280x720, sensorOrientation 90); with
     * the phone upright (display rotation 0) effectiveRotation() is 90, so
     * the upright picture is 720x1280 and letterboxes into the portrait
     * screen as e.g. 1080x1920 with black bars top/bottom.
     *
     * Mechanism, and why not the 0.4.0 one: 0.4.0 sized the TextureView to
     * the UNROTATED buffer aspect and turned it with view.setRotation().
     * In landscape that view fit inside the root, but in portrait the
     * unrotated bounds would be 1920 wide in a 1080-wide root — a child
     * larger than its parent gets measured down to the parent size, which
     * is exactly how 0.3.1 squashed the picture on the user's POCO.
     *
     * So now the TextureView itself is sized to the UPRIGHT letterbox
     * rectangle (dispW x dispH, always entirely inside the root, centered).
     * OverlayView uses the same fit-inside formula over the whole root,
     * i.e. the same centered rectangle, so boxes land on the objects.
     * vw/vh arguments from old call sites are ignored: the root size is
     * the screen area the preview must fit into.
     *
     * Rotation of the texture content (0.6.1 fix, from the user's 0.5.0
     * screenshot): the preview SurfaceTexture is ALREADY oriented upright
     * by the camera HAL / SurfaceTexture transform — canonical Camera2
     * configureTransform applies NO rotation matrix at display rotation 0.
     * 0.5.0/0.6.0 additionally rotated the texture by effectiveRotation()
     * (+90 CW in portrait), which turned the already-upright picture
     * sideways clockwise (feet on the left, TV on the right in the
     * screenshot). Changing the sign to -90 would tilt it sideways the
     * other way; the correct preview matrix in portrait is identity.
     * Only the manual flip180 adds a 180-degree turn on top.
     *
     * The other paths consume RAW sensor frames, which are NOT oriented
     * by the HAL, so they keep effectiveRotation() unchanged: inference
     * sampling (sensor -> upright CW), photo postRotate, and the video
     * orientationHint (90 at sensor=90/disp=0, the standard value).
     */
    private void configureTransform(int ignoredW, int ignoredH) {
        if (rootLayout == null || textureView == null) return;
        if (android.os.Looper.myLooper() != android.os.Looper.getMainLooper()) {
            textureView.post(() -> configureTransform(0, 0));
            return;
        }
        int vw = rootLayout.getWidth(), vh = rootLayout.getHeight();
        if (vw == 0 || vh == 0) return;
        int rot = effectiveRotation();
        int bw = previewSize.getWidth(), bh = previewSize.getHeight();
        int uw = (rot == 90 || rot == 270) ? bh : bw;
        int uh = (rot == 90 || rot == 270) ? bw : bh;
        overlay.uprightW = uw; overlay.uprightH = uh;
        float fit = Math.min((float) vw / uw, (float) vh / uh);
        int dispW = Math.round(uw * fit), dispH = Math.round(uh * fit);
        FrameLayout.LayoutParams lp = (FrameLayout.LayoutParams) textureView.getLayoutParams();
        if (lp.width != dispW || lp.height != dispH || lp.gravity != Gravity.CENTER) {
            lp.width = dispW; lp.height = dispH; lp.gravity = Gravity.CENTER;
            textureView.setLayoutParams(lp);
        }
        textureView.setRotation(0);
        // Preview texture is already upright (see above): identity matrix,
        // plus 180 degrees only when the user pressed "Перевернуть".
        // Corners TL(0,0), TR(dispW,0), BL(0,dispH) of the view rect.
        int prevRot = flip180 ? 180 : 0;
        diagPrevRot = prevRot;
        float[] src = {0, 0, dispW, 0, 0, dispH};
        float[] dst = prevRot == 180
                ? new float[]{dispW, dispH, 0, dispH, dispW, 0}
                : src.clone();
        Matrix m = new Matrix();
        m.setPolyToPoly(src, 0, dst, 0, 3);
        textureView.setTransform(m);
        diagRootW = vw; diagRootH = vh;
        diagViewW = dispW; diagViewH = dispH;
        diagFitW = dispW; diagFitH = dispH;
        Log.i(TAG, "preview letterbox: root=" + vw + "x" + vh + " buffer=" + bw + "x" + bh
                + " sensor=" + sensorOrientation + " disp=" + lastDispDeg
                + " effRot=" + rot + " flip=" + flip180
                + " view=" + dispW + "x" + dispH + " fit=" + dispW + "x" + dispH);
    }

    /** One-line diagnostics for the status view, so a screenshot shows the numbers. */
    private String diagString() {
        return String.format(Locale.US,
                "preview %dx%d, sensor %d, disp %d, effRot %d, prevRot %d, flip %d, view %dx%d, fit %dx%d, root %dx%d",
                previewSize.getWidth(), previewSize.getHeight(), sensorOrientation,
                lastDispDeg, effectiveRotation(), diagPrevRot, flip180 ? 1 : 0,
                diagViewW, diagViewH, diagFitW, diagFitH, diagRootW, diagRootH);
    }

    // ---------------- Dashcam recording ----------------

    private void setNote(String msg) {
        statusNote = msg;
        statusNoteUntil = System.currentTimeMillis() + 8000;
        setStatus("Filo Vision 0.6.1 — " + msg);
    }

    private void updateRecUi() {
        runOnUiThread(() -> {
            recordButton.setText(recording ? "■ Стоп" : "● Запись");
            recTimerView.setVisibility(recording ? View.VISIBLE : View.GONE);
            if (!recording) recTimerView.setText("● REC 00:00");
        });
    }

    private void startRecordingAsync() {
        if (camera == null) { setNote("камера ещё не готова, запись не начата"); return; }
        if (bgHandler == null) return;
        recording = true;
        recordStartedAt = System.currentTimeMillis();
        updateRecUi();
        bgHandler.post(() -> {
            synchronized (recLock) {
                try {
                    prepareSegmentLocked();
                } catch (Exception e) {
                    Log.e(TAG, "prepare segment failed", e);
                    failRecording("не удалось начать запись: " + e.getMessage());
                    return;
                }
            }
            createSession(true, this::startRecorderNow);
        });
    }

    /** Runs on bgHandler when frames flow into the recorder surface. */
    private void startRecorderNow() {
        synchronized (recLock) {
            if (!recording || recorder == null || recorderStarted) return;
            try {
                recorder.start();
                recorderStarted = true;
                segmentAlarm = false;
                if (bgHandler != null) {
                    bgHandler.removeCallbacks(segmentRollover);
                    bgHandler.postDelayed(segmentRollover, SEGMENT_MS);
                }
                setNote("запись идёт: " + segmentName);
            } catch (Exception e) {
                Log.e(TAG, "recorder.start failed", e);
                failRecording("запись не стартовала: " + e.getMessage());
            }
        }
    }

    private void stopRecordingAsync() {
        recording = false;
        updateRecUi();
        if (bgHandler == null) return;
        bgHandler.removeCallbacks(segmentRollover);
        bgHandler.post(() -> {
            synchronized (recLock) { finalizeSegmentLocked(); }
            cleanupOldSegments();
            createSession(false, null);
            setNote("запись остановлена, видео в галерее (папка FiloVision)");
        });
    }

    /** Close current segment and immediately open the next (bg thread). */
    private void rolloverSegment(String why) {
        if (!recording) return;
        Log.i(TAG, "segment rollover: " + why);
        synchronized (recLock) { finalizeSegmentLocked(); }
        cleanupOldSegments();
        if (!recording) return;
        synchronized (recLock) {
            try {
                prepareSegmentLocked();
            } catch (Exception e) {
                Log.e(TAG, "prepare next segment failed", e);
                failRecording("запись прервалась: " + e.getMessage());
                return;
            }
        }
        createSession(true, this::startRecorderNow);
    }

    private void failRecording(String msg) {
        recording = false;
        if (bgHandler != null) bgHandler.removeCallbacks(segmentRollover);
        synchronized (recLock) { discardSegmentLocked(); }
        updateRecUi();
        setNote(msg);
        if (bgHandler != null) bgHandler.post(() -> createSession(false, null));
    }

    /** Create the output (MediaStore pending entry or fallback file) and prepare recorder. */
    private void prepareSegmentLocked() throws Exception {
        segmentName = "FiloVision_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                .format(new Date()) + ".mp4";
        segmentAlarm = false;
        recorder = new MediaRecorder();
        recorder.setVideoSource(MediaRecorder.VideoSource.SURFACE);
        recorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4);
        if (Build.VERSION.SDK_INT >= 29) {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Video.Media.DISPLAY_NAME, segmentName);
            cv.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
            cv.put(MediaStore.Video.Media.RELATIVE_PATH,
                    Environment.DIRECTORY_MOVIES + "/FiloVision");
            cv.put(MediaStore.Video.Media.IS_PENDING, 1);
            Uri collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY);
            segmentUri = getContentResolver().insert(collection, cv);
            if (segmentUri == null) throw new IllegalStateException("MediaStore отказал (нет места?)");
            segmentPfd = getContentResolver().openFileDescriptor(segmentUri, "w");
            if (segmentPfd == null) throw new IllegalStateException("не открыть файл записи");
            recorder.setOutputFile(segmentPfd.getFileDescriptor());
        } else {
            File dir = new File(getExternalFilesDir(Environment.DIRECTORY_MOVIES), "FiloVision");
            if (!dir.exists() && !dir.mkdirs()) throw new IllegalStateException("не создать папку записи");
            segmentFile = new File(dir, segmentName);
            recorder.setOutputFile(segmentFile.getAbsolutePath());
        }
        int bitrate = recordSize.getWidth() >= 1920 ? 8_000_000
                : recordSize.getWidth() >= 1280 ? 5_000_000 : 3_000_000;
        recorder.setVideoEncodingBitRate(bitrate);
        recorder.setVideoFrameRate(30);
        recorder.setVideoSize(recordSize.getWidth(), recordSize.getHeight());
        recorder.setVideoEncoder(MediaRecorder.VideoEncoder.H264);
        recorder.setOrientationHint(effectiveRotation());
        recorder.prepare();
    }

    /** Stop and publish the current segment; ALARM segments get the _ALARM suffix. */
    private void finalizeSegmentLocked() {
        if (recorder == null) return;
        boolean ok = recorderStarted;
        if (recorderStarted) {
            try { recorder.stop(); }
            catch (Exception e) { Log.e(TAG, "recorder.stop failed", e); ok = false; }
        }
        recorderStarted = false;
        try { recorder.reset(); } catch (Exception ignored) {}
        try { recorder.release(); } catch (Exception ignored) {}
        recorder = null;
        if (segmentPfd != null) {
            try { segmentPfd.close(); } catch (Exception ignored) {}
            segmentPfd = null;
        }
        String finalName = segmentAlarm
                ? segmentName.replace(".mp4", "_ALARM.mp4") : segmentName;
        try {
            if (segmentUri != null) {
                if (ok) {
                    ContentValues cv = new ContentValues();
                    cv.put(MediaStore.Video.Media.IS_PENDING, 0);
                    if (segmentAlarm) cv.put(MediaStore.Video.Media.DISPLAY_NAME, finalName);
                    getContentResolver().update(segmentUri, cv, null, null);
                    Log.i(TAG, "segment saved: " + finalName);
                } else {
                    getContentResolver().delete(segmentUri, null, null);
                    Log.i(TAG, "segment discarded (too short/broken): " + segmentName);
                }
            } else if (segmentFile != null) {
                if (ok && segmentAlarm) {
                    File renamed = new File(segmentFile.getParent(), finalName);
                    if (segmentFile.renameTo(renamed)) segmentFile = renamed;
                } else if (!ok) {
                    segmentFile.delete();
                }
            }
        } catch (Exception e) {
            Log.e(TAG, "finalize segment failed", e);
            setNote("ошибка сохранения видео: " + e.getMessage());
        }
        segmentUri = null;
        segmentFile = null;
        segmentAlarm = false;
    }

    private void discardSegmentLocked() {
        recorderStarted = false;
        if (recorder != null) {
            try { recorder.reset(); } catch (Exception ignored) {}
            try { recorder.release(); } catch (Exception ignored) {}
            recorder = null;
        }
        if (segmentPfd != null) {
            try { segmentPfd.close(); } catch (Exception ignored) {}
            segmentPfd = null;
        }
        try {
            if (segmentUri != null) getContentResolver().delete(segmentUri, null, null);
            if (segmentFile != null) segmentFile.delete();
        } catch (Exception ignored) {}
        segmentUri = null;
        segmentFile = null;
        segmentAlarm = false;
    }

    /** Keep the newest KEEP_SEGMENTS plain segments; _ALARM segments are never deleted. */
    private void cleanupOldSegments() {
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                Uri collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY);
                String[] proj = {MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME};
                String sel = MediaStore.Video.Media.RELATIVE_PATH + " LIKE ? AND "
                        + MediaStore.Video.Media.DISPLAY_NAME + " LIKE ?";
                String[] args = {"%FiloVision%", "FiloVision_%"};
                Cursor c = getContentResolver().query(collection, proj, sel, args,
                        MediaStore.Video.Media.DATE_ADDED + " DESC, "
                                + MediaStore.Video.Media._ID + " DESC");
                if (c == null) return;
                int kept = 0;
                while (c.moveToNext()) {
                    String name = c.getString(1);
                    if (name != null && name.contains("_ALARM")) continue;
                    if (++kept > KEEP_SEGMENTS) {
                        Uri uri = Uri.withAppendedPath(collection, String.valueOf(c.getLong(0)));
                        getContentResolver().delete(uri, null, null);
                        Log.i(TAG, "old segment deleted: " + name);
                    }
                }
                c.close();
            } else {
                File dir = new File(getExternalFilesDir(Environment.DIRECTORY_MOVIES), "FiloVision");
                File[] files = dir.listFiles((d, n) -> n.startsWith("FiloVision_") && n.endsWith(".mp4"));
                if (files == null) return;
                Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
                int kept = 0;
                for (File f : files) {
                    if (f.getName().contains("_ALARM")) continue;
                    if (++kept > KEEP_SEGMENTS) f.delete();
                }
            }
        } catch (Exception e) {
            Log.e(TAG, "cleanup failed", e);
        }
    }

    // ---------------- Photo ----------------

    private void takePhoto() {
        if (camera == null) { setNote("камера ещё не готова, фото не сделано"); return; }
        photoRequested = true; // next YUV frame on bg thread becomes the photo
        flashView.setVisibility(View.VISIBLE);
        flashView.setAlpha(0.9f);
        flashView.animate().alpha(0f).setDuration(250)
                .withEndAction(() -> flashView.setVisibility(View.GONE)).start();
    }

    /**
     * Photo from the current preview YUV frame (1280x720 sensor -> upright
     * 720x1280 in portrait). Deliberately NOT a separate JPEG stream: a 4th
     * stream (preview+YUV+recorder+JPEG) risks failing the session combo
     * while recording; the preview frame is always there, works during
     * recording, and cannot break the session. Runs on bgHandler.
     */
    private void savePhotoFromFrame(Image image) {
        try {
            Bitmap upright = yuvToUprightBitmap(image, effectiveRotation());
            String name = "FiloVision_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date()) + ".jpg";
            if (Build.VERSION.SDK_INT >= 29) {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Images.Media.DISPLAY_NAME, name);
                cv.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
                cv.put(MediaStore.Images.Media.RELATIVE_PATH,
                        Environment.DIRECTORY_PICTURES + "/FiloVision");
                cv.put(MediaStore.Images.Media.IS_PENDING, 1);
                Uri collection = MediaStore.Images.Media
                        .getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY);
                Uri uri = getContentResolver().insert(collection, cv);
                if (uri == null) throw new IllegalStateException("MediaStore отказал (нет места?)");
                try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                    if (os == null || !upright.compress(Bitmap.CompressFormat.JPEG, 92, os))
                        throw new IllegalStateException("не записать JPEG");
                }
                ContentValues done = new ContentValues();
                done.put(MediaStore.Images.Media.IS_PENDING, 0);
                getContentResolver().update(uri, done, null, null);
            } else {
                File dir = new File(getExternalFilesDir(Environment.DIRECTORY_PICTURES), "FiloVision");
                if (!dir.exists() && !dir.mkdirs())
                    throw new IllegalStateException("не создать папку фото");
                File f = new File(dir, name);
                int i = 2;
                while (f.exists()) f = new File(dir, name.replace(".jpg", "_" + (i++) + ".jpg"));
                try (OutputStream os = new java.io.FileOutputStream(f)) {
                    if (!upright.compress(Bitmap.CompressFormat.JPEG, 92, os))
                        throw new IllegalStateException("не записать JPEG");
                }
                name = f.getName();
            }
            upright.recycle();
            setNote("Фото сохранено: " + name + " (галерея, папка FiloVision)");
        } catch (Exception e) {
            Log.e(TAG, "photo failed", e);
            setNote("фото не сохранилось: " + e.getMessage());
        }
    }

    private Bitmap yuvToUprightBitmap(Image image, int rot) {
        int w = image.getWidth(), h = image.getHeight();
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer yBuf = planes[0].getBuffer(), uBuf = planes[1].getBuffer(), vBuf = planes[2].getBuffer();
        int yRs = planes[0].getRowStride(), yPs = planes[0].getPixelStride();
        int uRs = planes[1].getRowStride(), uPs = planes[1].getPixelStride();
        int vRs = planes[2].getRowStride(), vPs = planes[2].getPixelStride();
        int[] px = new int[w * h];
        for (int y = 0; y < h; y++) {
            int yRow = y * yRs, uRow = (y / 2) * uRs, vRow = (y / 2) * vRs;
            for (int x = 0; x < w; x++) {
                int yv = yBuf.get(yRow + x * yPs) & 0xFF;
                int uv = uBuf.get(uRow + (x / 2) * uPs) & 0xFF;
                int vv = vBuf.get(vRow + (x / 2) * vPs) & 0xFF;
                int r = (int) (yv + 1.370705f * (vv - 128));
                int g = (int) (yv - 0.337633f * (uv - 128) - 0.698001f * (vv - 128));
                int b = (int) (yv + 1.732446f * (uv - 128));
                px[y * w + x] = Color.rgb(clamp(r), clamp(g), clamp(b));
            }
        }
        Bitmap bmp = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888);
        if (rot == 0) return bmp;
        Matrix m = new Matrix();
        m.postRotate(rot); // clockwise, same direction as preview/video hint
        Bitmap rotated = Bitmap.createBitmap(bmp, 0, 0, w, h, m, true);
        bmp.recycle();
        return rotated;
    }

    // ---------------- Records viewer ----------------

    private void buildRecordsPanels(FrameLayout root) {
        recordsPanel = new FrameLayout(this);
        recordsPanel.setBackgroundColor(Color.rgb(18, 18, 18));
        recordsPanel.setVisibility(View.GONE);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        recordsTitle = new TextView(this);
        recordsTitle.setTextColor(Color.WHITE);
        recordsTitle.setTextSize(20f);
        recordsTitle.setPadding(32, 40, 32, 16);
        recordsTitle.setText("Записи Filo Vision");
        col.addView(recordsTitle);
        recordsList = new ListView(this);
        col.addView(recordsList, new LinearLayout.LayoutParams(-1, 0, 1f));
        Button closeBtn = new Button(this);
        closeBtn.setText("✕ Закрыть, вернуться к камере");
        closeBtn.setTextSize(18f);
        closeBtn.setOnClickListener(v -> closeRecords());
        col.addView(closeBtn);
        recordsPanel.addView(col, new FrameLayout.LayoutParams(-1, -1));
        root.addView(recordsPanel, new FrameLayout.LayoutParams(-1, -1));
        recordsList.setOnItemClickListener((parent, view, pos, id) -> {
            if (pos >= 0 && pos < mediaItems.size()) playItem(mediaItems.get(pos));
        });

        playerPanel = new FrameLayout(this);
        playerPanel.setBackgroundColor(Color.BLACK);
        playerPanel.setVisibility(View.GONE);
        videoView = new VideoView(this);
        FrameLayout.LayoutParams vvlp = new FrameLayout.LayoutParams(-1, -2);
        vvlp.gravity = Gravity.CENTER;
        playerPanel.addView(videoView, vvlp);
        photoView = new ImageView(this);
        photoView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        playerPanel.addView(photoView, new FrameLayout.LayoutParams(-1, -1));
        Button backBtn = new Button(this);
        backBtn.setText("← Назад к записям");
        backBtn.setTextSize(18f);
        backBtn.setOnClickListener(v -> closePlayer());
        FrameLayout.LayoutParams bblp = new FrameLayout.LayoutParams(-2, -2);
        bblp.gravity = Gravity.TOP | Gravity.START;
        bblp.setMargins(16, 48, 16, 16);
        playerPanel.addView(backBtn, bblp);
        root.addView(playerPanel, new FrameLayout.LayoutParams(-1, -1));
    }

    private void openRecords() {
        recordsPanel.setVisibility(View.VISIBLE);
        recordsTitle.setText("Записи Filo Vision — загружаю…");
        // Camera/recording keep running behind the panel (same activity, no
        // onPause); the segment being recorded now appears after it closes.
        new Thread(() -> {
            List<MediaItem> items = loadMediaItems();
            runOnUiThread(() -> {
                mediaItems.clear();
                mediaItems.addAll(items);
                String t = "Записи Filo Vision: " + items.size()
                        + " (новые сверху, тап — смотреть)";
                if (recording) t += "\nИдёт запись: текущий кусок появится после остановки.";
                if (items.isEmpty())
                    t += "\nПока пусто: нажмите «Запись» или «Фото».";
                recordsTitle.setText(t);
                recordsList.setAdapter(new ArrayAdapter<MediaItem>(this, 0, mediaItems) {
                    @Override public View getView(int pos, View convertView, ViewGroup parent) {
                        LinearLayout row = new LinearLayout(MainActivity.this);
                        row.setOrientation(LinearLayout.HORIZONTAL);
                        row.setGravity(Gravity.CENTER_VERTICAL);
                        row.setPadding(24, 18, 16, 18);
                        TextView tv = new TextView(MainActivity.this);
                        tv.setTextColor(Color.WHITE);
                        tv.setTextSize(16f);
                        tv.setText(describeItem(getItem(pos)));
                        row.addView(tv, new LinearLayout.LayoutParams(0, -2, 1f));
                        Button del = new Button(MainActivity.this);
                        del.setText("Удалить");
                        final MediaItem item = getItem(pos);
                        del.setOnClickListener(v -> confirmDelete(item));
                        row.addView(del);
                        return row;
                    }
                });
            });
        }).start();
    }

    private String describeItem(MediaItem it) {
        String date = new SimpleDateFormat("dd.MM.yyyy HH:mm:ss", Locale.US)
                .format(new Date(it.dateMs));
        String size = it.size >= 1024 * 1024
                ? String.format(Locale.US, "%.1f МБ", it.size / 1048576.0)
                : Math.max(1, it.size / 1024) + " КБ";
        if (it.isVideo) {
            long sec = it.durationMs / 1000;
            return "🎬 " + it.name + (it.alarm ? "  ⚠ ALARM" : "")
                    + "\n" + date + " · " + String.format(Locale.US, "%d:%02d", sec / 60, sec % 60)
                    + " · " + size;
        }
        return "📷 " + it.name + "\n" + date + " · фото · " + size;
    }

    /**
     * Own files only. On Android 10+ an app can query/play/delete media it
     * created itself through MediaStore WITHOUT READ_MEDIA_* permissions;
     * the RELATIVE_PATH + name filter keeps the list to FiloVision files.
     */
    private List<MediaItem> loadMediaItems() {
        List<MediaItem> out = new ArrayList<>();
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                queryMediaStore(out, true);
                queryMediaStore(out, false);
            } else {
                scanFallbackDir(out, Environment.DIRECTORY_MOVIES, true);
                scanFallbackDir(out, Environment.DIRECTORY_PICTURES, false);
            }
        } catch (Exception e) {
            Log.e(TAG, "load records failed", e);
        }
        Collections.sort(out, (a, b) -> Long.compare(b.dateMs, a.dateMs));
        return out;
    }

    private void queryMediaStore(List<MediaItem> out, boolean video) {
        Uri collection = video
                ? MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
                : MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY);
        String[] proj = video
                ? new String[]{MediaStore.Video.Media._ID, MediaStore.Video.Media.DISPLAY_NAME,
                        MediaStore.Video.Media.DATE_ADDED, MediaStore.Video.Media.SIZE,
                        MediaStore.Video.Media.DURATION}
                : new String[]{MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME,
                        MediaStore.Images.Media.DATE_ADDED, MediaStore.Images.Media.SIZE};
        String sel = MediaStore.MediaColumns.RELATIVE_PATH + " LIKE ? AND "
                + MediaStore.MediaColumns.DISPLAY_NAME + " LIKE ? AND "
                + MediaStore.MediaColumns.IS_PENDING + "=0";
        String[] args = {"%FiloVision%", "FiloVision_%"};
        Cursor c = getContentResolver().query(collection, proj, sel, args,
                MediaStore.MediaColumns.DATE_ADDED + " DESC");
        if (c == null) return;
        while (c.moveToNext()) {
            MediaItem it = new MediaItem();
            it.uri = Uri.withAppendedPath(collection, String.valueOf(c.getLong(0)));
            it.name = c.getString(1);
            it.dateMs = c.getLong(2) * 1000L;
            it.size = c.getLong(3);
            it.durationMs = video ? c.getLong(4) : 0;
            it.isVideo = video;
            it.alarm = it.name != null && it.name.contains("_ALARM");
            out.add(it);
        }
        c.close();
    }

    private void scanFallbackDir(List<MediaItem> out, String type, boolean video) {
        File dir = new File(getExternalFilesDir(type), "FiloVision");
        File[] files = dir.listFiles((d, n) -> n.startsWith("FiloVision_"));
        if (files == null) return;
        for (File f : files) {
            MediaItem it = new MediaItem();
            it.file = f;
            it.uri = Uri.fromFile(f);
            it.name = f.getName();
            it.dateMs = f.lastModified();
            it.size = f.length();
            it.isVideo = video;
            it.alarm = it.name.contains("_ALARM");
            if (video) {
                android.media.MediaMetadataRetriever mmr = new android.media.MediaMetadataRetriever();
                try {
                    mmr.setDataSource(f.getAbsolutePath());
                    String d = mmr.extractMetadata(
                            android.media.MediaMetadataRetriever.METADATA_KEY_DURATION);
                    it.durationMs = d != null ? Long.parseLong(d) : 0;
                } catch (Exception ignored) {
                } finally {
                    try { mmr.release(); } catch (Exception ignored) {}
                }
            }
            out.add(it);
        }
    }

    private void playItem(MediaItem it) {
        playerPanel.setVisibility(View.VISIBLE);
        if (it.isVideo) {
            photoView.setVisibility(View.GONE);
            videoView.setVisibility(View.VISIBLE);
            MediaController mc = new MediaController(this);
            mc.setAnchorView(videoView);
            videoView.setMediaController(mc);
            videoView.setVideoURI(it.uri);
            videoView.setOnPreparedListener(mp -> { videoView.start(); mc.show(3000); });
            videoView.setOnErrorListener((mp, what, extra) -> {
                setNote("не удалось проиграть " + it.name);
                closePlayer();
                return true;
            });
        } else {
            videoView.setVisibility(View.GONE);
            photoView.setVisibility(View.VISIBLE);
            photoView.setImageURI(it.uri);
        }
    }

    private void closePlayer() {
        try { videoView.stopPlayback(); } catch (Exception ignored) {}
        photoView.setImageDrawable(null);
        playerPanel.setVisibility(View.GONE);
    }

    private void closeRecords() {
        closePlayer();
        recordsPanel.setVisibility(View.GONE);
    }

    private void confirmDelete(final MediaItem it) {
        new AlertDialog.Builder(this)
                .setTitle("Удалить запись?")
                .setMessage(it.name + "\nФайл будет удалён навсегда.")
                .setPositiveButton("Удалить", (d, w) -> new Thread(() -> {
                    boolean ok = false;
                    try {
                        if (it.file != null) ok = it.file.delete();
                        else ok = getContentResolver().delete(it.uri, null, null) > 0;
                    } catch (Exception e) {
                        Log.e(TAG, "delete failed", e);
                    }
                    final boolean okFinal = ok;
                    runOnUiThread(() -> {
                        setNote(okFinal ? "удалено: " + it.name
                                : "не удалось удалить " + it.name);
                        openRecords(); // refresh list
                    });
                }).start())
                .setNegativeButton("Отмена", null)
                .show();
    }

    @Override public void onBackPressed() {
        if (playerPanel != null && playerPanel.getVisibility() == View.VISIBLE) closePlayer();
        else if (recordsPanel != null && recordsPanel.getVisibility() == View.VISIBLE) closeRecords();
        else super.onBackPressed();
    }

    private void closeCamera() {
        try { if (session != null) { session.close(); session = null; } } catch (Exception ignored) {}
        try { if (camera != null) { camera.close(); camera = null; } } catch (Exception ignored) {}
        try { if (imageReader != null) { imageReader.close(); imageReader = null; } } catch (Exception ignored) {}
    }

    private void onFrame(ImageReader reader) {
        // Belt and braces: if the display flipped without onConfigurationChanged
        // reaching us first, fix the transform on the UI thread.
        if (displayDegrees() != lastDispDeg) {
            runOnUiThread(() -> {
                updateDisplayRotation();
                configureTransform(textureView.getWidth(), textureView.getHeight());
            });
        }
        Image image = null;
        try {
            image = reader.acquireLatestImage();
            if (image == null) return;
            if (photoRequested) {
                photoRequested = false;
                savePhotoFromFrame(image); // bg thread; recording surface unaffected
                return;
            }
            long now = System.currentTimeMillis();
            if (interpreter == null || inferBusy || now - lastInferStart < INFER_INTERVAL_MS) return;
            inferBusy = true;
            lastInferStart = now;
            try {
                runInference(image, now);
            } finally {
                inferBusy = false;
            }
        } catch (Exception e) {
            Log.e(TAG, "frame failed", e);
        } finally {
            if (image != null) image.close();
        }
    }

    private void runInference(Image image, long startMs) {
        int w = image.getWidth(), h = image.getHeight();
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer input = ByteBuffer.allocateDirect(INPUT * INPUT * 3).order(ByteOrder.nativeOrder());
        // Sample YUV directly down to 300x300 (stretch, full field of view),
        // rotating coordinates so the model sees an upright image.
        int rot = effectiveRotation(); // snapshot: flip/rotation may change mid-frame
        for (int y = 0; y < INPUT; y++) {
            for (int x = 0; x < INPUT; x++) {
                float u = (x + 0.5f) / INPUT, v = (y + 0.5f) / INPUT;
                float su, sv;
                switch (rot) {
                    case 90:  su = v;     sv = 1f - u; break;
                    case 180: su = 1f - u; sv = 1f - v; break;
                    case 270: su = 1f - v; sv = u;     break;
                    default:  su = u;     sv = v;     break;
                }
                int px = Math.min(w - 1, Math.max(0, (int) (su * w)));
                int py = Math.min(h - 1, Math.max(0, (int) (sv * h)));
                int yv = planeAt(planes[0], px, py);
                int uv = planeAt(planes[1], px / 2, py / 2);
                int vv = planeAt(planes[2], px / 2, py / 2);
                int r = (int) (yv + 1.370705f * (vv - 128));
                int g = (int) (yv - 0.337633f * (uv - 128) - 0.698001f * (vv - 128));
                int b = (int) (yv + 1.732446f * (uv - 128));
                input.put((byte) clamp(r)); input.put((byte) clamp(g)); input.put((byte) clamp(b));
            }
        }
        input.rewind();
        float[][][] locations = new float[1][10][4];
        float[][] classes = new float[1][10];
        float[][] scores = new float[1][10];
        float[] num = new float[1];
        Map<Integer, Object> outputs = new HashMap<>();
        outputs.put(0, locations); outputs.put(1, classes); outputs.put(2, scores); outputs.put(3, num);
        interpreter.runForMultipleInputsOutputs(new Object[]{input}, outputs);

        List<Detection> dets = new ArrayList<>();
        boolean danger = false;
        int count = Math.min(10, (int) num[0]);
        for (int i = 0; i < count; i++) {
            if (scores[0][i] < SCORE_MIN) continue;
            int cls = (int) classes[0][i];
            String en = (cls >= 0 && cls < labels.size()) ? labels.get(cls) : "???";
            String labelRu = ru.get(en);
            if (labelRu == null) continue; // only road classes + person
            Detection d = new Detection();
            d.top = clamp01(locations[0][i][0]); d.left = clamp01(locations[0][i][1]);
            d.bottom = clamp01(locations[0][i][2]); d.right = clamp01(locations[0][i][3]);
            d.score = scores[0][i]; d.label = labelRu;
            d.vehicleOrPerson = !(en.equals("traffic light") || en.equals("stop sign"));
            dets.add(d);
            float cx = (d.left + d.right) / 2f;
            if (d.vehicleOrPerson && (d.bottom - d.top) > 0.45f && cx > 0.25f && cx < 0.75f) danger = true;
        }

        long elapsed = System.currentTimeMillis() - startMs;
        double instFps = elapsed > 0 ? 1000.0 / Math.max(elapsed, INFER_INTERVAL_MS) : 0;
        fpsEma = fpsEma == 0 ? instFps : fpsEma * 0.7 + instFps * 0.3;

        final boolean dangerFinal = danger;
        if (danger && recording) segmentAlarm = true; // mark segment, keep it in cleanup
        final int detCount = dets.size();
        overlay.dets = dets;
        runOnUiThread(() -> {
            overlay.invalidate();
            bannerView.setVisibility(dangerFinal ? View.VISIBLE : View.GONE);
            String s = String.format(Locale.US,
                    "Filo Vision 0.6.1 — объектов: %d, нейросеть %.1f кадр/с, запись: %s",
                    detCount, fpsEma, recording ? "идёт" : "нет");
            if (statusNote != null && System.currentTimeMillis() < statusNoteUntil)
                s += " | " + statusNote;
            String diag = "\n" + diagString();
            SpannableString full = new SpannableString(s + diag);
            full.setSpan(new RelativeSizeSpan(0.7f), s.length(), full.length(),
                    Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            statusView.setText(full);
        });

        if (danger && startMs - lastWarnAt > WARN_COOLDOWN_MS) {
            lastWarnAt = startMs;
            Vibrator vib = (Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
            if (vib != null) vib.vibrate(VibrationEffect.createOneShot(300, VibrationEffect.DEFAULT_AMPLITUDE));
            if (soundOn && tone != null) tone.startTone(ToneGenerator.TONE_PROP_BEEP, 250);
        }
    }

    private int planeAt(Image.Plane plane, int x, int y) {
        ByteBuffer buf = plane.getBuffer();
        int idx = y * plane.getRowStride() + x * plane.getPixelStride();
        if (idx < 0 || idx >= buf.capacity()) return 128;
        return buf.get(idx) & 0xFF;
    }

    private int clamp(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
    private float clamp01(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

    @Override protected void onDestroy() {
        if (tone != null) tone.release();
        if (interpreter != null) interpreter.close();
        super.onDestroy();
    }
}
