import { useCallback, useEffect, useRef, useState } from "react";
import {
  FilesetResolver,
  HandLandmarker,
  type NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import {
  ArrowUpRight,
  Camera,
  CameraOff,
  Check,
  CircleHelp,
  Cpu,
  Hand,
  LoaderCircle,
  Orbit,
  Play,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";

const VISION_VERSION = "1.4.0";
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}/wasm`;
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

type Point = { x: number; y: number };

function averageLandmarks(landmarks: NormalizedLandmark[]): Point {
  const palmPoints = [0, 5, 9, 13, 17].map((index) => landmarks[index]);
  return palmPoints.reduce(
    (center, point) => ({ x: center.x + point.x / 5, y: center.y + point.y / 5 }),
    { x: 0, y: 0 },
  );
}

function landmarkDistance(a: NormalizedLandmark, b: NormalizedLandmark, width: number, height: number) {
  return Math.hypot((a.x - b.x) * width, (a.y - b.y) * height);
}

function drawOrb(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  radius: number,
  time: number,
  charge: number,
) {
  const pulse = 1 + Math.sin(time * 0.008) * 0.045;
  const r = radius * pulse;

  context.save();
  context.translate(x, y);
  context.globalCompositeOperation = "lighter";

  const aura = context.createRadialGradient(0, 0, r * 0.08, 0, 0, r * 1.8);
  aura.addColorStop(0, `rgba(205, 250, 255, ${0.58 * charge})`);
  aura.addColorStop(0.22, `rgba(35, 184, 255, ${0.34 * charge})`);
  aura.addColorStop(0.62, `rgba(20, 108, 255, ${0.11 * charge})`);
  aura.addColorStop(1, "rgba(14, 105, 255, 0)");
  context.fillStyle = aura;
  context.beginPath();
  context.arc(0, 0, r * 1.8, 0, Math.PI * 2);
  context.fill();

  for (let ring = 0; ring < 3; ring += 1) {
    context.save();
    context.rotate(time * (ring % 2 === 0 ? 0.001 : -0.0014) + ring * 1.9);
    context.beginPath();
    context.setLineDash([r * (0.46 + ring * 0.08), r * 0.22]);
    context.lineDashOffset = -time * (0.08 + ring * 0.025);
    context.ellipse(0, 0, r * (1.02 + ring * 0.14), r * (0.48 + ring * 0.12), ring * 0.52, 0.15, Math.PI * 1.94);
    context.strokeStyle = `rgba(${ring === 0 ? "218, 251, 255" : "74, 191, 255"}, ${0.9 - ring * 0.17})`;
    context.lineWidth = Math.max(1.5, r * (0.047 - ring * 0.007));
    context.shadowBlur = r * 0.34;
    context.shadowColor = "#24baff";
    context.stroke();
    context.restore();
  }

  const sphere = context.createRadialGradient(-r * 0.28, -r * 0.33, r * 0.02, 0, 0, r);
  sphere.addColorStop(0, "#ffffff");
  sphere.addColorStop(0.15, "#d6fbff");
  sphere.addColorStop(0.34, "#71dcff");
  sphere.addColorStop(0.62, "#1595ff");
  sphere.addColorStop(0.88, "#1251dc");
  sphere.addColorStop(1, "rgba(10, 38, 118, 0.08)");
  context.beginPath();
  context.arc(0, 0, r * 0.72, 0, Math.PI * 2);
  context.fillStyle = sphere;
  context.shadowBlur = r * 0.72;
  context.shadowColor = "#239dff";
  context.fill();

  context.save();
  context.rotate(-time * 0.002);
  context.beginPath();
  context.arc(0, 0, r * 0.51, -0.7, Math.PI * 1.22);
  context.strokeStyle = `rgba(242, 255, 255, ${0.7 * charge})`;
  context.lineWidth = Math.max(1, r * 0.035);
  context.stroke();
  context.restore();

  for (let i = 0; i < 8; i += 1) {
    const angle = (Math.PI * 2 * i) / 8 + time * (i % 2 ? 0.0012 : -0.001);
    const orbit = r * (1.18 + ((i % 3) * 0.13));
    const sparkleX = Math.cos(angle) * orbit;
    const sparkleY = Math.sin(angle) * orbit * 0.65;
    const sparkleRadius = Math.max(1.5, r * (i % 3 === 0 ? 0.055 : 0.028));
    context.beginPath();
    context.arc(sparkleX, sparkleY, sparkleRadius, 0, Math.PI * 2);
    context.fillStyle = i % 2 ? "#91eaff" : "#ffffff";
    context.fill();
  }

  context.restore();
}

function getFriendlyError(error: unknown) {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Akses kamera ditolak. Izinkan kamera dari ikon di address bar, lalu coba lagi.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "Kamera tidak ditemukan. Sambungkan webcam atau pilih perangkat kamera yang tersedia.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu lalu coba lagi.";
  }
  return error instanceof Error
    ? `Belum bisa memulai kamera: ${error.message}`
    : "Belum bisa memulai kamera. Periksa koneksi internet dan izin kamera, lalu coba lagi.";
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const animationRef = useRef<number>(0);
  const runningRef = useRef(false);
  const previewRef = useRef(false);
  const gestureStartedRef = useRef<number | null>(null);
  const previousHandCountRef = useRef(-1);
  const previousGestureRef = useRef(false);
  const previousChargeRef = useRef(-1);
  const lastLandmarksRef = useRef<NormalizedLandmark[][]>([]);

  const [isStarting, setIsStarting] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [previewEffect, setPreviewEffect] = useState(false);
  const [handCount, setHandCount] = useState(0);
  const [gestureActive, setGestureActive] = useState(false);
  const [charge, setCharge] = useState(0);
  const [fps, setFps] = useState(0);
  const [message, setMessage] = useState("Siap membentuk chakra");
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    previewRef.current = previewEffect;
  }, [previewEffect]);

  const stopCamera = useCallback(() => {
    runningRef.current = false;
    cancelAnimationFrame(animationRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;

    if (videoRef.current) videoRef.current.srcObject = null;
    gestureStartedRef.current = null;
    previousHandCountRef.current = -1;
    previousGestureRef.current = false;
    previousChargeRef.current = -1;
    lastLandmarksRef.current = [];
    setIsRunning(false);
    setIsStarting(false);
    setHandCount(0);
    setGestureActive(false);
    setCharge(0);
    setFps(0);
    setMessage("Siap membentuk chakra");
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const startCamera = useCallback(async () => {
    setErrorMessage("");
    setIsStarting(true);
    setMessage("Meminta akses kamera...");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Browser ini tidak mendukung akses kamera. Buka aplikasi lewat localhost di Chrome, Edge, atau Firefox.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) throw new Error("Elemen preview kamera tidak tersedia.");
      video.srcObject = stream;
      await video.play();

      setMessage("Memuat model pelacak tangan...");
      const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      let landmarker: HandLandmarker;

      try {
        landmarker = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch {
        landmarker = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      }

      landmarkerRef.current = landmarker;
      runningRef.current = true;
      setIsStarting(false);
      setIsRunning(true);
      setMessage("Tunjukkan kedua tangan ke kamera");

      let previousInference = -1;
      let frames = 0;
      let fpsStartedAt = performance.now();
      let lastUiUpdate = 0;

      const drawFrame = (now: number) => {
        if (!runningRef.current || !videoRef.current || !canvasRef.current || !landmarkerRef.current) return;
        const currentVideo = videoRef.current;
        const canvas = canvasRef.current;
        const context = canvas.getContext("2d");
        if (!context) return;

        const bounds = canvas.getBoundingClientRect();
        const width = bounds.width;
        const height = bounds.height;
        const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
        const targetWidth = Math.max(1, Math.round(width * pixelRatio));
        const targetHeight = Math.max(1, Math.round(height * pixelRatio));
        if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
          canvas.width = targetWidth;
          canvas.height = targetHeight;
        }

        context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
        context.clearRect(0, 0, width, height);

        const videoWidth = currentVideo.videoWidth;
        const videoHeight = currentVideo.videoHeight;
        if (videoWidth > 0 && videoHeight > 0 && now - previousInference >= 30) {
          const result = landmarkerRef.current.detectForVideo(currentVideo, now);
          lastLandmarksRef.current = result.landmarks;
          previousInference = now;
        }

        const sourceHands = lastLandmarksRef.current;
        const scale = videoWidth > 0 && videoHeight > 0
          ? Math.max(width / videoWidth, height / videoHeight)
          : 1;
        const offsetX = (width - videoWidth * scale) / 2;
        const offsetY = (height - videoHeight * scale) / 2;
        const mapPoint = (point: Point): Point => ({
          x: width - (offsetX + point.x * videoWidth * scale),
          y: offsetY + point.y * videoHeight * scale,
        });

        for (const hand of sourceHands) {
          context.save();
          context.lineCap = "round";
          context.lineJoin = "round";
          context.strokeStyle = "rgba(108, 222, 255, 0.8)";
          context.lineWidth = 1.7;
          context.shadowBlur = 10;
          context.shadowColor = "rgba(32, 173, 255, 0.7)";
          for (const [from, to] of HAND_CONNECTIONS) {
            const a = mapPoint(hand[from]);
            const b = mapPoint(hand[to]);
            context.beginPath();
            context.moveTo(a.x, a.y);
            context.lineTo(b.x, b.y);
            context.stroke();
          }
          context.shadowBlur = 8;
          for (const [index, point] of hand.entries()) {
            const mapped = mapPoint(point);
            context.beginPath();
            context.arc(mapped.x, mapped.y, index % 4 === 0 ? 3 : 1.8, 0, Math.PI * 2);
            context.fillStyle = index % 4 === 0 ? "#f3fdff" : "#6bdcff";
            context.fill();
          }
          context.restore();
        }

        let center: Point | null = null;
        let orbRadius = 56;
        let progress = 0;
        let forming = false;
        if (sourceHands.length >= 2 && videoWidth > 0 && videoHeight > 0) {
          const first = sourceHands[0];
          const second = sourceHands[1];
          const firstCenter = averageLandmarks(first);
          const secondCenter = averageLandmarks(second);
          const palmDistance = Math.hypot(
            (firstCenter.x - secondCenter.x) * videoWidth,
            (firstCenter.y - secondCenter.y) * videoHeight,
          );
          const firstPalmWidth = landmarkDistance(first[5], first[17], videoWidth, videoHeight);
          const secondPalmWidth = landmarkDistance(second[5], second[17], videoWidth, videoHeight);
          const averagePalmWidth = (firstPalmWidth + secondPalmWidth) / 2;
          const distanceInFrame = palmDistance * scale;
          const isCupping = palmDistance > averagePalmWidth * 0.42
            && palmDistance < averagePalmWidth * 2.55
            && distanceInFrame < width * 0.7;

          forming = isCupping;
          if (isCupping) {
            gestureStartedRef.current ??= now;
            progress = Math.min(1, (now - gestureStartedRef.current) / 900);
            center = mapPoint({
              x: (firstCenter.x + secondCenter.x) / 2,
              y: (firstCenter.y + secondCenter.y) / 2,
            });
            orbRadius = Math.max(31, Math.min(92, averagePalmWidth * scale * 0.58));
          } else {
            gestureStartedRef.current = null;
          }
        } else {
          gestureStartedRef.current = null;
        }

        const isActive = forming && progress >= 1;
        if (previousGestureRef.current !== isActive) {
          previousGestureRef.current = isActive;
          setGestureActive(isActive);
        }

        if (previewRef.current && (!forming || sourceHands.length < 2)) {
          center = { x: width * 0.5, y: height * 0.52 };
          orbRadius = Math.min(84, Math.max(48, height * 0.16));
          progress = 1;
        }

        if (center && (forming || previewRef.current)) {
          drawOrb(context, center.x, center.y, orbRadius, now, Math.max(0.16, progress));
        }

        if (now - lastUiUpdate > 120) {
          const count = sourceHands.length;
          if (previousHandCountRef.current !== count) {
            previousHandCountRef.current = count;
            setHandCount(count);
            setMessage(count === 0 ? "Tunjukkan kedua tangan ke kamera" : count === 1 ? "Satu tangan terbaca, tampilkan tangan satunya" : forming ? progress >= 1 ? "Rasengan aktif, tahan posenya" : "Tahan posisi, chakra sedang terkumpul" : "Dekatkan telapak seperti menyangga bola");
          } else if (count >= 2) {
            const nextMessage = forming
              ? progress >= 1 ? "Rasengan aktif, tahan posenya" : "Tahan posisi, chakra sedang terkumpul"
              : "Dekatkan telapak seperti menyangga bola";
            if (message !== nextMessage) setMessage(nextMessage);
          }

          const nextCharge = Math.round(progress * 100);
          if (previousChargeRef.current !== nextCharge) {
            previousChargeRef.current = nextCharge;
            setCharge(nextCharge);
          }
          lastUiUpdate = now;
        }

        frames += 1;
        if (now - fpsStartedAt >= 1000) {
          setFps(Math.round((frames * 1000) / (now - fpsStartedAt)));
          frames = 0;
          fpsStartedAt = now;
        }
        animationRef.current = requestAnimationFrame(drawFrame);
      };

      animationRef.current = requestAnimationFrame(drawFrame);
    } catch (error) {
      stopCamera();
      setErrorMessage(getFriendlyError(error));
      setMessage("Ada yang perlu dicek");
    } finally {
      setIsStarting(false);
    }
  }, [stopCamera]);

  const toggleCamera = () => {
    if (isRunning) {
      stopCamera();
      return;
    }
    void startCamera();
  };

  const statusLabel = isStarting
    ? "MENYIAPKAN KAMERA"
    : gestureActive
      ? "RASENGAN AKTIF"
      : isRunning
        ? handCount >= 2
          ? charge > 0
            ? "CHAKRA TERKUMPUL"
            : "TANGAN TERDETEKSI"
          : "MENCARI TANGAN"
        : "SIAP DICOBA";

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" aria-hidden="true" />
      <div className="ambient ambient-two" aria-hidden="true" />

      <header className="topbar">
        <a className="brand" href="#top" aria-label="Chakra Lab, beranda">
          <span className="brand-mark"><Orbit size={19} strokeWidth={1.8} /></span>
          <span className="brand-name">CHAKRA<span>LAB</span></span>
        </a>

        <div className="topbar-center"><span className="topbar-pulse" /> CAMERA EXPERIMENT <span className="topbar-divider">/</span> ON-DEVICE AI</div>

        <a className="repo-link" href="https://github.com/rizalmachine/fofunproject" target="_blank" rel="noreferrer">
          SOURCE REPO <ArrowUpRight size={14} />
        </a>
      </header>

      <main id="top" className="main-layout">
        <section className="intro-column" aria-labelledby="page-title">
          <div className="eyebrow"><span className="eyebrow-line" /> REALTIME CHAKRA TRACKING <span className="eyebrow-index">01 / 01</span></div>

          <h1 id="page-title">Fokus.<br /><span>Bentuk.</span><br />Lepaskan.</h1>
          <p className="intro-copy">Dekatkan kedua tangan, kumpulkan chakra, lalu lihat Rasengan terbentuk langsung dari kamera.</p>

          <div className="primary-actions">
            <button className={`primary-button ${isRunning ? "is-live" : ""}`} onClick={toggleCamera} disabled={isStarting}>
              {isStarting ? <LoaderCircle className="spin" size={17} /> : isRunning ? <CameraOff size={17} /> : <Camera size={17} />}
              <span>{isStarting ? "Menyiapkan kamera..." : isRunning ? "Matikan kamera" : "Nyalakan kamera"}</span>
              {!isStarting && !isRunning && <span className="button-arrow">↗</span>}
            </button>
            <span className="camera-hint"><ShieldCheck size={13} /> Diproses lokal di browser</span>
          </div>

          {errorMessage && <div className="error-box" role="alert"><CircleHelp size={16} /><span>{errorMessage}</span></div>}

          <div className="gesture-card">
            <div className="card-topline">
              <span>GESTURE SIGNATURE</span>
              <span className="step-count">2 LANGKAH</span>
            </div>
            <div className="guide-row">
              <div className="guide-number">01</div>
              <div className="guide-icon"><Hand size={18} /></div>
              <div className="guide-text"><strong>Angkat kedua tangan</strong><span>Pastikan tangan terlihat utuh di kamera.</span></div>
              <Check className="guide-check" size={15} />
            </div>
            <div className="guide-row">
              <div className="guide-number">02</div>
              <div className="guide-icon"><Sparkles size={17} /></div>
              <div className="guide-text"><strong>Rapatkan dan tahan</strong><span>Posisikan telapak seperti menyangga bola.</span></div>
              <span className="hold-pill">0.9s</span>
            </div>
            <div className="charge-track"><div className="charge-fill" style={{ width: `${charge}%` }} /></div>
          </div>

          <div className="privacy-note"><ShieldCheck size={15} /><p><strong>Privasi aman.</strong> Video tidak diunggah. Model AI bekerja di perangkatmu.</p></div>
        </section>

        <section className="preview-column" aria-label="Preview kamera dan efek Rasengan">
          <div className="preview-heading">
            <div><span className="section-kicker">LIVE VIEWPORT</span><h2>Camera preview</h2></div>
            <div className={`status-badge ${gestureActive ? "status-active" : isRunning ? "status-live" : ""}`}>
              <span className="status-dot" /> {statusLabel}
            </div>
          </div>

          <div className={`camera-card ${isRunning ? "camera-running" : ""}`}>
            <div className="camera-stage">
              <video ref={videoRef} className={`camera-video ${isRunning || isStarting ? "visible" : ""}`} autoPlay muted playsInline />
              <canvas ref={canvasRef} className="tracking-canvas" aria-hidden="true" />

              {!isRunning && !isStarting && (
                <div className="stage-placeholder">
                  <div className="stage-grid" aria-hidden="true" />
                  <div className={`placeholder-orb ${previewEffect ? "orb-enabled" : ""}`} aria-hidden="true"><span /><i /><b /></div>
                  <div className="placeholder-copy"><span className="placeholder-overline">SIAP UNTUK DIMULAI</span><strong>Energi menunggu<br />di telapak tanganmu.</strong><span>Aktifkan kamera untuk memulai.</span></div>
                  <div className="placeholder-coordinate coordinate-top">35° 40′ 18″ N</div>
                  <div className="placeholder-coordinate coordinate-bottom">139° 45′ 51″ E</div>
                </div>
              )}

              {isStarting && <div className="loading-screen"><span className="loading-orb"><LoaderCircle className="spin" size={28} /></span><strong>{message}</strong><span>Model pelacak tangan sedang disiapkan</span></div>}

              <div className="stage-corners" aria-hidden="true"><i /><i /><i /><i /></div>
              <div className="stage-topline">
                <div className="stage-chip"><span className={`record-dot ${isRunning ? "recording" : ""}`} /> {isRunning ? "LIVE INPUT" : "STANDBY"}</div>
                <div className="stage-chip stage-chip-muted"><Cpu size={12} /> {isRunning ? `${fps || 0} FPS` : "HAND LANDMARKER"}</div>
              </div>

              <div className="stage-bottomline">
                <div className="stage-message"><span className="stage-message-icon">{gestureActive ? <Zap size={14} /> : <Hand size={14} />}</span><span>{message}</span></div>
                <button className={`preview-toggle ${previewEffect ? "preview-on" : ""}`} onClick={() => setPreviewEffect((value) => !value)} aria-pressed={previewEffect}>
                  <Play size={12} fill="currentColor" /> {previewEffect ? "MATIKAN DEMO" : "DEMO EFEK"}
                </button>
              </div>
            </div>

            <div className="camera-footer">
              <div className="metric"><span>HANDS IN FRAME</span><strong>{isRunning ? `${handCount} / 2` : "-- / 2"}</strong></div>
              <div className="metric"><span>GESTURE</span><strong className={gestureActive ? "metric-active" : ""}>{gestureActive ? "RASENGAN" : charge > 0 ? `${charge}%` : "MENUNGGU"}</strong></div>
              <div className="metric metric-right"><span>PROCESSING</span><strong><span className="processing-dot" /> {isRunning ? "ON DEVICE" : "LOKAL"}</strong></div>
            </div>
          </div>

          <div className="preview-caption"><div><span className="caption-bar" />{isRunning ? "Pelacakan tangan aktif" : "Pratinjau kamera"}</div><span>1280 × 720 <i /> LOCAL INFERENCE</span></div>
        </section>
      </main>

      <footer className="footer">
        <div>BUILT FOR THE MOMENT <span className="footer-star">✳</span> POWERED BY MEDIAPIPE</div>
        <div><span className="footer-privacy"><ShieldCheck size={12} /> CAMERA STAYS ON YOUR DEVICE</span><span className="footer-version">v1.0.0</span></div>
      </footer>
    </div>
  );
}
