import { useCallback, useEffect, useRef, useState } from "react";
import {
  FilesetResolver,
  FaceDetector,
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
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";

const VISION_VERSION = "1.4.0";
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}/wasm`;
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const FACE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite";

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

type Point = { x: number; y: number };
type SequenceStage = "sign" | "rub";
type MotionSample = { time: number; angle: number; x: number; y: number };
type WindAudioRig = {
  context: AudioContext;
  noise: AudioBufferSourceNode;
  sweep: OscillatorNode;
  filter: BiquadFilterNode;
  windGain: GainNode;
  rumbleGain: GainNode;
};

function createWindAudioRig(): WindAudioRig | null {
  if (typeof window.AudioContext === "undefined") return null;

  try {
    const context = new AudioContext();
    const buffer = context.createBuffer(1, context.sampleRate * 3, context.sampleRate);
    const noiseSamples = buffer.getChannelData(0);
    for (let index = 0; index < noiseSamples.length; index += 1) {
      noiseSamples[index] = (Math.random() * 2 - 1) * 0.42;
    }

    const noise = context.createBufferSource();
    noise.buffer = buffer;
    noise.loop = true;

    const filter = context.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.value = 420;
    filter.Q.value = 0.7;
    const lowFilter = context.createBiquadFilter();
    lowFilter.type = "lowpass";
    lowFilter.frequency.value = 180;

    const windGain = context.createGain();
    windGain.gain.value = 0;
    const rumbleGain = context.createGain();
    rumbleGain.gain.value = 0;
    const sweep = context.createOscillator();
    sweep.frequency.value = 0.32;
    const sweepDepth = context.createGain();
    sweepDepth.gain.value = 320;

    noise.connect(filter);
    filter.connect(windGain);
    windGain.connect(context.destination);
    noise.connect(lowFilter);
    lowFilter.connect(rumbleGain);
    rumbleGain.connect(context.destination);
    sweep.connect(sweepDepth);
    sweepDepth.connect(filter.frequency);
    noise.start();
    sweep.start();

    return { context, noise, sweep, filter, windGain, rumbleGain };
  } catch {
    return null;
  }
}

function setWindAudioIntensity(rig: WindAudioRig | null, intensity: number) {
  if (!rig || rig.context.state === "closed") return;
  const level = Math.max(0, Math.min(1, intensity));
  const now = rig.context.currentTime;
  rig.windGain.gain.setTargetAtTime(level * 0.16, now, 0.18);
  rig.rumbleGain.gain.setTargetAtTime(level * 0.055, now, 0.22);
  rig.filter.frequency.setTargetAtTime(360 + level * 420, now, 0.28);
}

function closeWindAudioRig(rig: WindAudioRig) {
  setWindAudioIntensity(rig, 0);
  window.setTimeout(() => {
    try {
      rig.noise.stop();
      rig.sweep.stop();
    } catch {
      // The audio nodes may already be stopped if the browser closed the context.
    }
    void rig.context.close();
  }, 700);
}

function shoutRasengan() {
  if (!("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") return;
  try {
    const japaneseVoice = window.speechSynthesis.getVoices().find((voice) => voice.lang.toLowerCase().startsWith("ja"));
    const utterance = new SpeechSynthesisUtterance(japaneseVoice ? "螺旋丸！" : "Rasengan!");
    utterance.lang = japaneseVoice?.lang ?? "en-US";
    if (japaneseVoice) utterance.voice = japaneseVoice;
    utterance.pitch = 1.32;
    utterance.rate = 0.82;
    utterance.volume = 1;
    window.speechSynthesis.speak(utterance);
  } catch {
    // Keep the camera and orb animation running if speech synthesis is unavailable.
  }
}

function drawPalmLight(context: CanvasRenderingContext2D, x: number, y: number, radius: number, intensity: number) {
  const spill = context.createRadialGradient(x, y, 0, x, y, radius);
  spill.addColorStop(0, `rgba(201, 249, 255, ${0.28 * intensity})`);
  spill.addColorStop(0.32, `rgba(69, 201, 255, ${0.16 * intensity})`);
  spill.addColorStop(1, "rgba(29, 147, 255, 0)");
  context.save();
  context.globalCompositeOperation = "screen";
  context.fillStyle = spill;
  context.beginPath();
  context.arc(x, y, radius, 0, Math.PI * 2);
  context.fill();
  context.restore();
}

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

function pointToSegmentDistance(point: Point, start: Point, end: Point) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const lengthSquared = dx * dx + dy * dy;
  if (lengthSquared === 0) return Math.hypot(point.x - start.x, point.y - start.y);
  const projection = Math.max(0, Math.min(1, ((point.x - start.x) * dx + (point.y - start.y) * dy) / lengthSquared));
  return Math.hypot(point.x - (start.x + projection * dx), point.y - (start.y + projection * dy));
}

function segmentGap(a: Point, b: Point, c: Point, d: Point) {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const cdx = d.x - c.x;
  const cdy = d.y - c.y;
  const denominator = abx * cdy - aby * cdx;
  if (Math.abs(denominator) > 0.001) {
    const acx = c.x - a.x;
    const acy = c.y - a.y;
    const alongFirst = (acx * cdy - acy * cdx) / denominator;
    const alongSecond = (acx * aby - acy * abx) / denominator;
    if (alongFirst >= 0 && alongFirst <= 1 && alongSecond >= 0 && alongSecond <= 1) return 0;
  }
  return Math.min(
    pointToSegmentDistance(a, c, d),
    pointToSegmentDistance(b, c, d),
    pointToSegmentDistance(c, a, b),
    pointToSegmentDistance(d, a, b),
  );
}

function isCrossedFingerSign(hands: NormalizedLandmark[][], width: number, height: number) {
  if (hands.length < 2) return false;
  const indexSegments = hands.slice(0, 2).map((hand) => {
    const start = { x: hand[5].x * width, y: hand[5].y * height };
    const end = { x: hand[8].x * width, y: hand[8].y * height };
    return { start, end, dx: end.x - start.x, dy: end.y - start.y, length: Math.hypot(end.x - start.x, end.y - start.y) };
  });

  const [first, second] = indexSegments;
  if (!first || !second) return false;
  const firstVertical = Math.abs(first.dy) > Math.abs(first.dx) * 1.15 && first.dy < 0;
  const secondVertical = Math.abs(second.dy) > Math.abs(second.dx) * 1.15 && second.dy < 0;
  const firstHorizontal = Math.abs(first.dx) > Math.abs(first.dy) * 1.15;
  const secondHorizontal = Math.abs(second.dx) > Math.abs(second.dy) * 1.15;
  const crossedAxes = (firstVertical && secondHorizontal) || (secondVertical && firstHorizontal);
  if (!crossedAxes) return false;

  const gap = segmentGap(first.start, first.end, second.start, second.end);
  return gap <= Math.min(first.length, second.length) * 0.32;
}

function measureRubMotion(samples: MotionSample[]) {
  let sweep = 0;
  let travel = 0;
  for (let index = 1; index < samples.length; index += 1) {
    const previous = samples[index - 1];
    const current = samples[index];
    if (!previous || !current) continue;
    const angleDelta = Math.atan2(
      Math.sin(current.angle - previous.angle),
      Math.cos(current.angle - previous.angle),
    );
    sweep += Math.abs(angleDelta);
    travel += Math.hypot(current.x - previous.x, current.y - previous.y);
  }
  return { sweep, travel };
}

function drawOrb(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  radius: number,
  time: number,
  charge: number,
  windStrength: number,
) {
  const pulse = 1 + Math.sin(time * 0.008) * 0.045;
  const r = radius * pulse;
  const energy = Math.max(0.12, Math.min(1, charge));

  context.save();
  context.translate(x, y);
  context.globalCompositeOperation = "lighter";

  const aura = context.createRadialGradient(0, 0, r * 0.08, 0, 0, r * 2.05);
  aura.addColorStop(0, `rgba(219, 253, 255, ${0.64 * energy})`);
  aura.addColorStop(0.18, `rgba(80, 211, 255, ${0.44 * energy})`);
  aura.addColorStop(0.52, `rgba(24, 139, 255, ${0.2 * energy})`);
  aura.addColorStop(0.82, `rgba(17, 87, 255, ${0.06 * energy})`);
  aura.addColorStop(1, "rgba(14, 105, 255, 0)");
  context.fillStyle = aura;
  context.beginPath();
  context.arc(0, 0, r * 2.05, 0, Math.PI * 2);
  context.fill();

  for (let gust = 0; gust < 5; gust += 1) {
    context.save();
    const rotation = time * (gust % 2 === 0 ? 0.00085 : -0.0011) + gust * 1.21;
    context.rotate(rotation);
    context.beginPath();
    context.ellipse(0, 0, r * (1.12 + gust * 0.09), r * (0.82 + (gust % 3) * 0.13), 0, -0.9, 1.7 + (gust % 2) * 0.35);
    context.strokeStyle = `rgba(${gust % 2 ? "89, 202, 255" : "224, 251, 255"}, ${(0.1 + windStrength * 0.34) * energy})`;
    context.lineWidth = Math.max(1, r * (gust % 2 ? 0.018 : 0.025));
    context.shadowBlur = r * 0.25;
    context.shadowColor = "#58c9ff";
    context.stroke();
    context.restore();
  }

  for (let ribbon = 0; ribbon < 7; ribbon += 1) {
    const angle = (Math.PI * 2 * ribbon) / 7 + time * (ribbon % 2 ? -0.0012 : 0.001);
    const orbit = r * (1.02 + (ribbon % 3) * 0.12);
    context.beginPath();
    context.moveTo(Math.cos(angle) * orbit, Math.sin(angle) * orbit * 0.72);
    context.quadraticCurveTo(
      Math.cos(angle + 0.42) * orbit * 1.18,
      Math.sin(angle + 0.42) * orbit * 0.9,
      Math.cos(angle + 0.76) * orbit * 1.28,
      Math.sin(angle + 0.76) * orbit * 0.72,
    );
    context.strokeStyle = `rgba(169, 239, 255, ${(0.12 + windStrength * 0.46) * energy})`;
    context.lineWidth = Math.max(0.8, r * 0.018);
    context.shadowBlur = r * 0.28;
    context.shadowColor = "#63d5ff";
    context.stroke();
  }

  const flare = context.createLinearGradient(-r * 2.8, 0, r * 2.8, 0);
  flare.addColorStop(0, "rgba(83, 180, 255, 0)");
  flare.addColorStop(0.37, `rgba(126, 221, 255, ${0.06 * energy})`);
  flare.addColorStop(0.5, `rgba(235, 253, 255, ${0.34 * energy})`);
  flare.addColorStop(0.63, `rgba(126, 221, 255, ${0.06 * energy})`);
  flare.addColorStop(1, "rgba(83, 180, 255, 0)");
  context.fillStyle = flare;
  context.fillRect(-r * 2.8, -r * 0.045, r * 5.6, r * 0.09);

  const shell = context.createRadialGradient(-r * 0.28, -r * 0.36, r * 0.06, 0, 0, r * 0.86);
  shell.addColorStop(0, `rgba(164, 246, 255, ${0.26 * energy})`);
  shell.addColorStop(0.34, `rgba(39, 167, 255, ${0.32 * energy})`);
  shell.addColorStop(0.78, `rgba(16, 74, 205, ${0.62 * energy})`);
  shell.addColorStop(1, `rgba(4, 23, 81, ${0.1 * energy})`);
  context.beginPath();
  context.arc(0, 0, r * 0.82, 0, Math.PI * 2);
  context.fillStyle = shell;
  context.shadowBlur = r * 0.72;
  context.shadowColor = `rgba(45, 171, 255, ${0.9 * energy})`;
  context.fill();

  context.save();
  context.beginPath();
  context.arc(0, 0, r * 0.79, 0, Math.PI * 2);
  context.clip();
  context.shadowBlur = r * 0.12;
  for (let strand = 0; strand < 44; strand += 1) {
    const startAngle = (Math.PI * 2 * strand) / 44;
    const shellLayer = 0.35 + (strand % 8) * 0.045;
    const turns = 1.1 + (strand % 6) * 0.31;
    context.beginPath();
    for (let step = 0; step <= 22; step += 1) {
      const progress = step / 22;
      const twist = startAngle + progress * Math.PI * 2 * turns + time * (strand % 2 === 0 ? 0.00105 : -0.0013);
      const ripple = Math.sin(progress * 18 + strand * 1.71 + time * 0.003) * r * 0.052
        + Math.sin(progress * 31 + strand * 0.83 - time * 0.002) * r * 0.022;
      const strandRadius = r * shellLayer + ripple;
      const px = Math.cos(twist) * strandRadius;
      const py = Math.sin(twist) * strandRadius * 0.86;
      if (step === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    }
    context.strokeStyle = strand % 4 === 0
      ? `rgba(239, 254, 255, ${0.58 * energy})`
      : `rgba(${strand % 2 === 0 ? "78, 211, 255" : "49, 139, 255"}, ${0.46 * energy})`;
    context.lineWidth = Math.max(0.7, r * (strand % 5 === 0 ? 0.016 : 0.009));
    context.stroke();
  }
  for (let vortex = 0; vortex < 9; vortex += 1) {
    const startAngle = (Math.PI * 2 * vortex) / 9 + time * (vortex % 2 ? -0.0011 : 0.0009);
    context.beginPath();
    for (let step = 0; step <= 18; step += 1) {
      const progress = step / 18;
      const angle = startAngle + progress * 5.2;
      const radiusAtStep = r * (0.04 + progress * 0.39 + Math.sin(progress * 15 + vortex) * 0.018);
      const px = Math.cos(angle) * radiusAtStep;
      const py = Math.sin(angle) * radiusAtStep * 0.9;
      if (step === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    }
    context.strokeStyle = `rgba(225, 251, 255, ${0.54 * energy})`;
    context.lineWidth = Math.max(0.75, r * 0.012);
    context.stroke();
  }
  context.restore();

  for (let ring = 0; ring < 4; ring += 1) {
    context.save();
    context.rotate(time * (ring % 2 === 0 ? 0.001 : -0.0014) + ring * 1.37);
    context.beginPath();
    context.setLineDash([r * (0.5 + ring * 0.05), r * (0.2 + ring * 0.025)]);
    context.lineDashOffset = -time * (0.065 + ring * 0.02);
    context.ellipse(0, 0, r * (0.82 + ring * 0.16), r * (0.42 + ring * 0.11), ring * 0.44, 0.15, Math.PI * 1.94);
    context.strokeStyle = `rgba(${ring === 0 ? "231, 253, 255" : "80, 195, 255"}, ${(0.86 - ring * 0.15) * energy})`;
    context.lineWidth = Math.max(1, r * (0.031 - ring * 0.004));
    context.shadowBlur = r * 0.34;
    context.shadowColor = "#24baff";
    context.stroke();
    context.restore();
  }

  const sphere = context.createRadialGradient(-r * 0.24, -r * 0.31, r * 0.025, 0, 0, r * 0.7);
  sphere.addColorStop(0, `rgba(255, 255, 255, ${0.94 * energy})`);
  sphere.addColorStop(0.12, `rgba(218, 251, 255, ${0.88 * energy})`);
  sphere.addColorStop(0.28, `rgba(106, 220, 255, ${0.78 * energy})`);
  sphere.addColorStop(0.55, `rgba(27, 145, 255, ${0.72 * energy})`);
  sphere.addColorStop(0.82, `rgba(14, 63, 190, ${0.58 * energy})`);
  sphere.addColorStop(1, "rgba(10, 38, 118, 0.04)");
  context.beginPath();
  context.arc(0, 0, r * 0.69, 0, Math.PI * 2);
  context.fillStyle = sphere;
  context.shadowBlur = r * 0.55;
  context.shadowColor = "#239dff";
  context.fill();

  context.save();
  context.rotate(-time * 0.0023);
  context.beginPath();
  context.arc(0, 0, r * 0.51, -0.7, Math.PI * 1.22);
  context.strokeStyle = `rgba(244, 255, 255, ${0.8 * energy})`;
  context.lineWidth = Math.max(1, r * 0.026);
  context.stroke();
  context.restore();

  const core = context.createRadialGradient(-r * 0.08, -r * 0.1, 0, -r * 0.04, -r * 0.04, r * 0.4);
  core.addColorStop(0, `rgba(255, 255, 255, ${1 * energy})`);
  core.addColorStop(0.22, `rgba(239, 255, 255, ${0.76 * energy})`);
  core.addColorStop(0.52, `rgba(177, 239, 255, ${0.3 * energy})`);
  core.addColorStop(1, "rgba(190, 247, 255, 0)");
  context.beginPath();
  context.arc(-r * 0.04, -r * 0.04, r * 0.43, 0, Math.PI * 2);
  context.fillStyle = core;
  context.fill();

  for (let filament = 0; filament < 11; filament += 1) {
    const angle = (Math.PI * 2 * filament) / 11 + time * (filament % 2 ? 0.0013 : -0.0011);
    const innerRadius = r * (0.7 + (filament % 3) * 0.035);
    const outerRadius = r * (1.03 + (filament % 4) * 0.12);
    context.beginPath();
    context.moveTo(Math.cos(angle) * innerRadius, Math.sin(angle) * innerRadius * 0.82);
    for (let kink = 1; kink <= 4; kink += 1) {
      const part = kink / 4;
      const jitter = Math.sin(time * 0.009 + filament * 2.1 + kink * 5.7) * r * 0.08;
      const reach = innerRadius + (outerRadius - innerRadius) * part;
      const offset = angle + jitter / Math.max(1, reach);
      context.lineTo(Math.cos(offset) * reach, Math.sin(offset) * reach * 0.82);
    }
    context.strokeStyle = `rgba(183, 244, 255, ${0.58 * energy})`;
    context.lineWidth = Math.max(0.8, r * 0.014);
    context.shadowBlur = r * 0.22;
    context.shadowColor = "#54cfff";
    context.stroke();
  }

  for (let i = 0; i < 17; i += 1) {
    const angle = (Math.PI * 2 * i) / 17 + time * (i % 2 ? 0.0015 : -0.0011);
    const orbit = r * (0.98 + ((i % 5) * 0.11));
    const sparkleX = Math.cos(angle) * orbit;
    const sparkleY = Math.sin(angle) * orbit * 0.72;
    const sparkleRadius = Math.max(1, r * (i % 4 === 0 ? 0.04 : 0.018));
    context.beginPath();
    context.arc(sparkleX, sparkleY, sparkleRadius, 0, Math.PI * 2);
    context.fillStyle = i % 3 ? "#91eaff" : "#ffffff";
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
  const faceDetectorRef = useRef<FaceDetector | null>(null);
  const windAudioRef = useRef<WindAudioRig | null>(null);
  const animationRef = useRef<number>(0);
  const runningRef = useRef(false);
  const previewRef = useRef(false);
  const signStartedRef = useRef<number | null>(null);
  const sequenceStageRef = useRef<SequenceStage>("sign");
  const rubSamplesRef = useRef<MotionSample[]>([]);
  const previousHandCountRef = useRef(-1);
  const previousGestureRef = useRef(false);
  const previousChargeRef = useRef(-1);
  const lastLandmarksRef = useRef<NormalizedLandmark[][]>([]);
  const faceWidthRef = useRef(0);
  const faceDetectedAtRef = useRef(0);
  const rasenganLockedRef = useRef(false);
  const lockedPalmRef = useRef<Point | null>(null);
  const lockedPalmWidthRef = useRef(0);
  const lockedPalmSeenAtRef = useRef(0);
  const rasenganLockedAtRef = useRef(0);
  const lockedStartRadiusRef = useRef(0);
  const lockedFaceWidthRef = useRef(0);
  const shoutPlayedRef = useRef(false);

  const [isStarting, setIsStarting] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [previewEffect, setPreviewEffect] = useState(false);
  const [sequenceStage, setSequenceStage] = useState<SequenceStage>("sign");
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
    faceDetectorRef.current?.close();
    faceDetectorRef.current = null;
    if (windAudioRef.current) {
      closeWindAudioRig(windAudioRef.current);
      windAudioRef.current = null;
    }

    if (videoRef.current) videoRef.current.srcObject = null;
    signStartedRef.current = null;
    sequenceStageRef.current = "sign";
    rubSamplesRef.current = [];
    previousHandCountRef.current = -1;
    previousGestureRef.current = false;
    previousChargeRef.current = -1;
    lastLandmarksRef.current = [];
    faceWidthRef.current = 0;
    faceDetectedAtRef.current = 0;
    rasenganLockedRef.current = false;
    lockedPalmRef.current = null;
    lockedPalmWidthRef.current = 0;
    lockedPalmSeenAtRef.current = 0;
    rasenganLockedAtRef.current = 0;
    lockedStartRadiusRef.current = 0;
    lockedFaceWidthRef.current = 0;
    shoutPlayedRef.current = false;
    setIsRunning(false);
    setIsStarting(false);
    setSequenceStage("sign");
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
    shoutPlayedRef.current = false;
    windAudioRef.current = createWindAudioRig();
    if (windAudioRef.current?.context.state === "suspended") {
      void windAudioRef.current.context.resume().catch(() => undefined);
    }
    sequenceStageRef.current = "sign";
    signStartedRef.current = null;
    rubSamplesRef.current = [];
    previousGestureRef.current = false;
    previousChargeRef.current = -1;
    faceWidthRef.current = 0;
    faceDetectedAtRef.current = 0;
    rasenganLockedRef.current = false;
    lockedPalmRef.current = null;
    lockedPalmWidthRef.current = 0;
    lockedPalmSeenAtRef.current = 0;
    rasenganLockedAtRef.current = 0;
    lockedStartRadiusRef.current = 0;
    lockedFaceWidthRef.current = 0;
    setSequenceStage("sign");
    setGestureActive(false);
    setCharge(0);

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

      setMessage("Memuat model tangan dan skala wajah...");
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
      try {
        faceDetectorRef.current = await FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: "CPU" },
          runningMode: "VIDEO",
          minDetectionConfidence: 0.45,
        });
      } catch {
        faceDetectorRef.current = null;
      }
      runningRef.current = true;
      setIsStarting(false);
      setIsRunning(true);
      setMessage("Tunjukkan kedua tangan ke kamera");

      let previousInference = -1;
      let previousFaceInference = -1;
      let frames = 0;
      let fpsStartedAt = performance.now();
      let lastUiUpdate = 0;
      let lastWindUpdate = 0;
      let displayedMessage = "Bentuk sign jari silang untuk memulai";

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
        let inferenceUpdated = false;
        if (videoWidth > 0 && videoHeight > 0 && now - previousInference >= 30) {
          const result = landmarkerRef.current.detectForVideo(currentVideo, now);
          lastLandmarksRef.current = result.landmarks;
          previousInference = now;
          inferenceUpdated = true;
        }
        if (videoWidth > 0 && videoHeight > 0 && faceDetectorRef.current && now - previousFaceInference >= 180) {
          const faceResult = faceDetectorRef.current.detectForVideo(currentVideo, now);
          const detectedFaceWidth = faceResult.detections.reduce(
            (widest, detection) => Math.max(widest, detection.boundingBox?.width ?? 0),
            0,
          );
          if (detectedFaceWidth > 0) {
            faceWidthRef.current = faceWidthRef.current > 0
              ? faceWidthRef.current * 0.72 + detectedFaceWidth * 0.28
              : detectedFaceWidth;
            faceDetectedAtRef.current = now;
          }
          previousFaceInference = now;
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
          context.globalAlpha = rasenganLockedRef.current ? 0.24 : 1;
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
        let palmLight: Point | null = null;
        let orbRadius = 56;
        let progress = 0;
        let forming = false;
        let windStrength = 0;
        let nextMessage = "Tunjukkan kedua tangan ke kamera";
        const currentStage = sequenceStageRef.current;
        const detectedFaceWidth = faceWidthRef.current > 0 && now - faceDetectedAtRef.current < 1800
          ? faceWidthRef.current
          : 0;

        if (currentStage === "rub" && rasenganLockedRef.current) {
          if (sourceHands.length > 0) {
            const palms = sourceHands.map((hand) => ({
              center: averageLandmarks(hand),
              width: landmarkDistance(hand[5], hand[17], videoWidth, videoHeight),
            }));
            const trackedPalm = lockedPalmRef.current
              ? palms.reduce((nearest, palm) => {
                const nearestDistance = Math.hypot(
                  (nearest.center.x - lockedPalmRef.current!.x) * videoWidth,
                  (nearest.center.y - lockedPalmRef.current!.y) * videoHeight,
                );
                const palmDistance = Math.hypot(
                  (palm.center.x - lockedPalmRef.current!.x) * videoWidth,
                  (palm.center.y - lockedPalmRef.current!.y) * videoHeight,
                );
                return palmDistance < nearestDistance ? palm : nearest;
              })
              : palms.reduce((lower, palm) => palm.center.y > lower.center.y ? palm : lower);
            lockedPalmRef.current = trackedPalm.center;
            lockedPalmWidthRef.current = trackedPalm.width;
            lockedPalmSeenAtRef.current = now;
          }

          const lockedPalm = lockedPalmRef.current;
          if (lockedPalm && now - lockedPalmSeenAtRef.current < 900 && videoWidth > 0 && videoHeight > 0) {
            const faceWidth = detectedFaceWidth || lockedFaceWidthRef.current || lockedPalmWidthRef.current * 3;
            const targetRadius = Math.min(height * 0.46, Math.max(40, faceWidth * scale * 0.45));
            const growth = Math.min(1, Math.max(0, (now - rasenganLockedAtRef.current) / 850));
            const easedGrowth = 1 - (1 - growth) ** 3;
            orbRadius = lockedStartRadiusRef.current
              + (targetRadius - lockedStartRadiusRef.current) * easedGrowth;
            const floatingGap = lockedPalmWidthRef.current * 1.3;
            const floatingOffset = floatingGap + orbRadius / scale;
            center = mapPoint({ x: lockedPalm.x, y: lockedPalm.y - floatingOffset / videoHeight });
            palmLight = mapPoint(lockedPalm);
            progress = 1;
            forming = true;
            windStrength = 1;
            nextMessage = "Rasengan stabil mengambang di atas telapak";
          } else {
            nextMessage = "Telapak tidak terlihat. Tahan tangan penadah di depan kamera";
          }
        } else if (currentStage === "sign") {
          if (sourceHands.length >= 2 && videoWidth > 0 && videoHeight > 0) {
            if (isCrossedFingerSign(sourceHands, videoWidth, videoHeight)) {
              signStartedRef.current ??= now;
              progress = Math.min(1, (now - signStartedRef.current) / 650);
              nextMessage = progress >= 1
                ? "Sign diterima. Atur satu telapak menadah di bawah tangan satunya"
                : "Pertahankan sign jari silang...";

              if (progress >= 1) {
                sequenceStageRef.current = "rub";
                signStartedRef.current = null;
                rubSamplesRef.current = [];
                setSequenceStage("rub");
                progress = 0;
              }
            } else {
              signStartedRef.current = null;
              nextMessage = "Silangkan telunjuk: satu tegak, satu melintang";
            }
          } else {
            signStartedRef.current = null;
            nextMessage = "Tunjukkan kedua tangan untuk membuat sign";
          }
        } else if (sourceHands.length >= 2 && videoWidth > 0 && videoHeight > 0) {
          const first = sourceHands[0];
          const second = sourceHands[1];
          const firstCenter = averageLandmarks(first);
          const secondCenter = averageLandmarks(second);
          const firstPalmWidth = landmarkDistance(first[5], first[17], videoWidth, videoHeight);
          const secondPalmWidth = landmarkDistance(second[5], second[17], videoWidth, videoHeight);
          const averagePalmWidth = (firstPalmWidth + secondPalmWidth) / 2;
          const holderIsFirst = firstCenter.y > secondCenter.y;
          const holder = holderIsFirst ? firstCenter : secondCenter;
          const rubbingHand = firstCenter.y > secondCenter.y ? secondCenter : firstCenter;
          const holderPalmWidth = holderIsFirst ? firstPalmWidth : secondPalmWidth;
          const dx = (rubbingHand.x - holder.x) * videoWidth;
          const dy = (rubbingHand.y - holder.y) * videoHeight;
          const spacing = Math.hypot(dx, dy);
          const faceWidth = detectedFaceWidth || averagePalmWidth * 3;
          const targetGap = faceWidth * 0.5;
          const isRubbingPosition = dy < -averagePalmWidth * 0.16
            && Math.abs(dx) < targetGap * 1.15
            && spacing > targetGap * 0.58
            && spacing < targetGap * 1.48;

          forming = isRubbingPosition;
          if (isRubbingPosition) palmLight = mapPoint(holder);
          center = mapPoint({
            x: (firstCenter.x + secondCenter.x) / 2,
            y: (firstCenter.y + secondCenter.y) / 2,
          });
          orbRadius = Math.min(height * 0.26, Math.max(32, faceWidth * scale * 0.25));

          if (inferenceUpdated) {
            if (isRubbingPosition) {
              const angle = Math.atan2(dy, dx);
              const samples = rubSamplesRef.current;
              const previous = samples[samples.length - 1];
              const currentSample = { time: now, angle, x: dx, y: dy };
              if (previous && now - previous.time < 480) {
                const angleDelta = Math.abs(Math.atan2(
                  Math.sin(angle - previous.angle),
                  Math.cos(angle - previous.angle),
                ));
                const movement = Math.hypot(dx - previous.x, dy - previous.y);
                if (angleDelta < 1.45 && movement > averagePalmWidth * 0.012) {
                  samples.push(currentSample);
                } else if (movement > averagePalmWidth * 1.1) {
                  rubSamplesRef.current = [currentSample];
                }
              } else {
                rubSamplesRef.current = [currentSample];
              }
            } else {
              rubSamplesRef.current = [];
            }
          }

          rubSamplesRef.current = rubSamplesRef.current.filter((sample) => now - sample.time < 2300);
          const motion = measureRubMotion(rubSamplesRef.current);
          const turningProgress = motion.sweep / (Math.PI * 1.3);
          const rubbingProgress = motion.travel / Math.max(1, averagePalmWidth * 3.2);
          progress = Math.min(1, Math.max(turningProgress, rubbingProgress));
          windStrength = 0.18 + progress * 0.42;
          nextMessage = isRubbingPosition
            ? progress >= 1
              ? "Chakra penuh. Rasengan akan menetap di telapak"
              : "Gosok di ruang bola seukuran setengah wajah"
            : "Telapak bawah menadah, tangan satunya bergerak di atasnya";

          if (isRubbingPosition && progress >= 1) {
            rasenganLockedRef.current = true;
            lockedPalmRef.current = holder;
            lockedPalmWidthRef.current = holderPalmWidth;
            lockedPalmSeenAtRef.current = now;
            rasenganLockedAtRef.current = now;
            lockedStartRadiusRef.current = orbRadius;
            lockedFaceWidthRef.current = faceWidth;
            const floatingGap = holderPalmWidth * 1.3;
            const floatingOffset = floatingGap + orbRadius / scale;
            center = mapPoint({ x: holder.x, y: holder.y - floatingOffset / videoHeight });
            palmLight = mapPoint(holder);
            forming = true;
            windStrength = 1;
            nextMessage = "Rasengan stabil mengambang di atas telapak";
          }
        } else {
          rubSamplesRef.current = [];
          nextMessage = "Sign aktif. Tunjukkan lagi kedua tangan untuk mulai menggosok";
        }

        const isActive = rasenganLockedRef.current || (sequenceStageRef.current === "rub" && forming && progress >= 1);
        if (previousGestureRef.current !== isActive) {
          previousGestureRef.current = isActive;
          setGestureActive(isActive);
        }
        if (isActive && !shoutPlayedRef.current) {
          shoutPlayedRef.current = true;
          shoutRasengan();
        }

        if (previewRef.current && (!forming || !center)) {
          center = { x: width * 0.5, y: height * 0.52 };
          orbRadius = Math.min(84, Math.max(48, height * 0.16));
          progress = 1;
        }

        const windIntensity = center && previewRef.current
          ? 0.58
          : center && forming
            ? rasenganLockedRef.current ? 1 : 0.28 + progress * 0.52
            : 0;
        if (now - lastWindUpdate > 100) {
          setWindAudioIntensity(windAudioRef.current, windIntensity);
          lastWindUpdate = now;
        }

        if (center && ((sequenceStageRef.current === "rub" && forming) || previewRef.current)) {
          if (palmLight && !previewRef.current) {
            drawPalmLight(context, palmLight.x, palmLight.y, Math.max(30, orbRadius * 0.92), rasenganLockedRef.current ? 1 : 0.55);
          }
          drawOrb(context, center.x, center.y, orbRadius, now, previewRef.current ? 1 : 0.25 + progress * 0.75, windStrength);
        }

        if (now - lastUiUpdate > 120) {
          const count = sourceHands.length;
          if (previousHandCountRef.current !== count) {
            previousHandCountRef.current = count;
            setHandCount(count);
          }
          if (displayedMessage !== nextMessage) {
            displayedMessage = nextMessage;
            setMessage(nextMessage);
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

  const resetSequence = () => {
    sequenceStageRef.current = "sign";
    signStartedRef.current = null;
    rubSamplesRef.current = [];
    previousGestureRef.current = false;
    previousChargeRef.current = -1;
    rasenganLockedRef.current = false;
    lockedPalmRef.current = null;
    lockedPalmWidthRef.current = 0;
    lockedPalmSeenAtRef.current = 0;
    rasenganLockedAtRef.current = 0;
    lockedStartRadiusRef.current = 0;
    lockedFaceWidthRef.current = 0;
    setSequenceStage("sign");
    setGestureActive(false);
    setCharge(0);
    setMessage("Silangkan telunjuk: satu tegak, satu melintang");
  };

  const statusLabel = isStarting
    ? "MENYIAPKAN KAMERA"
    : gestureActive
      ? "RASENGAN AKTIF"
      : isRunning
        ? sequenceStage === "sign"
          ? charge > 0 ? "SIGN TERDETEKSI" : "CARI SIGN SILANG"
          : charge > 0 ? "CHAKRA BERPUTAR" : "SIGN AKTIF"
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
          <p className="intro-copy">Aktifkan sign jari silang, lalu gosokkan tangan di atas telapak. Rasengan terbentuk mengikuti gerakmu.</p>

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
              <span>GESTURE SEQUENCE</span>
              {sequenceStage === "rub" ? (
                <button className="reset-sequence" onClick={resetSequence}><RotateCcw size={11} /> ULANGI SIGN</button>
              ) : (
                <span className="step-count">01 SIGN <span>→</span> 02 RUB</span>
              )}
            </div>
            <div className="guide-row">
              <div className="guide-number">01</div>
              <div className="guide-icon"><Hand size={18} /></div>
              <div className="guide-text">
                <strong>{sequenceStage === "sign" ? "Sign jari silang" : "Sign aktif"}</strong>
                <span>{sequenceStage === "sign" ? "Telunjuk satu tegak, satu melintang." : "Sekarang bentuk ruang bola di telapak."}</span>
              </div>
              {sequenceStage === "rub" ? <Check className="guide-check" size={15} /> : <span className="hold-pill">0.65s</span>}
            </div>
            <div className="guide-row">
              <div className="guide-number">02</div>
              <div className="guide-icon"><Sparkles size={17} /></div>
              <div className="guide-text">
                <strong>{gestureActive ? "Rasengan stabil" : sequenceStage === "rub" ? "Tadah lalu gosok" : "Siapkan ruang bola"}</strong>
                <span>{gestureActive
                  ? "Melayang ±10 cm di atas telapak, hampir selebar wajah."
                  : sequenceStage === "rub"
                    ? "Jarak tangan kira-kira ½ lebar wajah."
                    : "Bentuk ruang bola selebar ½ wajah."}</span>
              </div>
              <span className="hold-pill">{sequenceStage === "rub" ? `${charge}%` : "½"}</span>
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
                <div className="stage-chip stage-chip-muted"><Cpu size={12} /> {isRunning ? `${fps || 0} FPS · ${sequenceStage === "sign" ? "SIGN" : "RUB"}` : "HAND LANDMARKER"}</div>
              </div>

              <div className="stage-bottomline">
                <div className="stage-message"><span className="stage-message-icon">{gestureActive ? <Zap size={14} /> : sequenceStage === "sign" ? <Hand size={14} /> : <Sparkles size={14} />}</span><span>{message}</span></div>
                <button className={`preview-toggle ${previewEffect ? "preview-on" : ""}`} onClick={() => setPreviewEffect((value) => !value)} aria-pressed={previewEffect}>
                  <Play size={12} fill="currentColor" /> {previewEffect ? "MATIKAN DEMO" : "DEMO EFEK"}
                </button>
              </div>
            </div>

            <div className="camera-footer">
              <div className="metric"><span>HANDS IN FRAME</span><strong>{isRunning ? `${handCount} / 2` : "-- / 2"}</strong></div>
              <div className="metric"><span>GESTURE</span><strong className={gestureActive ? "metric-active" : ""}>{gestureActive ? "RASENGAN" : sequenceStage === "sign" ? charge > 0 ? `SIGN ${charge}%` : "CARI SIGN" : charge > 0 ? `${charge}%` : "SIAP GOSOK"}</strong></div>
              <div className="metric metric-right"><span>PROCESSING</span><strong><span className="processing-dot" /> {isRunning ? "ON DEVICE" : "LOKAL"}</strong></div>
            </div>
          </div>

          <div className="preview-caption"><div><span className="caption-bar" />{isRunning ? sequenceStage === "sign" ? "Menunggu sign silang" : "Mengikuti gerakan gosok" : "Pratinjau kamera"}</div><span>1280 × 720 <i /> LOCAL INFERENCE</span></div>
        </section>
      </main>

      <footer className="footer">
        <div>BUILT FOR THE MOMENT <span className="footer-star">✳</span> POWERED BY MEDIAPIPE</div>
        <div><span className="footer-privacy"><ShieldCheck size={12} /> CAMERA STAYS ON YOUR DEVICE</span><span className="footer-version">v1.0.0</span></div>
      </footer>
    </div>
  );
}
