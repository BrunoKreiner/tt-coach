import * as ort from 'onnxruntime-web';
import type { OnnxInferenceResult, TechClass, Wing } from '../types';

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const TECH_ORDER: TechClass[] = ['serve', 'push_chop', 'flick', 'loop', 'block', 'lob_smash'];

let cachedSession: ort.InferenceSession | null = null;
let activeBackend: 'webgpu' | 'wasm' = 'wasm';

/**
 * Loads the 3.95 MB WebGPU-safe `TSM-MobileNetV3 Spatial V2` ONNX graph once.
 * Tries WebGPU first (if browser supports navigator.gpu), falling back seamlessly to WASM.
 */
export async function getOrLoadOnnxSession(
  modelUrl = '/models/tt_stroke_student_fp32.onnx'
): Promise<{ session: ort.InferenceSession; backend: 'webgpu' | 'wasm' }> {
  if (cachedSession) {
    return { session: cachedSession, backend: activeBackend };
  }

  // Let Vite serve the bundled WASM binary from onnxruntime-web directly (no /public .mjs dynamic import)
  ort.env.wasm.numThreads = 1;

  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
  if (hasWebGpu) {
    try {
      cachedSession = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['webgpu'],
      });
      activeBackend = 'webgpu';
      return { session: cachedSession, backend: activeBackend };
    } catch {
      // Fallback cleanly to WASM on browsers without full WebGPU adapter support
    }
  }

  cachedSession = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['wasm'],
  });
  activeBackend = 'wasm';
  return { session: cachedSession, backend: activeBackend };
}

function softmax(arr: Float32Array | number[]): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > maxVal) maxVal = arr[i];
  const exps = new Array<number>(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / sum);
}

/**
 * Decodes a horizontal `224 x 3584` 16-frame JPEG stroke strip into an ImageNet-normalized
 * Float32Array of shape `(1, 16, 3, 224, 224)` matching PyTorch `InMemoryStrokeDataset`.
 */
export function decodeStripImageToTensor(img: HTMLImageElement): Float32Array {
  const T = 16;
  const H = 224;
  const W = 224;
  const canvas = document.createElement('canvas');
  canvas.width = T * W;
  canvas.height = H;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Failed to create 2D canvas context');
  ctx.drawImage(img, 0, 0, T * W, H);
  const rgba = ctx.getImageData(0, 0, T * W, H).data;

  const out = new Float32Array(T * 3 * H * W);
  const frameStride = 3 * H * W;
  const chStride = H * W;

  for (let t = 0; t < T; t++) {
    const xOff = t * W;
    const baseT = t * frameStride;
    for (let y = 0; y < H; y++) {
      const rowOffset = y * T * W;
      const outRow = y * W;
      for (let x = 0; x < W; x++) {
        const px = (rowOffset + xOff + x) * 4;
        const r = (rgba[px] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        const g = (rgba[px + 1] / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        const b = (rgba[px + 2] / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        const idx = outRow + x;
        out[baseT + idx] = r;
        out[baseT + chStride + idx] = g;
        out[baseT + 2 * chStride + idx] = b;
      }
    }
  }
  return out;
}

/**
 * Extracts 16 frames across `[centerSec - 0.20s .. centerSec + 0.175s]` from any user-uploaded
 * `.mp4`/`.webm` video element, cropping the chosen player half (`left` or `right`) into `(1, 16, 3, 224, 224)`.
 */
export async function decodeVideoToTensor(
  video: HTMLVideoElement,
  centerSec: number,
  playerSide: 'left' | 'right'
): Promise<{ tensor: Float32Array; previewCanvasUrl: string }> {
  const T = 16;
  const H = 224;
  const W = 224;
  const out = new Float32Array(T * 3 * H * W);
  const frameStride = 3 * H * W;
  const chStride = H * W;

  const workCanvas = document.createElement('canvas');
  workCanvas.width = W;
  workCanvas.height = H;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D unavailable');

  // Also build a 16-frame horizontal preview strip so the user can scrub their own uploaded clip!
  const stripCanvas = document.createElement('canvas');
  stripCanvas.width = T * W;
  stripCanvas.height = H;
  const sCtx = stripCanvas.getContext('2d');

  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const sy = Math.floor(vh * 0.13);
  const sh = Math.floor(vh * 0.83);
  const sx = playerSide === 'left' ? Math.floor(vw * 0.02) : Math.floor(vw * 0.48);
  const sw = Math.floor(vw * 0.50);

  const seekTo = (sec: number) =>
    new Promise<void>((resolve) => {
      const clamped = Math.max(0, Math.min(video.duration || sec, sec));
      const onSeeked = () => {
        video.removeEventListener('seeked', onSeeked);
        resolve();
      };
      video.addEventListener('seeked', onSeeked);
      video.currentTime = clamped;
    });

  for (let t = 0; t < T; t++) {
    const offsetSec = (t - 8) * 0.025; // 40 fps effective window (-200ms .. +175ms)
    await seekTo(centerSec + offsetSec);
    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, W, H);
    if (sCtx) sCtx.drawImage(workCanvas, t * W, 0, W, H);

    const rgba = ctx.getImageData(0, 0, W, H).data;
    const baseT = t * frameStride;
    for (let i = 0; i < H * W; i++) {
      const px = i * 4;
      out[baseT + i] = (rgba[px] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      out[baseT + chStride + i] = (rgba[px + 1] / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      out[baseT + 2 * chStride + i] = (rgba[px + 2] / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
  }

  return { tensor: out, previewCanvasUrl: stripCanvas.toDataURL('image/jpeg', 0.88) };
}

/**
 * Executes live in-browser ONNX inference on `(1, 16, 3, 224, 224)` and marginalizes
 * Joint-12 (`2 wings x 6 techniques`) logits into Wing, Technique, and Off-Balance probabilities.
 */
export async function runOnnxStrokeInference(
  tensorData: Float32Array,
  refTechProbs?: Record<TechClass, number>
): Promise<OnnxInferenceResult> {
  const { session, backend } = await getOrLoadOnnxSession();
  const inputTensor = new ort.Tensor('float32', tensorData, [1, 16, 3, 224, 224]);

  const t0 = performance.now();
  const outputs = await session.run({ pixel_values: inputTensor });
  const latencyMs = performance.now() - t0;

  const logitsTech = outputs.logits_technique.data as Float32Array;
  const logitsWing = outputs.logits_wing.data as Float32Array;
  const logitsBal = outputs.logits_balance.data as Float32Array;

  const probsTechArr = softmax(logitsTech);
  const probsWingArr = softmax(logitsWing);
  const probsBal = softmax(logitsBal);

  const techProbs = {} as Record<TechClass, number>;
  for (let c = 0; c < 6; c++) {
    techProbs[TECH_ORDER[c]] = probsTechArr[c];
  }

  const wingProbs: Record<Wing, number> = {
    forehand: probsWingArr[0],
    backhand: probsWingArr[1],
  };

  let maxParityDiff: number | undefined;
  if (refTechProbs) {
    maxParityDiff = Math.max(
      ...TECH_ORDER.map((k) => Math.abs((techProbs[k] ?? 0) - (refTechProbs[k] ?? 0)))
    );
  }

  return {
    backend,
    latencyMs: Number(latencyMs.toFixed(1)),
    wingProbs,
    techProbs,
    balanceOffProb: probsBal[1],
    maxParityDiff,
  };
}
