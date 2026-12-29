// Face detection (YuNet) and recognition (SFace), run entirely in the browser.
// This mirrors OpenCV's FaceDetectorYN and FaceRecognizerSF.

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const SIZE = 640; // input size of the YuNet model
const CROP = 112; // input size of the SFace model
const MIN_SCORE = 0.8;
const MAX_OVERLAP = 0.3;

// Where SFace expects the eyes, nose and mouth corners in the crop.
const TEMPLATE = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
  [41.5493, 92.3655], [70.7299, 92.2041]];

let detector, recognizer, babo;

async function download(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  const reader = response.body.getReader();
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onBytes(value.length);
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.append(script);
  });
}

async function loadFaceModels(onProgress) {
  if (babo) return;
  let bytes = 0;
  const count = (n) => onProgress(bytes += n);
  const [detectorFile, recognizerFile, data] = await Promise.all([
    download("models/face_detection_yunet_2023mar.onnx", count),
    download("models/face_recognition_sface_2021dec.onnx", count),
    fetch("data/babo.json").then((response) => {
      if (!response.ok) throw new Error("data/babo.json is missing");
      return response.json();
    }),
    window.ort ? null : loadScript(`${ORT_URL}ort.wasm.min.js`),
  ]);
  ort.env.wasm.wasmPaths = ORT_URL;
  ort.env.wasm.numThreads = 1; // GitHub Pages does not allow WASM threads
  const options = { logSeverityLevel: 3 }; // errors only
  detector = await ort.InferenceSession.create(detectorFile, options);
  recognizer = await ort.InferenceSession.create(recognizerFile, options);
  babo = data;
}

function overlap(a, b) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a.w * a.h + b.w * b.h - w * h);
}

async function detectFaces(rgba) {
  const area = SIZE * SIZE;
  const input = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) { // YuNet takes BGR
    input[i] = rgba[i * 4 + 2];
    input[i + area] = rgba[i * 4 + 1];
    input[i + 2 * area] = rgba[i * 4];
  }
  const out = await detector.run({
    [detector.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]),
  });

  const found = [];
  for (const stride of [8, 16, 32]) {
    const cols = SIZE / stride;
    const [cls, obj, box, kps] = ["cls", "obj", "bbox", "kps"].map((n) => out[`${n}_${stride}`].data);
    for (let i = 0; i < cols * cols; i++) {
      const clamp = (v) => Math.min(Math.max(v, 0), 1);
      const score = Math.sqrt(clamp(cls[i]) * clamp(obj[i]));
      if (score < MIN_SCORE) continue;
      const col = i % cols;
      const row = Math.floor(i / cols);
      const w = Math.exp(box[i * 4 + 2]) * stride;
      const h = Math.exp(box[i * 4 + 3]) * stride;
      found.push({
        score, w, h,
        x: (col + box[i * 4]) * stride - w / 2,
        y: (row + box[i * 4 + 1]) * stride - h / 2,
        points: TEMPLATE.map((_, n) => [
          (col + kps[i * 10 + n * 2]) * stride,
          (row + kps[i * 10 + n * 2 + 1]) * stride,
        ]),
      });
    }
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const face of found) {
    if (kept.every((other) => overlap(face, other) <= MAX_OVERLAP)) kept.push(face);
  }
  return kept;
}

// Rotate, scale and move the face so its landmarks line up with TEMPLATE.
function alignFace(rgba, points) {
  const mean = (list, k) => list.reduce((sum, p) => sum + p[k], 0) / list.length;
  const [mx, my, mu, mv] = [mean(points, 0), mean(points, 1), mean(TEMPLATE, 0), mean(TEMPLATE, 1)];
  let a = 0, b = 0, norm = 0;
  points.forEach(([px, py], i) => {
    const [x, y, u, v] = [px - mx, py - my, TEMPLATE[i][0] - mu, TEMPLATE[i][1] - mv];
    a += x * u + y * v;
    b += x * v - y * u;
    norm += x * x + y * y;
  });
  a /= norm;
  b /= norm;
  const det = a * a + b * b;

  const area = CROP * CROP;
  const crop = new Float32Array(3 * area); // SFace takes RGB
  const pixel = (x, y, c) =>
    (x < 0 || y < 0 || x >= SIZE || y >= SIZE ? 0 : rgba[(y * SIZE + x) * 4 + c]);
  for (let i = 0; i < area; i++) {
    const u = (i % CROP) - mu;
    const v = Math.floor(i / CROP) - mv;
    const x = (a * u + b * v) / det + mx;
    const y = (a * v - b * u) / det + my;
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    for (let c = 0; c < 3; c++) {
      crop[c * area + i] =
        (pixel(x0, y0, c) * (1 - fx) + pixel(x0 + 1, y0, c) * fx) * (1 - fy) +
        (pixel(x0, y0 + 1, c) * (1 - fx) + pixel(x0 + 1, y0 + 1, c) * fx) * fy;
    }
  }
  return crop;
}

async function embedFace(rgba, face) {
  const out = await recognizer.run({
    [recognizer.inputNames[0]]: new ort.Tensor("float32", alignFace(rgba, face.points), [1, 3, CROP, CROP]),
  });
  const vector = out[recognizer.outputNames[0]].data;
  const length = Math.hypot(...vector) || 1;
  return Array.from(vector, (v) => v / length);
}

const frame = document.createElement("canvas");
frame.width = frame.height = SIZE;
const frameContext = frame.getContext("2d", { willReadFrequently: true });

// Returns each face's box, as fractions of the picture, and its verdict.
async function scanPicture(source, width, height) {
  const scale = SIZE / Math.max(width, height);
  const [w, h] = [width * scale, height * scale];
  frameContext.fillStyle = "#000";
  frameContext.fillRect(0, 0, SIZE, SIZE);
  frameContext.drawImage(source, 0, 0, w, h);
  const rgba = frameContext.getImageData(0, 0, SIZE, SIZE).data;

  const results = [];
  for (const face of await detectFaces(rgba)) {
    const vector = await embedFace(rgba, face);
    const score = Math.max(...babo.faces.map((known) =>
      known.reduce((sum, v, i) => sum + v * vector[i], 0)));
    results.push({
      box: [face.x / w, face.y / h, face.w / w, face.h / h],
      babo: score >= babo.threshold,
      score,
    });
  }
  return results;
}
