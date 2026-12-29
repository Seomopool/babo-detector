// Remote inference; no ONNX files are downloaded by the browser.
const API_URL = "https://babo-detector-backend.onrender.com";

async function loadFaceModels() {
  const response = await fetch(`${API_URL}/api/health`, { cache: "no-store" });
  if (!response.ok) throw new Error(`Server unavailable: ${response.status}`);
  const health = await response.json();
  if (health.ready !== true || health.api_version !== 2 || health.reference_count < 1) {
    throw new Error("Server does not have the expected recognition API");
  }
}

async function scanPicture(source, width, height) {
  if (!width || !height) return [];
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1280 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve, reject) => {
    canvas.toBlob(value => value ? resolve(value) : reject(new Error("Image encoding failed")), "image/jpeg", 0.92);
  });
  const formData = new FormData();
  formData.append("image", blob, "frame.jpg");
  const response = await fetch(`${API_URL}/api/detect`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) throw new Error(`Scan failed: HTTP ${response.status}`);
  const result = await response.json();
  if (!Array.isArray(result.faces)) throw new Error("Invalid API response");
  // Keep the original frontend's internal property and CSS contract.
  return result.faces.map(face => {
    if (typeof face.match !== "boolean" || !Number.isFinite(face.score) ||
        !Array.isArray(face.box) || face.box.length !== 4 ||
        !face.box.every(Number.isFinite)) {
      throw new Error("Backend did not return recognition results. Check its deployment.");
    }
    return { box: face.box, babo: face.match, score: face.score };
  });
}
