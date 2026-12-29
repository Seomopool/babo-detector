const API_URL =
  "https://babo-detector-backend.onrender.com";

async function loadFaceModels() {
  const response = await fetch(API_URL);

  if (!response.ok) {
    throw new Error("Server unavailable");
  }
}

async function scanPicture(source, width, height) {
  const canvas = document.createElement("canvas");

  const scale = Math.min(1, 640 / Math.max(width, height));

  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);

  canvas.getContext("2d").drawImage(
    source, 0, 0, canvas.width, canvas.height
  );

  const blob = await new Promise(resolve =>
    canvas.toBlob(resolve, "image/jpeg", 0.85)
  );

  const formData = new FormData();
  formData.append("image", blob, "frame.jpg");

  const response = await fetch(`${API_URL}/api/detect`, {
    method: "POST",
    body: formData
  });

  if (!response.ok) {
    throw new Error(`Server error: ${response.status}`);
  }

  const result = await response.json();

  return result.faces;
}