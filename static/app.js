const BABO_LABEL = "Match!";
const NORMAL_LABEL = "No match";
const SCAN_DELAY_MS = 1500;

const video = document.getElementById("video");
const boxes = document.getElementById("boxes");
const verdict = document.getElementById("verdict");
const placeholder = document.getElementById("placeholder");
const startButton = document.getElementById("start");
const chooseButton = document.getElementById("choose");
const fileInput = document.getElementById("file");
const photo = document.getElementById("photo");
const help = document.getElementById("help");

function show(text, isBabo = false) {
  document.body.classList.toggle("babo", isBabo);
  if (verdict.textContent === text) return;
  const span = document.createElement("span");
  span.textContent = text;
  verdict.replaceChildren(span);
}

function draw(faces, mirrored = true) {
  boxes.replaceChildren(...faces.map(({ box: [x, y, w, h], babo }) => {
    const element = document.createElement("div");
    element.className = babo ? "box babo" : "box";
    element.style.left = `${(mirrored ? 1 - x - w : x) * 100}%`; // the video is mirrored
    element.style.top = `${y * 100}%`;
    element.style.width = `${w * 100}%`;
    element.style.height = `${h * 100}%`;
    return element;
  }));

  if (faces.length === 0) show("Looking for a face...");
  else if (faces.some((face) => face.babo)) show(BABO_LABEL, true);
  else show(NORMAL_LABEL);
}

async function loop() {
  try {
    if (video.videoWidth && !document.hidden) {
      draw(await scanPicture(video, video.videoWidth, video.videoHeight));
    }
  } catch (error) {
    console.error(error);
    boxes.replaceChildren();
    show("Scan failed, retrying");
  }
  setTimeout(loop, SCAN_DELAY_MS);
}

// If opened directly from disk, use the hosted HTTPS frontend.
const APP_URL = "https://seomopool.github.io/babo-detector/";
if (location.protocol === "file:") {
  startButton.disabled = true;
  chooseButton.disabled = true;
  show("Connecting...");
  const connect = async () => {
    try {
      await fetch(APP_URL, { mode: "no-cors" });
      location.replace(APP_URL);
    } catch {
      show("Open the GitHub Pages website");
      setTimeout(connect, 1500);
    }
  };
  connect();
}

function explain(text = "") {
  help.textContent = text;
  help.hidden = !text;
}

const CAMERA_PROBLEMS = {
  NotAllowedError: ["Camera blocked", "Allow the camera using the icon in the address bar, then try again. If there is no such option, open this page in Chrome or Edge."],
  NotFoundError: ["No camera found", "Connect a camera, or use a photo instead."],
  NotReadableError: ["Camera is busy", "Close other apps that use the camera, such as Zoom, then try again."],
};

function setBusy(busy) {
  startButton.disabled = busy;
  chooseButton.disabled = busy;
}

// Returns whether the face models are ready to use.
async function prepareModels() {
  try {
    show("Connecting to server...");
    await loadFaceModels();
    return true;
  } catch (error) {
    console.error(error);
    show("Loading failed");
    explain("Check your internet connection and try again.");
    return false;
  }
}

startButton.addEventListener("click", async () => {
  if (!window.confirm("Camera frames will be sent to the Render server for reference-face matching. Proceed only with the consent of everyone being scanned.")) return;
  explain();
  if (!navigator.mediaDevices) {
    show("Camera unavailable");
    explain("Browsers only allow the camera on HTTPS sites or localhost.");
    return;
  }
  setBusy(true);
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false,
    });
  } catch (error) {
    console.error(error);
    setBusy(false);
    const [title, advice] = CAMERA_PROBLEMS[error.name] ??
      ["Camera unavailable", "Try another browser, or use a photo instead."];
    show(title);
    explain(advice);
    return;
  }
  if (!await prepareModels()) {
    video.srcObject.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    setBusy(false);
    return;
  }
  placeholder.hidden = true;
  chooseButton.hidden = true;
  document.body.classList.add("scanning");
  show("Looking for a face...");
  loop();
});

chooseButton.addEventListener("click", () => {
  if (window.confirm("The selected photo will be sent to the Render server. Use only photos of consenting participants.")) fileInput.click();
});

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  fileInput.value = ""; // lets the same photo be chosen again
  if (!file) return;
  explain();
  setBusy(true);
  let picture;
  try {
    picture = await createImageBitmap(file);
  } catch (error) {
    console.error(error);
    show("Can't read this photo");
    explain("Use a JPG or PNG photo.");
    setBusy(false);
    return;
  }
  if (await prepareModels()) {
    try {
      const faces = await scanPicture(picture, picture.width, picture.height);
      const scale = Math.min(1, 1280 / Math.max(picture.width, picture.height));
      photo.width = Math.round(picture.width * scale);
      photo.height = Math.round(picture.height * scale);
      photo.getContext("2d").drawImage(picture, 0, 0, photo.width, photo.height);
      photo.hidden = false;
      video.hidden = true;
      placeholder.hidden = true;
      document.body.classList.add("photo");
      draw(faces, false);
      if (faces.length === 0) show("No face found");
      chooseButton.textContent = "Use another photo";
    } catch (error) {
      console.error(error);
      show("Scan failed");
      explain("Try another photo.");
    }
  }
  picture.close();
  setBusy(false);
});
