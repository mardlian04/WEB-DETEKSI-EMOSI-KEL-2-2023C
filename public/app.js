const $ = (id) => document.getElementById(id);
const EMOJI = {
  angry: "😠",
  disgust: "🤢",
  fear: "😨",
  happy: "😄",
  neutral: "😐",
  sad: "😢",
  surprise: "😮",
};
const BAR = {
  angry: "bg-rose-400",
  disgust: "bg-emerald-400",
  fear: "bg-indigo-400",
  happy: "bg-amber-400",
  neutral: "bg-slate-400",
  sad: "bg-sky-400",
  surprise: "bg-orange-400",
};
const TAB_ON = ["bg-white", "text-primary-700", "shadow-soft"];
const TAB_OFF = ["text-slate-500", "hover:text-slate-800"];
const MAX_SIDE = 1024;
let stream = null;
let busy = false;

function setStatus(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.className =
    "mt-3 min-h-[1.25rem] text-xs font-medium " +
    (isError ? "text-rose-600" : "text-slate-500");
}

function showPanel(name) {
  $("empty").classList.toggle("hidden", name !== "empty");
  $("loading").classList.toggle("hidden", name !== "loading");
  $("loading").classList.toggle("flex", name === "loading");
  $("result").classList.toggle("hidden", name !== "result");
}

function selectTab(name) {
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.tab === name;
    t.classList.remove(...TAB_ON, ...TAB_OFF);
    t.classList.add(...(on ? TAB_ON : TAB_OFF));
  });
  $("pane-upload").classList.toggle("hidden", name !== "upload");
  $("pane-camera").classList.toggle("hidden", name !== "camera");
  if (name !== "camera") stopCamera();
  setStatus("");
}
document
  .querySelectorAll(".tab")
  .forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
selectTab("upload");

function shrink(source, width, height) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  const c = document.createElement("canvas");
  c.width = Math.round(width * scale);
  c.height = Math.round(height * scale);
  c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
  return new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.85));
}

async function fileToBlob(file) {
  try {
    const bmp = await createImageBitmap(file);
    return await shrink(bmp, bmp.width, bmp.height);
  } catch {
    return file;
  }
}

async function analyze(blob) {
  if (busy) return;
  busy = true;
  setStatus("");
  showPanel("loading");
  const form = new FormData();
  form.append("image", blob, "image.jpg");
  form.append("explain", $("explain").checked ? "1" : "0");
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    let data = {};
    try {
      data = await res.json();
    } catch {}
    if (!res.ok)
      throw new Error(
        data.error || "Terjadi kesalahan di server (" + res.status + ").",
      );
    render(data);
  } catch (err) {
    showPanel("empty");
    setStatus(err.message, true);
  } finally {
    busy = false;
  }
}

function render(d) {
  $("r-emoji").textContent = EMOJI[d.label] || "🙂";
  $("r-label").textContent = d.label_id;
  $("r-conf").textContent =
    "Tingkat keyakinan " + (d.confidence * 100).toFixed(1) + "%";
  $("r-warn").classList.toggle("hidden", d.face_detected);
  $("r-warn").classList.toggle("flex", !d.face_detected);
  $("r-input").src = d.input_image;
  $("fig-explain").classList.toggle("hidden", !d.explain_image);
  if (d.explain_image) $("r-explain").src = d.explain_image;

  const bars = $("bars");
  bars.innerHTML = "";
  [...d.probabilities]
    .sort((a, b) => b.value - a.value)
    .forEach((p, i) => {
      const pct = (p.value * 100).toFixed(1);
      const row = document.createElement("div");
      row.className =
        "grid grid-cols-[5rem_1fr_3.25rem] items-center gap-3 text-sm";
      row.innerHTML =
        `<span class="${i === 0 ? "font-semibold text-slate-900" : "text-slate-500"}">${p.label_id}</span>` +
        `<div class="h-2 overflow-hidden rounded-full bg-slate-100"><div class="bar-fill h-full w-0 rounded-full ${BAR[p.label] || "bg-slate-400"}"></div></div>` +
        `<span class="text-right text-xs tabular-nums ${i === 0 ? "font-semibold text-slate-800" : "text-slate-400"}">${pct}%</span>`;
      bars.appendChild(row);
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          row.querySelector(".bar-fill").style.width = pct + "%";
        }),
      );
    });
  showPanel("result");
  if (window.innerWidth < 1024)
    $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

const fileInput = $("file");
const dropzone = $("dropzone");
fileInput.addEventListener("change", async () => {
  const f = fileInput.files[0];
  fileInput.value = "";
  if (f) analyze(await fileToBlob(f));
});
["dragenter", "dragover"].forEach((e) =>
  dropzone.addEventListener(e, (ev) => {
    ev.preventDefault();
    dropzone.classList.add("border-primary-400", "bg-primary-50/60");
  }),
);
["dragleave", "drop"].forEach((e) =>
  dropzone.addEventListener(e, (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("border-primary-400", "bg-primary-50/60");
  }),
);
dropzone.addEventListener("drop", async (ev) => {
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) analyze(await fileToBlob(f));
});

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").srcObject = null;
  $("capture").disabled = true;
  $("cam-off").classList.remove("hidden");
  $("start-cam").textContent = "Nyalakan Kamera";
}

$("start-cam").addEventListener("click", async () => {
  if (stream) {
    stopCamera();
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
    });
    $("video").srcObject = stream;
    $("capture").disabled = false;
    $("cam-off").classList.add("hidden");
    $("start-cam").textContent = "Matikan Kamera";
    setStatus("");
  } catch {
    setStatus(
      "Kamera tidak bisa diakses. Izinkan akses kamera dan gunakan alamat HTTPS atau localhost.",
      true,
    );
  }
});

$("capture").addEventListener("click", async () => {
  const v = $("video");
  analyze(await shrink(v, v.videoWidth, v.videoHeight));
});
