/* FreshScore, version web : le modèle (model.onnx) tourne dans le navigateur avec ONNX Runtime Web.
   La préparation de l'image reproduit celle de train_stages.py :
   thumbnail 256 → mise au carré (couleur des coins) → JPEG qualité 90 → redimension 224×224. */

const STAGES = [
  { label: "Verte", color: "#5c9e3a", desc: "Peau verte, ferme, pas encore sucrée." },
  { label: "Mûre", color: "#c2b52c", desc: "Jaune uniforme : le stade idéal en rayon." },
  { label: "Très mûre", color: "#e39b22", desc: "Premières taches brunes, très sucrée." },
  { label: "Abîmée", color: "#9a5e27", desc: "Taches étendues, chair qui ramollit." },
  { label: "Pourrie", color: "#3b2a1e", desc: "Peau noire, invendable en l'état." },
];
// Exemple de grille de prix (hypothèse de démonstration, à calibrer avec un magasin)
const TIERS = [
  { lo: 0, hi: 35, discount: 0, label: "Prix plein", color: "#3f9e52", txt: "Fraîche, prix normal.", advice: "Fraîche, à vendre au prix normal." },
  { lo: 35, hi: 55, discount: 10, label: "-10 %", color: "#a9a92a", txt: "Parfaite à manger, petite remise.", advice: "Parfaite à consommer, petite remise pour écouler plus vite." },
  { lo: 55, hi: 70, discount: 30, label: "-30 %", color: "#e09a22", txt: "À consommer sous 2–3 jours.", advice: "À consommer dans les 2 à 3 jours." },
  { lo: 70, hi: 85, discount: 50, label: "-50 %", color: "#9a5e27", txt: "Vente flash pâtisserie / smoothie.", advice: "Idéale pour pâtisserie ou smoothie : vente flash." },
  { lo: 85, hi: 101, discount: 100, label: "Retrait / don", color: "#3b2a1e", txt: "Retrait : association ou compost.", advice: "Ne se vend plus : don à une association ou compost." },
];
const BASE_PRICE = 2.49;
const SIZE = 224, THUMB = 256;
const $ = (s, el = document) => el.querySelector(s);
const fmtPct = (x) => Math.round(x * 100) + " %";
const fmtNum = (x, d = 2) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtScore = (x) => x.toFixed(1).replace(".", ",");
const euro = (x) => x.toLocaleString("fr-FR", { style: "currency", currency: "EUR" }) + "/kg";
const tierOf = (s) => TIERS.find((t) => s >= t.lo && s < t.hi) || TIERS[TIERS.length - 1];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let DATA = { samples: [], stages: [], reference: {} };

/* =====================================================================
   1. Modèle
   ===================================================================== */
let session = null;
const status = $("#modelStatus");
const modelReady = (async () => {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    status.textContent = "Modèle prêt · tourne sur votre appareil";
    status.classList.add("ready");
  } catch (e) {
    console.error(e);
    status.textContent = "Impossible de charger le modèle";
    status.classList.add("err");
    throw e;
  }
})();

/* =====================================================================
   2. Préparation de l'image (équivalent JS de embed() dans train_stages.py)
   Les redimensionnements reproduisent l'algorithme de Pillow (Resample.c) :
   le canvas du navigateur ne lisse pas pareil et décalait certains scores de plusieurs points.
   ===================================================================== */
function canvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

const FILTERS = {
  bicubic: { support: 2, f: (x) => { const a = -0.5; x = Math.abs(x); return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; } },
  bilinear: { support: 1, f: (x) => { x = Math.abs(x); return x < 1 ? 1 - x : 0; } },
};

// Coefficients d'un redimensionnement 1D, comme precompute_coeffs() de Pillow
function coeffs(inSize, outSize, filter) {
  const scale = inSize / outSize, fs = Math.max(scale, 1), support = filter.support * fs, ss = 1 / fs;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const w = [];
    let sum = 0;
    for (let x = xmin; x < xmax; x++) { const v = filter.f((x - center + 0.5) * ss); w.push(v); sum += v; }
    out.push({ xmin, w: w.map((v) => (sum ? v / sum : 0)) });
  }
  return out;
}

// img = { w, h, d: Uint8ClampedArray RGB (3 octets par pixel) }
function resizeH(img, outW, filter) {
  const k = coeffs(img.w, outW, filter), d = new Uint8ClampedArray(outW * img.h * 3);
  for (let y = 0; y < img.h; y++) for (let x = 0; x < outW; x++) {
    const { xmin, w } = k[x];
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < w.length; i++) { const o = (y * img.w + xmin + i) * 3; r += img.d[o] * w[i]; g += img.d[o + 1] * w[i]; b += img.d[o + 2] * w[i]; }
    const o = (y * outW + x) * 3;
    d[o] = Math.round(r); d[o + 1] = Math.round(g); d[o + 2] = Math.round(b);
  }
  return { w: outW, h: img.h, d };
}
function resizeV(img, outH, filter) {
  const k = coeffs(img.h, outH, filter), d = new Uint8ClampedArray(img.w * outH * 3);
  for (let y = 0; y < outH; y++) {
    const { xmin, w } = k[y];
    for (let x = 0; x < img.w; x++) {
      let r = 0, g = 0, b = 0;
      for (let i = 0; i < w.length; i++) { const o = ((xmin + i) * img.w + x) * 3; r += img.d[o] * w[i]; g += img.d[o + 1] * w[i]; b += img.d[o + 2] * w[i]; }
      const o = (y * img.w + x) * 3;
      d[o] = Math.round(r); d[o + 1] = Math.round(g); d[o + 2] = Math.round(b);
    }
  }
  return { w: img.w, h: outH, d };
}
function resize(img, w, h, filter) {
  if (img.w !== w) img = resizeH(img, w, filter);
  if (img.h !== h) img = resizeV(img, h, filter);
  return img;
}
// Image.reduce() : moyenne par blocs, utilisée par thumbnail() pour les très grandes photos
function reduce(img, fx, fy) {
  const w = Math.ceil(img.w / fx), h = Math.ceil(img.h / fy), d = new Uint8ClampedArray(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let s = 0, n = 0;
    for (let j = y * fy; j < Math.min((y + 1) * fy, img.h); j++) for (let i = x * fx; i < Math.min((x + 1) * fx, img.w); i++) { s += img.d[(j * img.w + i) * 3 + c]; n++; }
    d[(y * w + x) * 3 + c] = Math.round(s / n);
  }
  return { w, h, d };
}
// Taille calculée par Image.thumbnail() (preserve_aspect_ratio de Pillow)
function thumbSize(W, H, max) {
  if (max >= W && max >= H) return [W, H];
  const aspect = W / H;
  const pick = (n, key) => Math.max([Math.floor(n), Math.ceil(n)].sort((a, b) => key(a) - key(b))[0], 1);
  if (1 >= aspect) return [pick(max * aspect, (n) => Math.abs(aspect - n / max)), max];
  return [max, pick(max / aspect, (n) => (n === 0 ? 0 : Math.abs(aspect - max / n)))];
}

function rgbFromCanvas(c) {
  const rgba = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height).data;
  const d = new Uint8ClampedArray(c.width * c.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { d[j] = rgba[i]; d[j + 1] = rgba[i + 1]; d[j + 2] = rgba[i + 2]; }
  return { w: c.width, h: c.height, d };
}
function canvasFromRgb(img) {
  const c = canvas(img.w, img.h), ctx = c.getContext("2d"), id = ctx.createImageData(img.w, img.h);
  for (let i = 0, j = 0; j < img.d.length; i += 4, j += 3) { id.data[i] = img.d[j]; id.data[i + 1] = img.d[j + 1]; id.data[i + 2] = img.d[j + 2]; id.data[i + 3] = 255; }
  ctx.putImageData(id, 0, 0);
  return c;
}

// Pixels d'origine, sans lissage du navigateur. src : ImageBitmap, vidéo ou canvas ; crop = [x, y, w, h]
function readPixels(src, crop) {
  const [sx, sy, sw, sh] = (crop || [0, 0, src.videoWidth || src.width, src.videoHeight || src.height]).map(Math.round);
  const c = canvas(sw, sh), ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000"; // fond noir pour un PNG transparent
  ctx.fillRect(0, 0, sw, sh);
  ctx.drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh);
  return rgbFromCanvas(c);
}

async function preprocess(src, crop) {
  let img = readPixels(src, crop);
  // a) img.thumbnail((256, 256)) : bicubique, avec pré-réduction par blocs si la photo est très grande
  const [tw, th] = thumbSize(img.w, img.h, THUMB);
  if (tw !== img.w || th !== img.h) {
    const fx = Math.trunc(img.w / tw / 2) || 1, fy = Math.trunc(img.h / th / 2) || 1;
    if (fx > 1 || fy > 1) img = reduce(img, fx, fy);
    img = resize(img, tw, th, FILTERS.bicubic);
  }
  // b) pad_square : carré complété avec la moyenne (entière) des 4 coins
  const { w, h } = img, px = (x, y) => (y * w + x) * 3;
  const corners = [px(0, 0), px(w - 1, 0), px(0, h - 1), px(w - 1, h - 1)];
  const bg = [0, 1, 2].map((c) => Math.floor(corners.reduce((a, o) => a + img.d[o + c], 0) / 4));
  const s = Math.max(w, h), ox = Math.floor((s - w) / 2), oy = Math.floor((s - h) / 2);
  const sq = { w: s, h: s, d: new Uint8ClampedArray(s * s * 3) };
  for (let i = 0; i < s * s; i++) sq.d.set(bg, i * 3);
  for (let y = 0; y < h; y++) sq.d.set(img.d.subarray(y * w * 3, (y + 1) * w * 3), ((y + oy) * s + ox) * 3);
  // c) jpeg_norm : ré-encodage JPEG qualité 90
  const blob = await new Promise((r) => canvasFromRgb(sq).toBlob(r, "image/jpeg", 0.9));
  const jpg = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  img = readPixels(jpg);
  jpg.close?.();
  // d) transforms.Resize((224, 224)) : bilinéaire façon Pillow, puis ToTensor (0..1, canaux séparés)
  img = resize(img, SIZE, SIZE, FILTERS.bilinear);
  const n = SIZE * SIZE, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = img.d[3 * i] / 255;
    x[n + i] = img.d[3 * i + 1] / 255;
    x[2 * n + i] = img.d[3 * i + 2] / 255;
  }
  return new ort.Tensor("float32", x, [1, 3, SIZE, SIZE]);
}

// Décode un fichier / une URL sans gestion de couleur (comme Pillow) ; l'orientation EXIF est appliquée
async function loadBitmap(blobOrUrl) {
  const blob = typeof blobOrUrl === "string" ? await (await fetch(blobOrUrl)).blob() : blobOrUrl;
  try {
    return await createImageBitmap(blob, { colorSpaceConversion: "none", imageOrientation: "from-image" });
  } catch {
    throw new Error("Impossible de lire cette image.");
  }
}

async function analyse(src, crop) {
  await modelReady;
  const out = await session.run({ image: await preprocess(src, crop) });
  const probs = Array.from(out.probs.data);
  const score = (probs.reduce((a, p, i) => a + p * i, 0) / (probs.length - 1)) * 100; // même formule que scores()
  const top = probs.indexOf(Math.max(...probs));
  return { score, probs, stage: top + 1, stage_label: STAGES[top].label, confidence: probs[top], price: tierOf(score) };
}

/* =====================================================================
   3. Contenu de la page (grille, hero, métriques, galerie, cibles douces)
   ===================================================================== */
$("#tierRow").innerHTML = TIERS.map((t) => `
  <div class="tier" style="background:${t.color}">
    <span class="range">score ${t.lo}–${Math.min(t.hi, 100)}</span><b>${t.label}</b><p>${t.txt}</p>
  </div>`).join("");

fetch("data.json").then((r) => r.json()).then((d) => {
  DATA = d;
  startHero();
  renderSamples();
  renderStages();
});

function startHero() {
  const list = DATA.samples.map((f) => ({ f, s: DATA.reference[f].score }));
  let i = 0;
  setInterval(() => {
    i = (i + 1) % list.length;
    const { f, s } = list[i], img = $("#heroImg");
    img.style.opacity = 0;
    setTimeout(() => {
      img.src = `img/test/${f}`;
      img.style.opacity = 1;
      $("#heroScore").textContent = Math.round(s);
      $("#heroCursor").style.left = s + "%";
      $("#heroStage").textContent = STAGES[Math.min(4, Math.round(s / 25))].label;
      $("#heroPrice").textContent = tierOf(s).label;
    }, 350);
  }, 2600);
}

fetch("metrics.json").then((r) => r.json()).then((m) => {
  if (!m.photos) return;
  const vals = {
    within1: fmtPct(m.within1), exact: fmtPct(m.exact), spearman: fmtNum(m.spearman), mae: fmtNum(m.mae),
    photos: m.photos, folds: m.folds,
    date: new Date(m.date).toLocaleDateString("fr-FR", { day: "numeric", month: "long", year: "numeric" }),
  };
  document.querySelectorAll("[data-metric]").forEach((el) => { el.textContent = vals[el.dataset.metric] ?? el.textContent; });
  const ringVal = { within1: m.within1, exact: m.exact, spearman: m.spearman, mae: m.mae / 4 };
  document.querySelectorAll("[data-ring]").forEach((el) => {
    el.dataset.p = ringVal[el.dataset.ring] * 100;
    if (el.closest(".in")) el.style.setProperty("--p", el.dataset.p);
  });

  if (m.independant) {
    const ind = m.independant, o = ind.ordre;
    const v = { photos: ind.photos.toLocaleString("fr-FR"), images_analysees: ind.images_analysees.toLocaleString("fr-FR"),
      fuites_evitees: ind.fuites_evitees.toLocaleString("fr-FR"), o13: fmtPct(o["1_pas_mure < 3_trop_mure"]),
      o23: fmtPct(o["2_mure < 3_trop_mure"]), o12: fmtPct(o["1_pas_mure < 2_mure"]), cavendish: fmtPct(ind.cavendish) };
    document.querySelectorAll("[data-ind]").forEach((el) => { el.textContent = v[el.dataset.ind] ?? el.textContent; });
  }
  renderConfusion(m.confusion);
});

function renderConfusion(c) {
  const max = Math.max(...c.flat());
  let html = `<div class="h"></div>` + STAGES.map((_, j) => `<div class="h">préd. ${j + 1}</div>`).join("");
  c.forEach((row, i) => {
    html += `<div class="h">vrai ${i + 1}<br>${STAGES[i].label}</div>`;
    row.forEach((v, j) => {
      const a = v / max;
      const bg = i === j ? `rgba(63,158,82,${0.15 + a * 0.85})` : v ? `rgba(224,154,34,${0.15 + a * 0.7})` : "#f5f1e6";
      html += `<div class="c" style="background:${bg};color:${a > 0.5 ? "#fff" : "#12201a"}" title="vrai ${i + 1}, prédit ${j + 1} : ${v} photos">${v || ""}</div>`;
    });
  });
  $("#conf").innerHTML = html;
}

function renderStages() {
  const max = Math.max(...DATA.stages.map((s) => s.count));
  $("#stages").innerHTML = DATA.stages.map((s, i) => {
    const st = STAGES[i] || { label: s.folder, color: "#666", desc: "" };
    return `
    <article class="stage-card reveal">
      <div class="stage-top" style="background:${st.color}"><small>${s.folder}/</small><b>${i + 1} · ${st.label}</b></div>
      <div class="stage-imgs">${s.examples.length
        ? s.examples.map((f) => `<img loading="lazy" src="img/${s.folder}/${encodeURIComponent(f)}" alt="${st.label}">`).join("")
        : `<div class="stage-empty" style="--c:${st.color}"><span>🍌</span>Photos issues des datasets publics, non reproduites ici</div>`}</div>
      <div class="stage-foot">
        <span class="stage-count">${s.count}</span> photos
        <div class="stage-meter"><i style="width:${(s.count / max) * 100}%;background:${st.color}"></i></div>
        <p>${st.desc}</p>
      </div>
    </article>`;
  }).join("");
  observeReveal();
}

function softTargets(y, k = 5, sigma = 0.7) {
  const t = [...Array(k)].map((_, i) => Math.exp(-((i - y) ** 2) / (2 * sigma ** 2)));
  const s = t.reduce((a, b) => a + b, 0);
  return t.map((v) => v / s);
}
function renderSoft(y) {
  $("#softViz").innerHTML = softTargets(y).map((v, i) => `
    <div class="soft-bar"><small>${Math.round(v * 100)} %</small><i style="height:${v * 100}%"></i><small>S${i + 1}</small></div>`).join("");
}
renderSoft(2);
document.querySelectorAll(".soft-ctrl button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".soft-ctrl button").forEach((x) => x.classList.remove("on"));
  b.classList.add("on");
  renderSoft(+b.dataset.s);
}));

/* =====================================================================
   4. Affichage du résultat
   ===================================================================== */
function showResult(d, animate = true) {
  $("#resultEmpty").hidden = true;
  $("#resultBody").hidden = false;
  $("#rError").hidden = true;
  const s = d.score;
  $("#needle").style.transform = `rotate(${-90 + s * 1.8}deg)`;
  $("#gaugeArc").setAttribute("stroke-dasharray", `${s} 100`);
  if (animate) animateNumber($("#rScore"), s); else $("#rScore").textContent = fmtScore(s);
  const st = STAGES[d.stage - 1], badge = $("#rStage");
  badge.textContent = `Stade ${d.stage} · ${d.stage_label}`;
  badge.style.background = st.color;
  $("#rConf").textContent = `probabilité ${fmtPct(d.confidence)}`;
  const probs = $("#rProbs");
  if (probs.children.length !== d.probs.length) {
    probs.innerHTML = d.probs.map((_, i) => `
      <div class="prob"><span>${i + 1} · ${STAGES[i].label}</span>
        <div class="prob-track"><div class="prob-fill" style="background:${STAGES[i].color}"></div></div>
        <span class="prob-v"></span></div>`).join("");
  }
  requestAnimationFrame(() => [...probs.children].forEach((row, i) => {
    $(".prob-fill", row).style.width = d.probs[i] * 100 + "%";
    $(".prob-v", row).textContent = fmtPct(d.probs[i]);
  }));
  const pr = d.price;
  $("#rPriceLabel").textContent = pr.label;
  $("#rOld").textContent = euro(BASE_PRICE);
  $("#rOld").style.visibility = pr.discount ? "visible" : "hidden";
  $("#rNew").textContent = pr.discount >= 100 ? "Retiré de la vente" : euro(BASE_PRICE * (1 - pr.discount / 100));
  $("#rAdvice").textContent = pr.advice;
}

function showError(msg) {
  $("#rError").textContent = msg;
  $("#rError").hidden = false;
}

function animateNumber(el, to) {
  const from = parseFloat(el.textContent.replace(",", ".")) || 0, t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 900);
    el.textContent = fmtScore(from + (to - from) * (1 - (1 - k) ** 3));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* =====================================================================
   5. Onglets Caméra / Photo
   ===================================================================== */
document.querySelectorAll(".mode-tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".mode-tabs button").forEach((x) => x.classList.toggle("on", x === b));
  const cam = b.dataset.mode === "cam";
  $("#camPanel").hidden = !cam;
  $("#photoPanel").hidden = cam;
  if (!cam) stopCamera();
}));

/* =====================================================================
   6. Caméra en direct
   ===================================================================== */
const video = $("#video"), frozen = $("#frozen");
let stream = null, facing = "environment", running = false, frozenNow = false, smooth = null, camWanted = false;

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    return showError("Caméra indisponible : ouvrez le site en https:// (ou localhost) dans un navigateur récent.");
  }
  try {
    stopCamera(true);
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    $("#camStart").hidden = true;
    $("#camActions").hidden = false;
    $("#camLive").hidden = false;
    frozen.hidden = true;
    frozenNow = false;
    $("#snapBtn").textContent = "⏸ Figer";
    video.style.transform = facing === "user" ? "scaleX(-1)" : "";
    smooth = null;
    camWanted = true;
    running = true;
    $("#result").classList.add("live");
    loop();
  } catch (e) {
    showError(e.name === "NotAllowedError"
      ? "Accès à la caméra refusé. Autorisez-le dans les réglages du navigateur, puis réessayez."
      : "Impossible d'ouvrir la caméra : " + e.message);
  }
}

// keep = true : pause temporaire (écran verrouillé, onglet caché), la caméra reprendra toute seule
function stopCamera(keep = false) {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("#result").classList.remove("live");
  if (!keep) {
    camWanted = false;
    $("#camStart").hidden = false;
    $("#camActions").hidden = true;
    $("#camLive").hidden = true;
    frozen.hidden = true;
  }
}

// Zone analysée = le carré du viseur (inset 12 % de la vue carrée affichée en object-fit: cover)
function viewfinderCrop() {
  const vw = video.videoWidth, vh = video.videoHeight, side = Math.min(vw, vh);
  const inner = side * 0.76;
  return [(vw - inner) / 2, (vh - inner) / 2, inner, inner];
}

async function loop() {
  while (running) {
    if (!frozenNow && video.readyState >= 2) {
      try {
        const d = await analyse(video, viewfinderCrop());
        // lissage : évite que le score saute à chaque image
        smooth = smooth ? smooth.map((p, i) => 0.6 * p + 0.4 * d.probs[i]) : d.probs;
        const score = (smooth.reduce((a, p, i) => a + p * i, 0) / 4) * 100;
        const top = smooth.indexOf(Math.max(...smooth));
        const r = { score, probs: smooth, stage: top + 1, stage_label: STAGES[top].label, confidence: smooth[top], price: tierOf(score) };
        if (!running || frozenNow) continue;
        showResult(r, false);
        $("#liveScore").textContent = Math.round(score);
        $("#liveStage").textContent = `${r.stage_label} · ${r.price.label}`;
      } catch (e) {
        console.error(e);
        await sleep(500);
      }
    }
    await sleep(120);
  }
}

$("#camBtn").addEventListener("click", startCamera);
$("#flipBtn").addEventListener("click", () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); });
$("#snapBtn").addEventListener("click", () => {
  frozenNow = !frozenNow;
  if (frozenNow) {
    frozen.width = video.videoWidth;
    frozen.height = video.videoHeight;
    frozen.getContext("2d").drawImage(video, 0, 0);
    frozen.style.transform = video.style.transform;
    frozen.hidden = false;
    $("#snapBtn").textContent = "▶ Reprendre";
  } else {
    frozen.hidden = true;
    smooth = null;
    $("#snapBtn").textContent = "⏸ Figer";
  }
});
document.addEventListener("visibilitychange", () => {
  if (!camWanted) return;
  if (document.hidden) stopCamera(true);
  else if (!stream) startCamera();
});

/* =====================================================================
   7. Photo : fichier ou exemple
   ===================================================================== */
const drop = $("#drop"), input = $("#fileInput"), preview = $("#preview");

function renderSamples() {
  $("#samples").innerHTML = DATA.samples.map((f, i) => `
    <button data-f="${f}" title="${f}"><span>${i + 1}</span><img src="img/test/${f}" alt="${f}"></button>`).join("");
  document.querySelectorAll("#samples button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#samples button").forEach((x) => x.classList.toggle("on", x === b));
    runPhoto(`img/test/${b.dataset.f}`);
  }));
}

input.addEventListener("change", () => input.files[0] && useFile(input.files[0]));
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => ev.dataTransfer.files[0] && useFile(ev.dataTransfer.files[0]));

function useFile(file) {
  document.querySelectorAll("#samples button").forEach((x) => x.classList.remove("on"));
  if (!file.type.startsWith("image/")) return showError("Ce fichier n'est pas une image.");
  runPhoto(URL.createObjectURL(file), file);
}

async function runPhoto(url, file) {
  stopCamera();
  preview.src = url;
  preview.hidden = false;
  $("#dropInner").hidden = true;
  $("#scanning").hidden = false;
  $("#rError").hidden = true;
  try {
    const img = await loadBitmap(file || url);
    const [d] = await Promise.all([analyse(img), sleep(600)]);
    img.close?.();
    showResult(d);
  } catch (e) {
    showError(e.message || "Erreur pendant l'analyse.");
  } finally {
    $("#scanning").hidden = true;
  }
}

/* =====================================================================
   8. Défi de classement
   ===================================================================== */
$("#rankBtn").addEventListener("click", async () => {
  const btn = $("#rankBtn");
  btn.disabled = true;
  btn.textContent = "Analyse en cours…";
  $("#rankVerdict").textContent = "";
  const shuffled = [...DATA.samples].sort(() => Math.random() - 0.5);
  const track = $("#rankTrack");
  track.innerHTML = shuffled.map((f) => `<div class="rank-item" data-f="${f}"><img src="img/test/${f}" alt=""><b>…</b><small>${f}</small></div>`).join("");
  const results = [];
  try {
    for (const f of shuffled) {
      const d = await analyse(await loadBitmap(`img/test/${f}`));
      results.push({ f, s: d.score });
      $(`.rank-item[data-f="${f}"] b`, track).textContent = fmtScore(d.score);
      await sleep(120);
    }
  } catch (e) {
    $("#rankVerdict").textContent = "Erreur : " + e.message;
    btn.disabled = false;
    btn.textContent = "Relancer";
    return;
  }
  await sleep(500);
  results.sort((a, b) => a.s - b.s);
  let ok = 0;
  track.innerHTML = results.map((r, i) => {
    const truth = DATA.samples.indexOf(r.f), good = truth === i;
    ok += good;
    return `<div class="rank-item"><img src="img/test/${r.f}" alt=""><b>${fmtScore(r.s)}</b><small>${r.f}</small><br>
      <span class="tag ${good ? "ok" : "ko"}">${good ? "bien placée" : `devrait être n°${truth + 1}`}</span></div>`;
  }).join("");
  $("#rankVerdict").textContent = ok === results.length
    ? `🎉 ${ok}/${results.length} : classement parfait, de la plus verte à la plus pourrie.`
    : `${ok}/${results.length} bananes à la bonne place.`;
  btn.disabled = false;
  btn.textContent = "Relancer";
});

/* =====================================================================
   9. Apparition au scroll
   ===================================================================== */
function observeReveal() {
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    e.target.classList.add("in");
    e.target.querySelectorAll("[data-p]").forEach((r) => r.style.setProperty("--p", r.dataset.p));
    io.unobserve(e.target);
  }), { threshold: 0.15 });
  document.querySelectorAll(".card, .step, .tech-card, .kpi, .conf-card, .read-card, .rm-item, .doc-step, .stage-card, .tier-row, .pipeline")
    .forEach((el) => { if (!el.classList.contains("in")) { el.classList.add("reveal"); io.observe(el); } });
}
observeReveal();

// Outil de vérification : compare les scores du navigateur à ceux de Python (console : await compareWithPython())
window.compareWithPython = async () => {
  const rows = [];
  for (const f of DATA.samples) {
    const d = await analyse(await loadBitmap(`img/test/${f}`));
    rows.push({ photo: f, python: DATA.reference[f].score, navigateur: +d.score.toFixed(1), ecart: +(d.score - DATA.reference[f].score).toFixed(1) });
  }
  console.table(rows);
  return rows;
};
