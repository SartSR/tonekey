"use strict";

// Python side: class Api in app.py. Requests are numbered; receive() ignores
// everything that does not belong to the latest one.

const SENTENCE_PAUSE_MS = 150; // after the end of a sentence or a paste
const PAUSE_MS = 1500;         // in the middle of a sentence
const SENTENCE_END = /(?:[.!?…]["'”»)\]]*[^\S\n]*|\n\s*)$/;
const SAVE_PAUSE_MS = 300;
const MAX_CHARS = 5000; // as in app.py
const CHECK_MS = 10000; // how often to look for Ollama while the window is in use
const NAMES = { uk: "Ukrainian", pl: "Polish", en: "English", de: "German" };
const $ = (id) => document.getElementById(id);
const input = $("input"), output = $("output"), src = $("src"), tgt = $("tgt"), model = $("model");

let api = null;
let requestId = 0;
let timer = 0;
let effectiveSrc = null; // the chosen or the last detected source language
let lastSrc = "auto";    // values before the current change of a select
let lastTgt = tgt.value;
let preferredModel = ""; // the user's own choice; the selected one may be a substitute
let blocked = false;     // the notice is shown: no Ollama or no model
let running = false;     // a translation has no final answer yet
let runningText = "";    // what it translates
let waiting = false;     // translate again when it ends: the text has grown
let saveTimer = 0;

const checked = (name) => document.querySelector(`input[name="${name}"]:checked`).value;

function saveSettings() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => api?.save_settings({
    src: src.value,
    tgt: tgt.value,
    style: checked("style"),
    gender: checked("gender") || null,
    model: preferredModel,
    // The page size, not the window size: the latter includes the title bar on macOS.
    width: window.innerWidth,
    height: window.innerHeight,
  }), SAVE_PAUSE_MS);
}

function setStatus(text, warning = false) {
  $("status").textContent = text;
  $("status").classList.toggle("warning", warning);
}

function showDetected(code) {
  const auto = src.options[0];
  auto.textContent = src.value === "auto" && code ? `Detected: ${NAMES[code]}` : "Detect language";
}

function setTarget(code) {
  tgt.value = lastTgt = code;
  $("gender").hidden = code === "en" || code === "de"; // their verbs do not show the author's gender
}

function setOutput(text) {
  output.textContent = text;
  $("copy").hidden = !text;
}

function refreshInput() {
  $("clear").hidden = !input.value;
  $("count").textContent = input.value.length > 1000 ? `${input.value.length} characters` : "";
}

/** Drop the running request, if any. */
function stop() {
  clearTimeout(timer);
  if (api && requestId) api.cancel(requestId);
  requestId += 1; // late answers become outdated
  running = waiting = false;
  output.setAttribute("aria-busy", "false");
}

function translateNow() {
  stop();
  if (!api) return;
  if (!input.value.trim()) {
    setOutput("");
    setStatus("");
    return;
  }
  if (!model.value) { // nothing to translate with; the notice says what to do
    setOutput("");
    setStatus("");
    return;
  }
  running = true;
  runningText = input.value;
  output.setAttribute("aria-busy", "true");
  setStatus("Translating…");
  api.translate({
    id: requestId,
    text: input.value,
    src: src.value,
    tgt: tgt.value,
    previous: effectiveSrc,
    style: checked("style"),
    gender: checked("gender") || null,
    model: model.value,
  });
}

/** Typing on does not stop the running translation: its sentences are still needed. */
function translateSoon(atOnce) {
  clearTimeout(timer);
  waiting = false;
  if (!input.value.trim()) {
    translateNow();
    return;
  }
  timer = setTimeout(() => {
    if (running && input.value.startsWith(runningText)) waiting = true;
    else translateNow();
  }, atOnce ? SENTENCE_PAUSE_MS : PAUSE_MS);
}

window.receive = (event) => {
  if (event.id !== requestId) return;
  if (event.kind === "started") {
    effectiveSrc = event.src;
    showDetected(event.src);
    setTarget(event.tgt);
    output.lang = event.tgt;
  } else if (event.kind === "text") {
    output.setAttribute("aria-busy", "false");
    setOutput(event.text);
  } else {
    running = false;
    output.setAttribute("aria-busy", "false");
    setOutput(event.kind === "done" ? event.text : "");
    const warning = event.kind === "done" ? event.warning : event.message;
    setStatus(event.kind === "done" && warning ? `Check the translation: ${warning}` : warning, Boolean(warning));
    if (waiting) translateNow();
    else if (event.kind === "error") refreshModels(); // Ollama may have been closed, or the model removed
  }
};

input.addEventListener("input", (event) => {
  refreshInput();
  const kind = event.inputType || "";
  const typed = input.value.slice(0, input.selectionEnd);
  translateSoon(/^insertFrom(Paste|Drop)/.test(kind) || (kind.startsWith("insert") && SENTENCE_END.test(typed)));
});

src.addEventListener("change", () => {
  if (src.value === tgt.value) setTarget(lastSrc !== "auto" ? lastSrc : effectiveSrc !== src.value && effectiveSrc
    ? effectiveSrc : src.value === "uk" ? "en" : "uk");
  if (src.value !== "auto") effectiveSrc = src.value;
  lastSrc = src.value;
  showDetected(null);
  translateNow();
});

tgt.addEventListener("change", () => {
  if (tgt.value === src.value) {
    src.value = lastSrc = effectiveSrc = lastTgt;
  }
  setTarget(tgt.value);
  translateNow();
});

$("swap").addEventListener("click", () => {
  const from = effectiveSrc || (tgt.value === "uk" ? "en" : "uk");
  const to = tgt.value;
  const translated = output.getAttribute("aria-busy") === "false" ? output.textContent : "";
  if (src.value !== "auto") src.value = lastSrc = to;
  effectiveSrc = to;
  showDetected(to);
  setTarget(from);
  if (translated) {
    input.value = translated;
    refreshInput();
  }
  translateNow();
  input.focus();
});

$("clear").addEventListener("click", () => {
  input.value = "";
  refreshInput();
  translateNow();
  input.focus();
});

$("notice-copy").addEventListener("click", async () => {
  await api.copy($("notice-command").textContent);
  $("notice-copy").textContent = "Copied";
  setTimeout(() => { $("notice-copy").textContent = "Copy"; }, 1500);
});

let copyTimer = 0;
$("copy").addEventListener("click", async () => {
  await api.copy(output.textContent);
  $("copy").textContent = "Copied";
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { $("copy").textContent = "Copy"; }, 1500);
});

$("style").addEventListener("change", translateNow);
$("gender").addEventListener("change", translateNow);

function showNotice(text, command) {
  $("notice").hidden = !text;
  $("notice-text").textContent = text;
  $("notice-command").textContent = command;
  $("notice-command").hidden = $("notice-copy").hidden = !command;
}

/** Fill the list from Ollama. Returns true if there is a model to start using. */
async function refreshModels() {
  const before = model.value, asked = preferredModel;
  const { models, selected, notice, command } = await api.models(asked);
  if (asked !== preferredModel) return false; // the user chose another model meanwhile
  const shown = Array.from(model.options, (option) => option.value);
  if (models.join("\n") !== shown.join("\n")) {
    model.replaceChildren(...models.map((name) => new Option(name, name)));
  }
  model.value = selected;
  model.disabled = !models.length;
  showNotice(notice, command);
  if (!models.length) setStatus(""); // an older error, e.g. "Ollama is off", is no longer true
  const recovered = blocked && !notice;
  blocked = Boolean(notice);
  // A running translation needs no second start: it ends by itself, with an error if Ollama is gone.
  return !blocked && !running && (recovered || selected !== before);
}

async function checkModels() {
  if (await refreshModels()) useModel();
}

function useModel() {
  if (input.value.trim()) translateNow(); // loads the model as well
  else loadModel();
}

async function loadModel() {
  const chosen = model.value;
  if (!input.value.trim()) setStatus("Loading the model…");
  const error = await api.load_model(chosen);
  if (chosen === model.value && !input.value.trim()) setStatus(error, Boolean(error));
}

model.addEventListener("change", () => {
  preferredModel = model.value;
  useModel();
});

// Speech: class Speech in speech.py sends its state; recognized pieces arrive while it keeps listening.
const mic = $("mic");
const MIC_LABELS = { idle: "Speak", downloading: "Stop the download", listening: "Stop listening", stopping: "Finishing…" };

function setMic(state, note = "", warning = false) {
  mic.dataset.state = state;
  mic.title = MIC_LABELS[state];
  mic.setAttribute("aria-label", MIC_LABELS[state]);
  mic.disabled = state === "stopping";
  $("speech-note").textContent = note;
  $("speech-note").classList.toggle("warning", warning);
  $("speech-download").hidden = true;
}

function stopSpeech() {
  setMic("stopping");
  api.stop_speech();
}

/** Put a recognized piece at the cursor, as if it was typed. */
function insertSpeech(text) {
  const at = input.selectionEnd, before = input.value.slice(0, at), after = input.value.slice(at);
  const piece = (/\S$/.test(before) ? " " : "") + text + (/^\S/.test(after) ? " " : "");
  if (input.value.length + piece.length > MAX_CHARS) {
    stopSpeech();
    $("speech-note").textContent = `The text is full: ${MAX_CHARS} characters. Clear it to go on.`;
    return;
  }
  input.setRangeText(piece, at, at, "end");
  if (!after) input.scrollTop = input.scrollHeight;
  refreshInput();
  translateSoon(true);
}

window.receiveSpeech = (event) => {
  if (event.state === "text") {
    insertSpeech(event.text);
  } else if (event.state === "missing") {
    setMic("idle", `Speech needs a model: ${event.gigabytes} GB, once.`);
    $("speech-download").hidden = false;
  } else if (event.state === "downloading") {
    if (mic.dataset.state === "stopping") return;
    const percent = Math.floor(event.progress * 100);
    setMic("downloading", `Downloading the speech model: ${percent}%`);
    mic.style.setProperty("--progress", event.progress * 100);
  } else if (event.state === "listening") {
    if (mic.dataset.state !== "stopping") setMic("listening", event.message || "Listening…", Boolean(event.message));
  } else {
    setMic("idle", event.message || (mic.dataset.state === "stopping" ? $("speech-note").textContent : ""));
  }
};

mic.addEventListener("click", () => {
  if (!api) return;
  if (mic.dataset.state === "idle") api.start_speech();
  else stopSpeech();
});

$("speech-download").addEventListener("click", () => {
  setMic("downloading");
  api.download_speech();
});

for (const id of ["src", "tgt", "swap", "style", "gender", "model"]) {
  $(id).addEventListener(id === "swap" ? "click" : "change", saveSettings);
}
window.addEventListener("resize", saveSettings);

// A link or file dropped on the window would open instead of this page, and could then
// call Python. Only text, and only into the input, may be dropped.
for (const type of ["dragover", "drop"]) {
  document.addEventListener(type, (event) => {
    if (event.target === input && !event.dataTransfer?.types.includes("Files")) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "none";
  });
}

async function start() {
  const bridge = window.pywebview.api;
  const saved = await bridge.settings();
  src.value = lastSrc = saved.src;
  if (saved.src !== "auto") effectiveSrc = saved.src;
  setTarget(saved.tgt);
  document.querySelector(`input[name="style"][value="${saved.style}"]`).checked = true;
  document.querySelector(`input[name="gender"][value="${saved.gender ?? ""}"]`).checked = true;
  preferredModel = saved.model;
  api = bridge;
  await checkModels();
  document.body.dataset.ready = "yes"; // the self-test waits for it
  // Models may be installed or removed while the window is open.
  window.addEventListener("focus", checkModels);
  // Not in the background: that would only cost battery, and "focus" checks at once.
  setInterval(() => { if (document.hasFocus()) checkModels(); }, CHECK_MS);
}

setTarget(tgt.value);
refreshInput();
if (window.pywebview?.api?.translate) start();
else window.addEventListener("pywebviewready", start);
