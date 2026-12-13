import { indexing, queryView, restore } from "./explorer.js";
import { createRetrievalPath, renderIndexProgress, routes, watchIndexProgress } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const state = { files: [], chunks: 0, messages: [], pending: [], keyConfigured: false, busy: false };
const options = { apiKey: "", model: "", chunkSize: 500, chunkOverlap: 100, topK: 5, models: {} };
const compact = matchMedia("(max-width: 880px)");
let libraryOpen = false;
let inspectorTrigger = null;
let disposeGraph = null;
let toastTimer;

function make(tag, content, className) {
  const element = document.createElement(tag);
  if (content != null) element.textContent = content;
  if (className) element.className = className;
  return element;
}

async function api(path, method = "GET", data) {
  const init = { method, cache: "no-store" };
  if (data instanceof FormData) init.body = data;
  else if (data !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(data);
  }
  const response = await fetch("/api" + path, init);
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    const detail = Array.isArray(result.detail)
      ? result.detail.map((issue) => issue.loc.slice(1).join(" → ") + " " + issue.msg).join(". ")
      : result.detail;
    throw new Error(detail || "The request failed. Check that the local server is running.");
  }
  return response.json();
}

function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4600);
}

function status(id, message, isError = false) {
  const element = $(id);
  element.textContent = message;
  element.hidden = !message;
  element.classList.toggle("error", isError);
}

function setBusy(busy) {
  state.busy = busy;
  for (const id of ["index-files", "clear-library", "new-chat", "send", "run-evaluation", "generate-ground-truth"]) {
    $(id).disabled = busy;
  }
}

function credentials() {
  return { api_key: options.apiKey, model: options.model };
}

function showLibrary() {
  if (compact.matches) {
    libraryOpen = true;
    renderLibraryVisibility();
    $("library").scrollIntoView({ block: "start", behavior: "smooth" });
  }
  $("file-input").focus();
}

function renderLibraryVisibility() {
  $("toggle-library").hidden = !compact.matches;
  $("library").classList.toggle("open", libraryOpen);
  $("toggle-library").setAttribute("aria-expanded", String(libraryOpen));
  $("toggle-library").textContent = libraryOpen ? "Hide documents" : "Documents";
}

function closePath(restoreFocus = false) {
  if ($("path-inspector").open) $("path-inspector").close();
  disposeGraph?.();
  disposeGraph = null;
  $("path-content").replaceChildren();
  if (inspectorTrigger) {
    inspectorTrigger.setAttribute("aria-expanded", "false");
    if (restoreFocus && inspectorTrigger.isConnected) inspectorTrigger.focus();
  }
  inspectorTrigger = null;
}

function openPath(steps, trigger) {
  closePath();
  inspectorTrigger = trigger;
  trigger.setAttribute("aria-expanded", "true");
  $("path-inspector").showModal();
  disposeGraph = createRetrievalPath(steps, $("path-content"));
}

function switchView(view) {
  if (view !== "chat") closePath();
  $("chat-view").hidden = view !== "chat";
  $("evaluation-view").hidden = view !== "evaluation";
  $("current-view").textContent = view === "chat" ? "Ask documents" : "Evaluation";
  for (const button of document.querySelectorAll("[data-view]")) {
    const selected = button.dataset.view === view;
    button.classList.toggle("active", selected);
    if (selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
}

function sizeLabel(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function renderFiles(id, files, queued = false) {
  const list = $(id);
  list.replaceChildren();
  list.hidden = !files.length;
  for (const [index, file] of files.entries()) {
    const row = make("li");
    const glyph = make("span", "▤", "file-glyph");
    glyph.setAttribute("aria-hidden", "true");
    const description = make("div");
    const size = sizeLabel(file.size);
    description.append(make("b", file.name), make("small", queued ? size : size + " · " + file.chunks + " chunks"));
    row.append(glyph, description);
    if (queued) {
      const remove = make("button", "×", "icon-button");
      remove.type = "button";
      remove.setAttribute("aria-label", "Remove " + file.name);
      remove.addEventListener("click", () => {
        if (state.busy) return;
        state.pending.splice(index, 1);
        renderPending();
      });
      row.append(remove);
    }
    list.append(row);
  }
}

function renderPending() {
  renderFiles("pending-files", state.pending, true);
  $("index-files").hidden = !state.pending.length;
  $("index-files").textContent = state.files.length ? "Replace indexed documents" : "Index documents";
}

function renderWorkspace() {
  const count = state.files.length;
  $("file-count").textContent = count;
  $("stat-documents").textContent = count;
  $("stat-chunks").textContent = state.chunks.toLocaleString();
  $("empty-library").hidden = Boolean(count);
  $("clear-library").hidden = !count;
  renderFiles("indexed-files", state.files);
  renderPending();
  updateConnection();
  renderMessages();
  restore(state);
}

function updateConnection() {
  const connected = state.keyConfigured || Boolean(options.apiKey);
  $("connection").textContent = connected ? "Groq key configured" : "Groq key needed";
  $("connection-dot").classList.toggle("connected", connected);
  status("composer-status", state.files.length
    ? (connected ? state.files.length + " indexed " + (state.files.length === 1 ? "document" : "documents") : "Set a Groq API key in Settings to ask questions.")
    : "Index a document to get started.");
}

function selectFiles(files) {
  if (state.busy) return;
  const incoming = Array.from(files);
  const valid = incoming.filter((file) => /.(pdf|docx|txt)$/i.test(file.name));
  const known = new Set(state.pending.map((file) => file.name));
  for (const file of valid) {
    if (!known.has(file.name)) state.pending.push(file);
    known.add(file.name);
  }
  status("upload-status", valid.length < incoming.length ? "Choose PDF, DOCX, or TXT files." : "", true);
  renderPending();
}

async function confirmAction(title, description, action) {
  $("confirm-title").textContent = title;
  $("confirm-description").textContent = description;
  $("confirm-action").textContent = action;
  const dialog = $("confirm");
  dialog.returnValue = "cancel";
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), { once: true });
    dialog.showModal();
  });
}

async function upload(event) {
  event.preventDefault();
  if (!state.pending.length || state.busy) return;
  if (state.pending.reduce((sum, file) => sum + file.size, 0) > 200 * 1024 * 1024) {
    status("upload-status", "Choose documents totaling 200 MB or less.", true);
    return;
  }
  if (state.files.length && !await confirmAction(
    "Replace indexed documents?", "This also clears the current conversation.", "Replace documents"
  )) return;
  const form = new FormData();
  for (const file of state.pending) form.append("files", file);
  form.set("chunk_size", options.chunkSize);
  form.set("chunk_overlap", options.chunkOverlap);
  const progressId = crypto.randomUUID();
  form.set("progress_id", progressId);
  const progressUrl = "/documents/progress/" + progressId;
  let latestProgress = { stage: "upload" };
  const showProgress = (progress) => {
    latestProgress = progress;
    renderIndexProgress(progress);
    if (progress.stage !== "ready") indexing(progress, state);
  };
  setBusy(true);
  status("upload-status", "");
  showProgress(latestProgress);
  const stopWatching = watchIndexProgress(() => api(progressUrl), showProgress);
  try {
    const result = await api("/documents", "POST", form);
    stopWatching();
    Object.assign(state, result, { pending: [] });
    $("evaluation-results").hidden = true;
    renderWorkspace();
    showProgress({ stage: "ready", files: result.files.length, chunks: result.chunks });
    status("upload-status", result.warnings.join(" "));
    toast("Document index is ready");
  } catch (error) {
    stopWatching();
    const lastUpdate = await api(progressUrl).catch(() => ({}));
    const failedStage = lastUpdate.failed_stage || latestProgress.failed_stage || latestProgress.stage;
    showProgress({ ...latestProgress, stage: "failed", failed_stage: failedStage, error: error.message });
    status("upload-status", error.message, true);
  } finally {
    setBusy(false);
  }
}

function messageDetails(label, entries) {
  const details = make("details");
  details.append(make("summary", label));
  for (const entry of entries) details.append(make("div", entry, "detail-item"));
  return details;
}

async function feedback(message, positive, controls) {
  for (const button of controls.querySelectorAll("button")) button.disabled = true;
  try {
    const result = await api("/chat/" + message.id + "/feedback", "POST", { positive });
    message.feedback = result.feedback;
    controls.replaceChildren(make("span", "Feedback recorded"));
  } catch (error) {
    toast(error.message);
    for (const button of controls.querySelectorAll("button")) button.disabled = false;
  }
}

function messageElement(message) {
  const row = make("article", null, "message " + message.role);
  const assistant = message.role === "assistant";
  const bubble = make("div", message.content, "bubble");
  if (assistant && message.html) bubble.innerHTML = message.html;
  row.append(make("div", assistant ? "RAGNEXUS" : "You", "message-label"), bubble);
  if (!message.metrics) return row;

  const { metrics, citations, chunks } = message;
  if (metrics.path?.length) {
    const trigger = make("button", "View retrieval path", "outline-button path-trigger");
    trigger.type = "button";
    trigger.setAttribute("aria-controls", "path-inspector");
    trigger.setAttribute("aria-haspopup", "dialog");
    trigger.setAttribute("aria-expanded", "false");
    trigger.addEventListener("click", () => {
      if (metrics.attempts?.length) queryView(message.query, metrics.attempts, message);
      openPath(metrics.path, trigger);
    });
    row.append(trigger);
  }
  const details = make("div", null, "message-details");
  if (citations.length) {
    details.append(messageDetails("Citations (" + citations.length + ")", citations.map((item) =>
      item.source + " · Page " + item.page + "\n" + item.preview
    )));
  }
  if (chunks.length) details.append(messageDetails("Retrieved passages (" + chunks.length + ")", chunks.map((item) =>
    item.metadata.source + " · Page " + item.metadata.page_number + "\n" + item.text
  )));
  if (metrics.trace.length) details.append(messageDetails("Routing and reasoning trace", metrics.trace));
  if (details.childElementCount) row.append(details);

  const footer = make("div", null, "message-footer");
  if (metrics.strategy) footer.append(make("span", routes[metrics.strategy] || metrics.strategy, "tag"));
  if (metrics.learned) footer.append(make("span", "Learned route", "tag"));
  footer.append(make("span", metrics.total_time_ms.toLocaleString() + " ms · " + chunks.length + " passages · " + metrics.retries + " retries"));
  const controls = make("div", null, "message-footer");
  if (message.feedback) controls.append(make("span", "Feedback recorded"));
  else {
    for (const [label, positive] of [["Helpful", true], ["Needs work", false]]) {
      const button = make("button", label, "outline-button");
      button.type = "button";
      button.addEventListener("click", () => feedback(message, positive, controls));
      controls.append(button);
    }
  }
  row.append(footer, controls);
  return row;
}

function renderMessages(transient = []) {
  if (inspectorTrigger) closePath();
  const messages = [...state.messages, ...transient];
  $("messages").replaceChildren(...messages.map(messageElement));
  $("welcome").hidden = Boolean(messages.length);
  $("messages").hidden = !messages.length;
  $("export").hidden = !state.messages.length;
  $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
}

function resizeComposer() {
  $("question").style.height = "auto";
  $("question").style.height = Math.min($("question").scrollHeight, 115) + "px";
}

async function ask(event) {
  event.preventDefault();
  const query = $("question").value.trim();
  if (!query || state.busy) return;
  if (!state.files.length) {
    status("composer-status", "Index a document before asking a question.", true);
    showLibrary();
    return;
  }
  if (!state.keyConfigured && !options.apiKey) {
    status("composer-status", "Add a Groq API key in Settings.", true);
    openSettings();
    return;
  }
  setBusy(true);
  status("composer-status", "Searching indexed documents…");
  const progressId = crypto.randomUUID();
  const attempts = [];
  let marker = "";
  queryView(query);
  const stopProgress = watchIndexProgress(() => api("/chat/progress/" + progressId), (update) => {
    const next = update.stage + update.attempt.attempt;
    if (next === marker) return;
    marker = next;
    attempts[update.attempt.attempt - 1] = update.attempt;
    queryView(query, attempts.filter(Boolean));
  });
  renderMessages([{ role: "user", content: query }, { role: "assistant", content: "Searching for relevant passages…" }]);
  $("question").value = "";
  resizeComposer();
  try {
    const result = await api("/chat", "POST", { ...credentials(), question: query, progress_id: progressId });
    state.messages.push(...result.messages);
    restore(state);
    updateConnection();
  } catch (error) {
    if (!$("question").value) $("question").value = query;
    queryView(query, attempts, null, error.message);
    resizeComposer();
    status("composer-status", error.message, true);
  } finally {
    stopProgress();
    renderMessages();
    setBusy(false);
  }
}

async function reset(path) {
  setBusy(true);
  try {
    Object.assign(state, await api(path, "DELETE"));
    if (path === "/documents") {
      $("evaluation-results").hidden = true;
      $("index-progress").hidden = true;
      status("upload-status", "");
    }
    $("question").value = "";
    resizeComposer();
    renderWorkspace();
    switchView("chat");
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

function populateModels(models, selected) {
  const select = $("model");
  select.replaceChildren();
  for (const [label, value] of Object.entries(models)) select.append(new Option(label, value));
  if (Array.from(select.options).some((item) => item.value === selected)) select.value = selected;
}

function openSettings() {
  $("api-key").value = options.apiKey;
  $("key-hint").textContent = state.keyConfigured
    ? "Leave blank to use the key configured on the server."
    : "A key entered here stays in this page until you reload it.";
  $("chunk-size").value = options.chunkSize;
  $("chunk-overlap").value = options.chunkOverlap;
  $("top-k").value = options.topK;
  populateModels(options.models, options.model);
  status("settings-status", "");
  $("settings").showModal();
}

async function refreshModels() {
  $("load-models").disabled = true;
  status("settings-status", "Loading model options…");
  try {
    const models = await api("/models", "POST", { api_key: $("api-key").value.trim() });
    populateModels(models, $("model").value);
    status("settings-status", "Model options updated.");
  } catch (error) {
    status("settings-status", error.message, true);
  } finally {
    $("load-models").disabled = false;
  }
}

function saveSettings(event) {
  event.preventDefault();
  const chunkSize = $("chunk-size").valueAsNumber;
  const chunkOverlap = $("chunk-overlap").valueAsNumber;
  if (chunkOverlap >= chunkSize) {
    status("settings-status", "Chunk overlap must be smaller than chunk size.", true);
    return;
  }
  Object.assign(options, {
    apiKey: $("api-key").value.trim(), model: $("model").value,
    chunkSize, chunkOverlap, topK: $("top-k").valueAsNumber,
    models: Object.fromEntries(Array.from($("model").options, (option) => [option.text, option.value])),
  });
  $("settings").close();
  updateConnection();
  toast("Settings saved");
}

function updateEvaluationMode() {
  const mode = $("evaluation-mode").value;
  $("pipeline-field").hidden = mode !== "ragas" && mode !== "deterministic";
  $("generate-field").hidden = mode !== "benchmark" && mode !== "deterministic";
}

function resultTable(columns, rows) {
  const wrapper = make("div", null, "table-wrap");
  const table = make("table");
  const header = make("tr");
  for (const name of columns) {
    const cell = make("th", name);
    cell.scope = "col";
    header.append(cell);
  }
  table.createTHead().append(header);
  const body = table.createTBody();
  for (const row of rows) {
    const item = make("tr");
    for (const value of row) item.append(make("td", value));
    body.append(item);
  }
  wrapper.append(table);
  return wrapper;
}

const formatScore = (number) => typeof number === "number" ? number.toFixed(3) : "Unavailable";
const formatPercent = (number) => typeof number === "number" ? (number * 100).toFixed(1) + "%" : "—";
const metricName = (name) => name.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());

function reportResults(mode, result) {
  const target = $("evaluation-results");
  target.replaceChildren(make("h2", "Results"));
  if (mode === "benchmark") {
    const entries = Object.entries(result.summary);
    const hasAnswers = entries.some(([, score]) => typeof score.avg_answer_correctness === "number");
    const columns = ["Strategy", "Avg. latency", "Precision@K", "Recall@K", "Fact F1"];
    if (hasAnswers) columns.push("Answer F1", "Faithfulness");
    columns.push("Ref. overlap", "Errors");

    const rows = entries.map(([route, score]) => {
      const row = [
        routes[route] || route,
        score.avg_retrieval_time_ms + " ms",
        formatPercent(score.avg_precision_at_k),
        formatPercent(score.avg_recall_at_k),
        formatPercent(score.avg_fact_f1),
      ];
      if (hasAnswers) {
        row.push(formatPercent(score.avg_answer_correctness), formatPercent(score.avg_faithfulness));
      }
      row.push(formatPercent(score.avg_ground_truth_overlap), score.error_count);
      return row;
    });

    const summaryMeta = [result.total_test_cases + " questions", result.report];
    if (result.routing_summary) {
      summaryMeta.push(
        "Adaptive router accuracy: "
        + formatPercent(result.routing_summary.accuracy)
        + " (" + result.routing_summary.correct + "/" + result.routing_summary.total_labeled + ")"
      );
    }
    target.append(make("p", summaryMeta.join(" · "), "muted"), resultTable(columns, rows));
  } else if (mode === "deterministic") {
    const meta = [(routes[result.pipeline] || result.pipeline) + " pipeline", result.num_questions + " questions"];
    if (result.routing_summary) {
      meta.push(
        "Router accuracy: "
        + formatPercent(result.routing_summary.accuracy)
        + " (" + result.routing_summary.correct + "/" + result.routing_summary.total_labeled + ")"
      );
    }
    target.append(
      make("p", meta.join(" · "), "muted"),
      resultTable(["Metric", "Score"], Object.entries(result.aggregate).map(([name, value]) => [
        metricName(name),
        typeof value === "number" ? value.toFixed(3) : (result.generate_answers ? "N/A" : "Answers disabled"),
      ]))
    );
  } else if (mode === "ragas") {
    if (result.warning) target.append(make("p", result.warning, "field-status"));
    target.append(resultTable(["Metric", "Score"], Object.entries(result.aggregate).map(([name, value]) =>
      [metricName(name), formatScore(value)]
    )));
  } else {
    const { direct_llm: direct, hybrid_rag: hybrid } = result.summary;
    const names = new Set([...Object.keys(direct), ...Object.keys(hybrid)]);
    target.append(resultTable(["Metric", "Direct LLM", "Hybrid RAG"], [
      ["Average latency", result.summary.avg_baseline_latency_ms + " ms", result.summary.avg_rag_latency_ms + " ms"],
      ...Array.from(names, (name) => [metricName(name), formatScore(direct[name]), formatScore(hybrid[name])]),
    ]));
  }
  const raw = JSON.stringify(result, null, 2);
  const details = make("details");
  details.append(make("summary", "Per-question results and report data"), make("pre", raw));
  const download = make("button", "Download JSON", "outline-button");
  download.addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([raw], { type: "application/json" }));
    const link = make("a");
    link.href = url;
    link.download = "ragnexus-" + mode + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  target.append(details, download);
  target.hidden = false;
}

async function runEvaluation(event) {
  event.preventDefault();
  if (state.busy) return;
  if (!state.files.length) {
    status("evaluation-status", "Index a document first.", true);
    showLibrary();
    return;
  }
  let cases;
  try {
    cases = JSON.parse($("test-cases").value);
    if (!Array.isArray(cases) || !cases.length) throw new Error();
  } catch {
    status("evaluation-status", "Load or enter a JSON array of test cases.", true);
    return;
  }
  const mode = $("evaluation-mode").value;
  const generateAnswers = (mode === "benchmark" || mode === "deterministic") && $("generate-answers").checked;
  if ((mode === "ragas" || mode === "comparison" || generateAnswers) && !state.keyConfigured && !options.apiKey) {
    status("evaluation-status", "Add a Groq API key in Settings.", true);
    openSettings();
    return;
  }
  setBusy(true);
  $("evaluation-results").hidden = true;
  status("evaluation-status", "Running evaluation…");
  try {
    const result = await api("/evaluation", "POST", {
      ...credentials(), mode, pipeline: $("evaluation-pipeline").value,
      top_k: options.topK, generate_answers: generateAnswers, cases,
    });
    reportResults(mode, result);
    status("evaluation-status", "Evaluation finished.");
  } catch (error) {
    status("evaluation-status", error.message, true);
  } finally {
    setBusy(false);
  }
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => switchView(button.dataset.view));
}
for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    $("question").value = button.dataset.prompt;
    resizeComposer();
    $("question").focus();
  });
}
for (const button of document.querySelectorAll("[data-close]")) {
  button.addEventListener("click", () => $(button.dataset.close).close());
}

$("toggle-library").addEventListener("click", () => {
  libraryOpen = !libraryOpen;
  renderLibraryVisibility();
});
compact.addEventListener("change", renderLibraryVisibility);
renderLibraryVisibility();
$("close-path").addEventListener("click", () => closePath(true));
$("path-inspector").addEventListener("cancel", (event) => {
  event.preventDefault();
  closePath(true);
});
$("settings-button").addEventListener("click", openSettings);
$("settings-form").addEventListener("submit", saveSettings);
$("load-models").addEventListener("click", refreshModels);
$("file-input").addEventListener("change", (event) => {
  selectFiles(event.target.files);
  event.target.value = "";
});
$("dropzone").addEventListener("dragover", (event) => {
  event.preventDefault();
  $("dropzone").classList.add("dragging");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragging"));
$("dropzone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("dropzone").classList.remove("dragging");
  selectFiles(event.dataTransfer.files);
});
$("upload-form").addEventListener("submit", upload);
$("clear-library").addEventListener("click", async () => {
  if (await confirmAction("Clear the document library?", "This removes the document index and clears the current conversation.", "Clear library")) {
    await reset("/documents");
  }
});
$("new-chat").addEventListener("click", async () => {
  if (!state.messages.length) {
    switchView("chat");
    $("question").value = "";
    resizeComposer();
    $("question").focus();
  } else if (await confirmAction("Start a new conversation?", "This clears the current chat. Your indexed documents stay available.", "Start new chat")) {
    await reset("/chat");
    $("question").focus();
  }
});
$("composer").addEventListener("submit", ask);
$("question").addEventListener("input", resizeComposer);
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

$("evaluation-mode").addEventListener("change", updateEvaluationMode);
$("evaluation-form").addEventListener("submit", runEvaluation);
$("generate-ground-truth").addEventListener("click", async () => {
  if (state.busy) return;
  if (!state.files.length) {
    status("evaluation-status", "Index a document first.", true);
    showLibrary();
    return;
  }
  setBusy(true);
  status("evaluation-status", "Generating deterministic ground truth…");
  try {
    const data = await api("/evaluation/generate", "POST", { max_per_category: 3 });
    $("test-cases").value = JSON.stringify(data.cases, null, 2);
    const breakdown = Object.entries(data.counts || {})
      .map(([cat, count]) => count + " " + (routes[cat] || cat))
      .join(", ");
    status(
      "evaluation-status",
      "Generated " + data.total + " deterministic cases" + (breakdown ? " (" + breakdown + ")." : ".")
    );
  } catch (error) {
    status("evaluation-status", error.message, true);
  } finally {
    setBusy(false);
  }
});
$("sample-cases").addEventListener("click", async () => {
  try {
    $("test-cases").value = JSON.stringify(await api("/evaluation/sample"), null, 2);
    status("evaluation-status", "Sample questions loaded.");
  } catch (error) {
    status("evaluation-status", error.message, true);
  }
});
$("dataset-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    const cases = JSON.parse(await file.text());
    if (!Array.isArray(cases) || !cases.length) throw new Error();
    $("test-cases").value = JSON.stringify(cases, null, 2);
    status("evaluation-status", cases.length + " test cases loaded.");
  } catch {
    status("evaluation-status", "Import a JSON file containing a nonempty array of test cases.", true);
  }
  event.target.value = "";
});

setBusy(true);
try {
  const data = await api("/workspace");
  Object.assign(state, { files: data.files, chunks: data.chunks, preview: data.preview, messages: data.messages, keyConfigured: data.key_configured });
  Object.assign(options, {
    models: data.models, model: data.default_model,
    chunkSize: data.chunk_size, chunkOverlap: data.chunk_overlap, topK: data.top_k,
  });
  renderWorkspace();
} catch (error) {
  $("connection").textContent = "Server unavailable";
  status("composer-status", error.message, true);
  toast("Reload the page after the local server is available.");
} finally {
  setBusy(false);
}
