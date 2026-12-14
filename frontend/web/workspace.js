import { indexing, queryView, restore } from "./explorer.js";
import { presentAnswer } from "./answers.js";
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

$("reading-mode").addEventListener("click", () => {
  const focused = $("chat-view").classList.toggle("reading");
  $("reading-mode").setAttribute("aria-pressed", String(focused));
  $("reading-mode").textContent = focused ? "Show pipeline" : "Focus mode";
});

function messageElement(message) {
  const row = make("article", null, "message " + message.role);
  const assistant = message.role === "assistant";
  const bubble = make("div", message.content, "bubble");
  if (assistant && message.html) bubble.innerHTML = message.html;
  row.append(make("div", assistant ? "RAGNEXUS" : "You", "message-label"), bubble);
  if (!message.metrics) return row;

  presentAnswer(row, bubble, message, toast);
  const { metrics, chunks } = message;
  const details = make("details", null, "message-details");
  details.append(make("summary", "Search results & routing"));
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
    details.append(trigger);
  }
  if (chunks.length) details.append(messageDetails("Retrieved passages (" + chunks.length + ")", chunks.map((item) =>
    item.metadata.source + " · Page " + item.metadata.page_number + "\n" + item.text
  )));
  if (metrics.trace.length) details.append(messageDetails("Routing and reasoning trace", metrics.trace));
  row.append(details);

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
  details.append(footer);
  const edit = make("button", "Edit question", "outline-button");
  edit.type = "button";
  edit.addEventListener("click", () => {
    const input = $("question");
    if (input.value.trim() && input.value !== message.query) {
      toast("Send or clear your current draft first.");
      return;
    }
    input.value = message.query;
    resizeComposer();
    input.focus();
  });
  const actions = make("div", null, "answer-actions");
  actions.append(edit);
  if (message.rate_limited && message.model !== "openai/gpt-oss-20b") {
    const retry = make("button", "Retry with GPT-OSS 20B", "outline-button");
    retry.type = "button";
    retry.addEventListener("click", () => {
      if (state.busy) return;
      edit.click();
      if ($("question").value !== message.query) return;
      options.model = "openai/gpt-oss-20b";
      toast("Switched to GPT-OSS 20B for this session");
      $("composer").requestSubmit();
    });
    actions.append(retry);
  }
  if (message.outcome !== "error" && message.outcome !== "fallback") actions.append(controls);
  row.append(actions);
  return row;
}

function renderMessages(transient = []) {
  if (inspectorTrigger) closePath();
  const messages = [...state.messages, ...transient];
  $("chat-scope").textContent = state.files.length === 1 ? state.files[0].name
    : state.files.length ? state.files.length + " indexed documents" : "Ask documents";
  $("messages").replaceChildren(...messages.map(messageElement));
  $("welcome").hidden = Boolean(messages.length);
  $("messages").hidden = !messages.length;
  $("export").hidden = !state.messages.length;
  const scroll = $("chat-scroll");
  const latest = $("messages").lastElementChild;
  scroll.scrollTop = scroll.scrollHeight;
  if (latest && latest.offsetHeight > scroll.clientHeight - 24) {
    scroll.scrollTop += latest.getBoundingClientRect().top - scroll.getBoundingClientRect().top - 12;
  }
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
    const pending = $("messages").querySelector(".pending-answer");
    if (pending) {
      pending.textContent = update.attempt.context ? "Writing an answer from the passages…"
        : update.attempt.grade === "inadequate" ? "Looking for stronger evidence…"
        : update.attempt.selected ? "Checking the retrieved passages…"
        : "Searching indexed documents…";
    }
    queryView(query, attempts.filter(Boolean));
  });
  renderMessages([{ role: "user", content: query }, { role: "assistant", content: "Searching for relevant passages…" }]);
  $("messages").lastElementChild.querySelector(".bubble").classList.add("pending-answer");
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
  target.replaceChildren(make("h2", "Evaluation results"));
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
    const chart = make("section", "", "benchmark-chart");
    chart.append(make("h3", "Retrieval quality by strategy"), make("p", "Scores are averaged over the same AST-generated questions. Each bar is a percentage; latency is shown alongside it.", "muted"));
    entries.forEach(([route, score]) => {
      const line = make("div", "", "benchmark-bar-row");
      const label = make("span", routes[route] || route);
      const track = make("div", "benchmark-track"); const fill = make("i");
      const value = score.avg_fact_f1;
      fill.style.width = (typeof value === "number" ? Math.max(0, Math.min(100, value * 100)) : 0) + "%";
      track.append(fill);
      line.append(label, track, make("b", formatPercent(value)), make("small", (score.avg_retrieval_time_ms ?? 0) + " ms"));
      chart.append(line);
    });
    target.append(chart);
    const caseSection = make("section", "", "eval-cases"); caseSection.append(make("h3", "Same question, four retrievers"));
    (result.results || []).forEach((item, index) => {
      const details = make("details", "", "eval-case");
      const summary = make("summary"); summary.append(make("span", String(index + 1).padStart(2, "0"), "eval-case-num"), make("span", item.question)); details.append(summary);
      const strategyRows = Object.entries(item.strategies || {}).map(([strategy, value]) => [routes[strategy] || strategy, formatPercent(value.fact_f1), formatPercent(value.recall_at_k), value.retrieval_time_ms + " ms", value.error || ""]);
      details.append(resultTable(["Retriever", "Fact F1", "Recall@K", "Latency", "Issue"], strategyRows));
      if (item.ground_truth) details.append(make("p", "Reference answer: " + item.ground_truth, "eval-reference"));
      caseSection.append(details);
    });
    target.append(caseSection);
  } else if (mode === "deterministic") {
    const meta = [(routes[result.pipeline] || result.pipeline) + " pipeline", result.num_questions + " questions"];
    if (result.routing_summary) {
      meta.push(
        "Router accuracy: "
        + formatPercent(result.routing_summary.accuracy)
        + " (" + result.routing_summary.correct + "/" + result.routing_summary.total_labeled + ")"
      );
    }
    target.append(make("p", meta.join(" · "), "muted"));
    const coverage = result.scoring_coverage || {};
    const outcomes = coverage.outcomes || {};
    const summary = make("div", "", "eval-outcome-grid");
    [["Covered", outcomes.covered || 0, "good"], ["Partial", outcomes.partial || 0, "mid"],
      ["Missed", outcomes.miss || 0, "bad"], ["Unscored", outcomes.unscored || 0, "neutral"]].forEach(([label, count, tone]) => {
      const card = make("div", "", "eval-outcome " + tone);
      card.append(make("strong", String(count)), make("span", label)); summary.append(card);
    });
    target.append(summary, make("p", `${coverage.scored_questions || 0} of ${result.num_questions} questions had usable ground truth. Scores below average only questions where that metric could be measured.`, "muted"));
    const groups = [
      ["Retrieval", ["precision_at_k", "recall_at_k", "f1_at_k", "mrr"]],
      ["Evidence coverage", ["fact_precision", "fact_recall", "fact_f1", "page_f1"]],
      ["Answer quality", ["answer_correctness", "faithfulness", "ground_truth_overlap"]],
    ];
    groups.forEach(([title, keys]) => {
      const section = make("section", "", "eval-metric-group"); section.append(make("h3", title));
      keys.filter(key => key in result.aggregate).forEach(key => {
        const value = result.aggregate[key];
        const row = make("div", "", "eval-metric");
        const label = make("div", "", "eval-metric-label");
        label.append(make("strong", metricName(key)), make("small", metricHelp[key] || "Mean score across measurable questions"));
        const valueEl = make("b", formatPercent(value));
        const bar = make("div", "eval-track"); const fill = make("i");
        fill.style.width = (typeof value === "number" ? Math.max(0, Math.min(100, value * 100)) : 0) + "%"; bar.append(fill);
        row.append(label, valueEl, bar); section.append(row);
      }); target.append(section);
    });
    const details = make("div", "eval-cases"); details.append(make("h3", "Question-by-question"));
    (result.per_question || []).forEach((item, index) => {
      const card = make("details", "", "eval-case");
      const statusText = item.outcome === "unscored" ? "Unscored" : item.outcome === "covered" ? "Covered" : item.outcome === "partial" ? "Partial" : "Miss";
      const head = make("summary"); head.append(make("span", String(index + 1).padStart(2, "0"), "eval-case-num"), make("span", item.question), make("b", statusText, "eval-badge " + (item.outcome || "unscored")));
      card.append(head, make("p", item.evaluation_note || ""));
      const metrics = Object.entries(item).filter(([key, value]) => ["precision_at_k", "recall_at_k", "f1_at_k", "mrr", "fact_f1", "page_f1", "answer_correctness", "faithfulness"].includes(key) && typeof value === "number");
      card.append(resultTable(["Metric", "Score"], metrics.map(([key, value]) => [metricName(key), formatPercent(value)])));
      if (item.expected_strategy) card.append(make("small", "Expected route: " + (routes[item.expected_strategy] || item.expected_strategy), "muted"));
      details.append(card);
    }); target.append(details);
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

const metricHelp = {
  precision_at_k: "How many retrieved chunks were relevant",
  recall_at_k: "How much of the expected evidence was found",
  f1_at_k: "Balance of retrieval precision and recall",
  mrr: "How high the first relevant result ranked",
  fact_precision: "Share of returned chunks containing expected facts",
  fact_recall: "Share of expected facts present in retrieved text",
  fact_f1: "Balance of fact precision and recall",
  page_f1: "Overlap between retrieved and expected pages",
  answer_correctness: "Token overlap with the reference answer; not semantic judging",
  faithfulness: "Share of answer content words found in retrieved text; heuristic",
  ground_truth_overlap: "Reference-answer word coverage in retrieved text",
};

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
    const data = await api("/evaluation/generate", "POST", { max_per_category: 2, max_cases: 4 });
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
