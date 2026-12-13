import { routes } from "./pipeline.js";

const body = document.getElementById("live-body");
const status = document.getElementById("live-status");
const panel = document.getElementById("live");
const names = { vector: "Vector", bm25: "BM25", hybrid: "Hybrid", pageindex: "PageIndex" };
const measures = { vector: "Similarity", bm25: "Keyword", hybrid: "RRF", pageindex: "Structure" };
let lastStage;

function el(tag, text, cls) {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (text != null) item.textContent = text;
  return item;
}

function section(title, note) {
  const block = el("section", null, "live-block");
  const heading = el("header");
  heading.append(el("h3", title), el("small", note));
  block.append(heading);
  return block;
}

function disclosure(title, content, cls = "") {
  const detail = el("details", null, cls);
  detail.append(el("summary", title), el("p", content));
  return detail;
}

function chunkCard(hit) {
  const title = hit.rank ? "#" + hit.rank + " · " + hit.score.toPrecision(4) : "Page " + hit.page_number;
  const card = disclosure(title, hit.text, "chunk-card");
  card.title = hit.source + " · Page " + hit.page_number;
  const label = el("small", hit.chunk_id || hit.source);
  card.firstChild.append(label);
  card.firstChild.append(el("span", hit.text.slice(0, 94)));
  return card;
}

function vectors(preview) {
  const sectionEl = section("Embedding space", preview.dimensions + " dimensions · FAISS");
  const bars = el("div", null, "vector-bars");
  const picker = el("select");
  picker.setAttribute("aria-label", "Inspect embedding for chunk");
  preview.samples.forEach((sample, i) => picker.append(new Option(sample.chunk_id, i)));
  const numbers = disclosure("First 40 dimensions", "");
  function draw() {
    const values = preview.vectors[Number(picker.value)];
    bars.replaceChildren();
    const peak = Math.max(0.000001, ...values.map(Math.abs));
    for (const [i, value] of values.entries()) {
      const bar = el("i");
      bar.style.setProperty("--magnitude", Math.abs(value) / peak * 47 + "%");
      bar.dataset.sign = value < 0 ? "negative" : "positive";
      bar.title = "Dimension " + (i + 1) + " · " + value.toFixed(6);
      bars.append(bar);
    }
    numbers.lastChild.textContent = values.map(v => v.toFixed(5)).join("  ");
  }
  picker.onchange = draw;
  draw();
  sectionEl.append(picker, bars, numbers);
  return sectionEl;
}

function connections(merge, attempt) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 400 48");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("conduits");
  Object.keys(names).forEach((name, i) => {
    const x = 50 + 100 * i;
    const from = merge ? x : 200;
    const to = merge ? 200 : x;
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M" + from + " 0 C" + from + " 25 " + to + " 18 " + to + " 46");
    path.setAttribute("pathLength", "100");
    path.dataset.engine = name;
    if (merge && name === attempt?.selected) path.classList.add("winner");
    svg.append(path);
    if (attempt && (!merge || attempt.results[name])) {
      const pulse = path.cloneNode();
      pulse.classList.add("pulse");
      svg.append(pulse);
    }
    if (!merge || i === 3) {
      const arrow = document.createElementNS(ns, "path");
      arrow.setAttribute("d", "M" + (to - 4) + " 39 l4 7 4 -7");
      svg.append(arrow);
    }
  });
  return svg;
}

function writeStatus(label, phase) {
  panel.dataset.phase = phase;
  status.textContent = label;
}

function lanes(attempt) {
  const area = el("div", null, "route-map");
  const row = el("div", null, "route-grid");
  const results = el("div", null, "route-results");
  const buttons = [];
  function inspect(name) {
    for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.engine === name));
    const data = attempt?.results[name];
    results.replaceChildren();
    if (!data) return;
    const block = section(names[name] + " results", measures[name] + " score · ranked");
    if (data.error || !data.hits.length) block.append(el("p", data.error || "No matches for this query."));
    for (const hit of data.hits) block.append(chunkCard(hit));
    results.append(block);
  }
  for (const [name, title] of Object.entries(names)) {
    const data = attempt?.results[name];
    const branch = el("button", null, "lane");
    branch.type = "button";
    branch.dataset.engine = name;
    branch.disabled = !data;
    branch.dataset.selected = String(name === attempt?.selected);
    const top = data?.hits[0];
    const detail = data ? data.error || (top ? "#" + top.rank + " · " + top.score.toPrecision(4) : "No hits") : measures[name];
    branch.append(el("strong", title), el("span", detail));
    branch.addEventListener("click", () => inspect(name));
    buttons.push(branch);
    row.append(branch);
  }
  area.append(connections(false, attempt), row, connections(true, attempt), results);
  if (attempt?.selected) inspect(attempt.selected);
  return area;
}

export function indexing(progress, state) {
  const stage = progress.stage;
  if (stage === "failed") {
    lastStage = null;
    writeStatus("Indexing failed", "failed");
    body.replaceChildren(el("p", progress.error || "Check the document library for details."));
    if (state.files.length) {
      const back = el("button", "Show previous index", "outline-button");
      back.onclick = () => restore(state);
      body.append(back);
    }
    return;
  }
  const preview = progress.preview || (stage === "ready" ? state.preview : {}) || {};
  const labels = {
    upload: "Uploading files", parse: "Extracting text", chunk: "Splitting text",
    vector: "Generating embeddings", bm25: "Building BM25", pageindex: "Building PageIndex",
    ready: "Waiting for User Query", empty: "Awaiting documents",
  };
  writeStatus(labels[stage], stage);
  const marker = stage + (progress.filename || "");
  if (marker === lastStage && stage !== "ready") return;
  lastStage = marker;
  body.replaceChildren();
  const files = stage === "ready" ? state.files : state.pending;
  const docs = section("Document intake", files.length ? files.length + (files.length === 1 ? " file" : " files") : "PDF · DOCX · TXT");
  if (stage === "empty" || stage === "upload") {
    docs.append(el("p", stage === "empty" ? "Index documents from the library to explore their chunks and vectors." : "Sending documents to the indexer…"));
  } else {
    for (const file of files) {
      const sheet = el("div", null, "paper");
      sheet.append(el("b", file.name.split(".").pop().toUpperCase()), el("span", file.name));
      docs.append(sheet);
    }
    for (const excerpt of progress.excerpts || []) docs.append(el("p", excerpt.text));
  }
  body.append(docs);
  if (stage === "empty") {
    const preview = el("div", null, "pipeline-outline");
    for (const [type, name] of [["sheet", "Extract text"], ["pieces", "Split chunks"], ["matrix", "Embed"], ["store", "Index"]]) {
      const node = el("div");
      const icon = el("span", null, type);
      for (let i = 0; i < 3; i++) icon.append(el("i"));
      node.append(icon, el("small", name));
      preview.append(node);
    }
    body.append(preview);
  }
  if (preview.samples?.length) {
    const chunks = section("Text chunks", "Sample of " + (progress.chunks ?? state.chunks));
    const stack = el("div", null, "chunk-stack");
    for (const sample of preview.samples) stack.append(chunkCard(sample));
    chunks.append(stack);
    body.append(chunks);
  }
  if (preview.vectors?.length) body.append(vectors(preview));
  else if (stage === "vector") body.append(section("Encoding chunks", "Embedding model active"));
  const waiting = section("Retrieval engines", stage === "ready" ? "Waiting for a query" : "Standby");
  waiting.append(lanes());
  body.append(waiting);
  body.scrollTop = 0;
}

export function queryView(query, attempts = [], answer = null, error = "") {
  lastStage = null;
  let index = attempts.length - 1;
  function show() {
    const attempt = attempts[index];
    const failed = error || attempt?.outcome === "error";
    const label = failed ? "Query failed" : answer ? (attempt?.outcome === "fallback" ? "Fallback answer" : "Answer ready")
      : attempt?.context ? "Generating answer" : attempt?.grade === "inadequate" ? "Checking context"
      : attempt?.selected ? "Checking relevance" : attempt ? "Retrieving passages" : "Submitting query";
    writeStatus(label, failed ? "failed" : answer ? "complete" : "running");
    const prompt = section("Query", "Attempt " + (attempt?.attempt || 1));
    prompt.append(el("p", attempt?.query ?? query, "query-text"));
    if (attempts.length > 1) {
      const select = el("select");
      select.setAttribute("aria-label", "Retrieval attempt");
      attempts.forEach((item, i) => select.append(new Option("Attempt " + item.attempt, i)));
      select.value = index;
      select.onchange = () => { index = Number(select.value); show(); };
      prompt.append(select);
    }
    body.replaceChildren(prompt, lanes(attempt));
    if (attempt?.selected) {
      const why = section("Why This Strategy Was Selected", routes[attempt.selected]);
      why.append(el("p", attempt.reason), el("small", "Router confidence " + Math.round(attempt.confidence * 100) +
        "% · Each engine uses its own score scale. Routing happens before scoring."));
      if (attempt.grade_reason) why.append(el("p", attempt.grade_reason));
      body.append(why);
    }
    if (attempt?.context) {
      const context = section("Context assembly", attempt.context.length + " characters");
      const inputs = el("div", null, "context-inputs");
      for (const match of attempt.context.matchAll(/^\[Chunk (\d+)\] \(Source: .+?, Page: (\d+)\)/gm)) {
        const chip = el("span", "Chunk " + match[1] + " · p. " + match[2]);
        chip.style.animationDelay = inputs.childElementCount * 75 + "ms";
        inputs.append(chip);
      }
      if (inputs.childElementCount) context.append(inputs);
      context.append(disclosure("Inspect model context", attempt.context));
      body.append(context);
    }
    if (error) body.append(el("p", error));
    else if (answer && index === attempts.length - 1) {
      const output = section(attempt?.outcome === "fallback" ? "Fallback" : "Model output", failed ? "Failed" : "Complete");
      const content = el("div", answer.content, "answer-preview");
      if (answer.html) content.innerHTML = answer.html;
      output.append(content);
      body.append(output);
    } else if (attempt?.context) body.append(section("Language model", "Generating…"));
    body.scrollTop = 0;
  }
  show();
}

export function restore(state) {
  const message = state.messages.at(-1);
  if (message?.metrics?.attempts?.length) queryView(message.query, message.metrics.attempts, message);
  else indexing({stage: state.files.length ? "ready" : "empty"}, state);
}
