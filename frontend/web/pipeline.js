import { mountNetwork } from "./retrieval-network.js";

export const routes = { vector: "Vector", bm25: "BM25", pageindex: "PageIndex", hybrid: "Hybrid" };

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const stages = [
  ["upload", "Receive files"],
  ["parse", "Parse and clean"],
  ["chunk", "Split into chunks"],
  ["vector", "Build vector index"],
  ["bm25", "Build BM25 index"],
  ["pageindex", "Build PageIndex"],
  ["ready", "Ready to search"],
];

const count = (number, noun) => number + " " + noun + (number === 1 ? "" : "s");

export function renderIndexProgress(progress) {
  const panel = document.getElementById("index-progress");
  const list = document.getElementById("index-steps");
  const announcement = document.getElementById("index-announcement");
  const failed = progress.stage === "failed";
  const active = stages.findIndex(([id]) => id === (failed ? progress.failed_stage : progress.stage));
  panel.hidden = false;

  if (!list.children.length) {
    for (const [, title] of stages) {
      const item = element("li", null, "index-step");
      const dot = element("span", null, "index-step-dot");
      dot.setAttribute("aria-hidden", "true");
      item.append(dot, element("span", title, "index-step-title"), element("small", "", "index-step-detail"));
      list.append(item);
    }
  }

  for (const [index, item] of Array.from(list.children).entries()) {
    const done = index < active || progress.stage === "ready";
    const current = index === active && !done;
    item.dataset.status = done ? "done" : current ? (failed ? "failed" : "active") : "pending";
    if (current) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");

    let detail = "";
    if (current && failed) detail = "Stopped";
    else if (current && progress.stage === "parse") detail = progress.filename || count(progress.total, "file");
    else if (index === 2 && progress.chunks != null) detail = count(progress.chunks, "chunk");
    else if (index === 6 && done) detail = count(progress.files, "document");
    const detailNode = item.lastElementChild;
    if (detailNode.textContent !== detail) detailNode.textContent = detail;
  }

  const label = stages[active]?.[1] ?? "Indexing";
  const message = failed ? "Indexing stopped during " + label.toLowerCase() : label;
  if (announcement.textContent !== message) announcement.textContent = message;
}

export function watchIndexProgress(readProgress, render) {
  let stopped = false;
  let timer;
  async function poll() {
    try {
      const progress = await readProgress();
      if (!stopped && progress.stage) render(progress);
    } catch {
      // The upload request reports indexing or connection failures.
    } finally {
      if (!stopped) timer = setTimeout(poll, 230);
    }
  }
  timer = setTimeout(poll, 100);
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

const nodeLabels = {
  question: "Question",
  route: "Choose a retriever",
  retrieve: "Find passages",
  grade_context: "Check relevance",
  rewrite_query: "Rewrite and retry",
  generate: "Generate answer",
  verify_grounding: "Check citations",
  fallback: "Return a fallback answer",
};

function nodeCaption(step) {
  switch (step.node) {
    case "route": return routes[step.strategy] || "Route selected";
    case "retrieve": return count(step.passages.length, "passage") + (step.strategy ? " · " + routes[step.strategy] : "");
    case "grade_context": return step.grade === "relevant" ? "Enough relevant context" : "Insufficient context";
    case "rewrite_query": return "↶ Back to routing · attempt " + step.attempt;
    case "generate": return step.outcome === "error" ? "Generation failed" : step.outcome === "offline" ? "Offline output" : "Answer generated";
    case "verify_grounding": return count(step.citations, "citation");
    case "fallback": return "No sufficient context after retries";
    default: return "";
  }
}

function renderNodeDetail(step) {
  const detail = element("div", null, "path-detail");
  if (step.node === "question") {
    detail.append(element("p", step.query));
  } else if (step.node === "route") {
    detail.append(element("p", step.reason));
    if (typeof step.confidence === "number") {
      detail.append(element("small", "Router confidence: " + Math.round(step.confidence * 100) + "%"));
    }
  } else if (step.node === "retrieve") {
    if (!step.passages.length) detail.append(element("p", "No passages were returned on this attempt."));
    for (const passage of step.passages) {
      const excerpt = element("details", null, "path-passage");
      const source = passage.source + (passage.page != null ? " · Page " + passage.page : "");
      excerpt.append(element("summary", source), element("p", passage.text));
      detail.append(excerpt);
    }
  } else if (step.node === "rewrite_query") {
    detail.append(element("p", step.query || "The rewritten query is empty."));
    if (step.previous !== step.query) {
      detail.append(element("small", "Previous query: " + step.previous));
    }
  } else if (step.node === "verify_grounding") {
    detail.append(element("p", step.grounded && step.citations
      ? "The cited numbers match passages sent to the model. Check the passages for factual support."
      : "One or more references are missing, or the model gave no answer."));
  } else if (step.node === "generate") {
    detail.append(element("p", step.outcome === "error"
      ? "The configured model returned an error."
      : "The workflow used the selected passages as context for the answer."));
  } else {
    detail.append(element("p", step.reason));
  }
  return detail;
}


const routeDescriptions = {
  vector: "Searches dense embeddings for passages with similar meaning.",
  bm25: "Ranks passages by matching the words and identifiers in the question.",
  pageindex: "Looks for relevant pages and sections using the document structure.",
  hybrid: "Combines semantic and keyword retrieval using reciprocal rank fusion.",
};

export function createRetrievalPath(steps, target) {
  const graph = element("div", null, "retrieval-path");
  const toolbar = element("div", null, "path-toolbar");
  const replay = element("button", "↻ Replay path", "primary");
  const motion = element("button", null, "outline-button");
  const zoomOut = element("button", "−", "outline-button graph-icon-button");
  zoomOut.setAttribute("aria-label", "Zoom out");
  const zoomIn = element("button", "+", "outline-button graph-icon-button");
  zoomIn.setAttribute("aria-label", "Zoom in");
  const fit = element("button", "Fit graph", "outline-button");
  toolbar.append(replay, motion, zoomOut, zoomIn, fit);

  const body = element("div", null, "graph-body");
  const surface = element("div", null, "network-surface");
  surface.setAttribute("role", "group");
  surface.setAttribute("aria-label", "Interactive retrieval graph");
  const help = element("p", "Drag to move · Scroll or use + / − to zoom", "graph-help");
  const plot = element("div", null, "graph-plot");
  plot.append(surface, help);

  const inspector = element("section", null, "graph-inspector");
  const heading = element("h3", "Inspect a node");
  const jump = element("select", null, "graph-select");
  const label = element("label", "Jump to workflow step");
  label.append(jump);
  const summary = element("div", null, "graph-detail-heading");
  const details = element("div", null, "graph-detail");
  const attempts = Math.max(...steps.map((step) => step.attempt || 1));
  const status = element("p", count(attempts, "attempt"), "graph-status");
  status.setAttribute("role", "status");
  inspector.append(heading, status, label, summary, details);
  body.append(plot, inspector);
  graph.append(toolbar, body);
  target.replaceChildren(graph);

  const nodes = [];
  const links = [];
  let incoming = null;
  let position = 0;
  let prevAttempt = 1;

  for (const [index, step] of steps.entries()) {
    const attempt = step.attempt ?? 1;
    if (attempt !== prevAttempt) position = 0;
    prevAttempt = attempt;
    const direction = attempt % 2 === 1 ? 1 : -1;
    const x = direction === 1 ? position * 147 : (6 - position) * 147;
    const y = (attempt - 1) * 315;
    const node = {
      id: index, order: index, x, y, label: nodeLabels[step.node] || step.node,
      kind: step.node === "route" ? "route" : ["rewrite_query", "fallback"].includes(step.node) ? "retry" : "step",
      caption: nodeCaption(step),
      detail: () => renderNodeDetail(step),
    };
    nodes.push(node);
    jump.append(new Option((attempts > 1 ? "Attempt " + attempt + " · " : "") + node.label, String(index)));
    if (incoming) links.push({ from: incoming.id, to: node.id, kind: step.node === "route" && position === 0 ? "retry" : "main" });
    incoming = node;

    if (step.node === "route") {
      for (const [branch, [strategy, name]] of Object.entries(routes).entries()) {
        const chosen = strategy === step.strategy;
        const candidate = {
          id: "route-" + index + "-" + strategy, order: index,
          x: x + (branch - 1.5) * 82, y: y - 112 - (branch % 2) * 38,
          label: name, kind: chosen ? "chosen" : "alternate",
          caption: chosen ? "Selected by the router" : "Available strategy",
          detail: () => {
            const detail = element("div", null, "path-detail");
            detail.append(element("p", routeDescriptions[strategy]));
            if (chosen) detail.append(element("p", step.reason));
            return detail;
          },
        };
        nodes.push(candidate);
        links.push({ from: node.id, to: candidate.id, kind: chosen ? "main" : "alternate" });
        if (chosen) incoming = candidate;
      }
    }

    if (step.node === "retrieve") {
      const grouped = new Map();
      for (const passage of step.passages) {
        const key = passage.source + (passage.page == null ? "" : " · Page " + passage.page);
        if (!grouped.has(key)) grouped.set(key, []);
        grouped.get(key).push(passage);
      }
      const groups = Array.from(grouped.entries());
      for (const [branch, [source, passages]] of groups.entries()) {
        const id = "source-" + index + "-" + branch;
        nodes.push({
          id, order: index, x: x + (branch - (groups.length - 1) / 2) * 104,
          y: y + 120 + (branch % 2) * 48, label: passages[0].page == null ? "Source" : "Page " + passages[0].page,
          kind: "source", caption: source,
          detail: () => renderNodeDetail({ node: "retrieve", passages }),
        });
        links.push({ from: node.id, to: id, kind: "source" });
      }
    }
    position += 1;
  }

  let active = steps.findIndex((step) => step.node === "route");
  if (active === -1) active = 0;
  let replaying = false;
  let timer;
  const network = mountNetwork(surface, nodes, links, (node) => {
    stop();
    inspect(node);
  });

  function inspect(node, focus = true) {
    active = node.order;
    jump.value = String(active);
    summary.replaceChildren(element("strong", node.label));
    if (node.caption) summary.append(element("p", node.caption));
    details.replaceChildren(node.detail());
    network.highlight(node.id, replaying ? active : null);
    if (focus) network.reveal(node.id);
  }

  function stop() {
    clearTimeout(timer);
    replaying = false;
    replay.textContent = "↻ Replay path";
    network.clearReplay();
  }

  function advance(index) {
    inspect(nodes.find((node) => node.id === index));
    status.textContent = "Replay · " + nodeLabels[steps[index].node];
    if (index + 1 < steps.length) timer = setTimeout(() => advance(index + 1), 700);
    else timer = setTimeout(() => {
      stop();
      status.textContent = "Replay complete";
    }, 700);
  }

  replay.addEventListener("click", () => {
    if (replaying) {
      stop();
      status.textContent = "Replay stopped";
      return;
    }
    replaying = true;
    replay.textContent = "Stop replay";
    advance(0);
  });
  jump.addEventListener("change", () => {
    stop();
    inspect(nodes.find((node) => node.id === Number(jump.value)));
  });
  function setMotionLabel(moving) {
    motion.textContent = moving ? "Pause motion" : "Resume motion";
  }
  setMotionLabel(network.isMoving());
  motion.addEventListener("click", () => setMotionLabel(network.toggleMotion()));
  zoomOut.addEventListener("click", () => network.zoom(0.8));
  zoomIn.addEventListener("click", () => network.zoom(1.25));
  fit.addEventListener("click", () => network.fit());
  inspect(nodes.find((node) => node.id === active), false);
  return () => {
    clearTimeout(timer);
    network.dispose();
  };
}
