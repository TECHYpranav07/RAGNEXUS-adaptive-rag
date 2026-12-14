const byId = id => document.getElementById(id);

function button(label, onClick) {
  const item = document.createElement("button");
  item.type = "button";
  item.textContent = label;
  item.addEventListener("click", onClick);
  return item;
}

function locationOf(item) {
  const name = item.source || "Unknown document";
  if (!item.page) return name;
  if (/\.pdf$/i.test(name)) return name + " · p. " + item.page;
  if (/\.docx$/i.test(name)) return name + " · approx. p. " + item.page;
  return name;
}

function inspect(citations, current) {
  const viewer = byId("passage-viewer");
  byId("passage-title").textContent = locationOf(current);
  byId("passage-label").textContent = "Cited passage " + current.number;
  byId("passage-text").textContent = current.text;
  const nav = byId("passage-nav");
  nav.replaceChildren();
  if (citations.length > 1) {
    for (const item of citations) {
      const link = button("[" + item.number + "]", () => inspect(citations, item));
      link.setAttribute("aria-label", "Passage " + item.number + ", " + locationOf(item));
      link.setAttribute("aria-pressed", String(current === item));
      nav.append(link);
    }
  }
  if (!viewer.open) viewer.showModal();
  else nav.querySelector('[aria-pressed="true"]')?.focus();
}

export function presentAnswer(row, bubble, message, toast) {
  const citations = message.citations.filter(item => item.number);
  const header = row.querySelector(".message-label");
  const failed = message.outcome === "error";
  const missing = message.outcome === "fallback";
  header.textContent = message.rate_limited ? "Model limit reached" : failed ? "Generation failed" : missing ? "No matching evidence" : "RAGNEXUS";
  if (failed || missing) {
    row.classList.add("answer-notice");
    const hint = document.createElement("p");
    hint.textContent = failed ? message.model
      : "Try a specific term, heading or page number from your document.";
    bubble.append(hint);
    return;
  }

  const copy = button("Copy answer", async () => {
    const refs = citations.map(item => "[Chunk " + item.number + "] " + locationOf(item));
    try {
      await navigator.clipboard.writeText([message.content, ...refs].join("\n\n"));
      toast("Answer copied" + (refs.length ? " with references" : ""));
    } catch {
      toast("Clipboard access unavailable. Select the answer to copy it.");
    }
  });
  header.append(copy);

  // Replace markers in prose only, keeping Markdown links and code intact.
  const walker = document.createTreeWalker(bubble, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (!node.parentElement.closest("code,pre,a") && node.data.includes("[Chunk ")) nodes.push(node);
  }
  for (const node of nodes) {
    const parts = document.createDocumentFragment();
    let start = 0;
    for (const match of node.data.matchAll(/\[Chunk (\d+)\]/g)) {
      const item = citations.find(entry => entry.number === Number(match[1]));
      if (!item) continue;
      const link = button(String(item.number), () => inspect(citations, item));
      link.className = "inline-ref";
      link.title = locationOf(item);
      link.setAttribute("aria-label", "Open passage " + item.number + ", " + link.title);
      link.setAttribute("aria-haspopup", "dialog");
      parts.append(node.data.slice(start, match.index), link);
      start = match.index + match[0].length;
    }
    parts.append(node.data.slice(start));
    node.replaceWith(parts);
  }
  const sources = document.createElement("div");
  sources.className = "answer-sources";
  const label = document.createElement("strong");
  label.textContent = citations.length ? "Cited passages" : "No linked citations. Check the search results below.";
  sources.append(label);
  for (const item of citations) {
    const link = button("", () => inspect(citations, item));
    const number = document.createElement("b");
    number.textContent = item.number;
    link.append(number, locationOf(item));
    link.setAttribute("aria-haspopup", "dialog");
    sources.append(link);
  }
  row.append(sources);
}
