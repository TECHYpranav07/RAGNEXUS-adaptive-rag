const edgeColors = {
  main: "#899de5",
  retry: "#c88847",
  source: "#6eafa7",
  alternate: "#b6bfd5",
};
const clamp = (value, minimum, maximum) => Math.min(maximum, Math.max(minimum, value));

export function mountNetwork(surface, entries, edges, onSelect) {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const context = canvas.getContext("2d");
  surface.append(canvas);

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let moving = !reducedMotion.matches;
  let selected = null;
  let replayOrder = null;
  let replayStarted = 0;
  let frame = 0;
  let width = 0;
  let height = 0;
  let density = 1;
  let camera = { x: 0, y: 0, scale: 1 };
  let vertical = false;
  let narrow = false;
  let drag = null;
  let suppressClick = false;

  const nodes = new Map();
  for (const [index, entry] of entries.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "network-node";
    button.dataset.kind = entry.kind;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", entry.caption ? entry.label + " · " + entry.caption : entry.label);
    const dot = document.createElement("span");
    dot.className = "network-dot";
    const label = document.createElement("span");
    label.className = "network-label";
    label.textContent = entry.label;
    button.append(dot, label);
    surface.append(button);
    nodes.set(entry.id, { ...entry, button, phase: index * 2.39996, dx: 0, dy: 0, vx: 0, vy: 0 });
    button.addEventListener("click", () => {
      if (!suppressClick) onSelect(entry);
    });
    button.addEventListener("focus", () => reveal(entry.id));
  }

  function invalidate() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function home(node) {
    return vertical ? { x: -node.y, y: node.x } : { x: node.x, y: node.y };
  }

  function screen(node) {
    const anchor = home(node);
    return {
      x: camera.x + camera.scale * (anchor.x + node.dx),
      y: camera.y + camera.scale * (anchor.y + node.dy),
    };
  }

  function fit() {
    const anchors = [...nodes.values()].map(home);
    const xs = anchors.map((point) => point.x);
    const ys = anchors.map((point) => point.y);
    const [left, right] = [Math.min(...xs), Math.max(...xs)];
    const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
    const fitScale = Math.min((width - 120) / (right - left || 1), (height - 85) / (bottom - top || 1), 1.25);
    camera = {
      scale: clamp(fitScale, 0.2, 1.25),
      x: width / 2,
      y: height / 2,
    };
    camera.x -= (left + right) / 2 * camera.scale;
    camera.y -= (top + bottom) / 2 * camera.scale;
    invalidate();
  }

  function reveal(id) {
    if (!width || !height) return;
    const node = nodes.get(id);
    if (!node) return;
    const point = screen(node);
    const horizontalMargin = Math.min(70, width * 0.22);
    const verticalMargin = Math.min(42, height * 0.18);
    camera.x += clamp(point.x, horizontalMargin, width - horizontalMargin) - point.x;
    camera.y += clamp(point.y, verticalMargin, height - verticalMargin) - point.y;
    invalidate();
  }

  function zoom(factor, x = width / 2, y = height / 2) {
    const scale = clamp(camera.scale * factor, 0.15, 2.6);
    const multiplier = scale / camera.scale;
    camera.x = x - (x - camera.x) * multiplier;
    camera.y = y - (y - camera.y) * multiplier;
    camera.scale = scale;
    invalidate();
  }

  function draw(now) {
    frame = 0;
    if (!width || !height) return;
    const points = new Map();
    for (const [id, node] of nodes) {
      if (moving && (drag?.node !== node || !drag?.moved)) {
        const targetX = Math.sin(now / 1030 + node.phase) * 7;
        const targetY = Math.cos(now / 1390 + node.phase) * 6;
        node.vx = (node.vx + (targetX - node.dx) * 0.032) * 0.86;
        node.vy = (node.vy + (targetY - node.dy) * 0.032) * 0.86;
        node.dx += node.vx;
        node.dy += node.vy;
      }
      const point = screen(node);
      points.set(id, point);
      const left = Math.round(point.x * 4) / 4;
      const top = Math.round(point.y * 4) / 4;
      node.button.style.translate = left + "px " + top + "px";
      const scale = clamp(camera.scale * 1.05, narrow ? 0.7 : 0.61, 1.12);
      node.button.style.scale = scale;
    }

    if (context) {
      context.setTransform(density, 0, 0, density, 0, 0);
      context.clearRect(0, 0, width, height);
      for (const edge of edges) {
        drawEdge(edge, points.get(edge.from), points.get(edge.to), nodes.get(edge.to), now);
      }
    }
    if (moving || (replayOrder !== null && !reducedMotion.matches)) invalidate();
  }

  function drawEdge(edge, from, to, target, now) {
    const illuminated = replayOrder !== null && target.order === replayOrder && edge.kind !== "alternate";
    const adjacent = edge.kind !== "alternate" && (edge.from === selected || edge.to === selected);
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const length = Math.hypot(dx, dy);
    if (length < 8) return;
    const bend = Math.min(30, length * 0.16) * (edge.kind === "retry" ? -1 : 1);
    const control = {
      x: (from.x + to.x) / 2 - dy / length * bend,
      y: (from.y + to.y) / 2 + dx / length * bend,
    };
    const startDistance = Math.hypot(control.x - from.x, control.y - from.y);
    const endDistance = Math.hypot(to.x - control.x, to.y - control.y);
    const radius = Math.min(10, length / 4);
    const a = { x: from.x + (control.x - from.x) * radius / startDistance, y: from.y + (control.y - from.y) * radius / startDistance };
    const b = { x: to.x - (to.x - control.x) * radius / endDistance, y: to.y - (to.y - control.y) * radius / endDistance };

    context.globalAlpha = replayOrder === null || target.order <= replayOrder ? 1 : 0.23;
    context.strokeStyle = illuminated || adjacent ? "#5a50cf" : edgeColors[edge.kind];
    context.lineWidth = illuminated ? 2.5 : adjacent ? 1.8 : 1.15;
    context.setLineDash(edge.kind === "alternate" ? [3, 5] : []);
    context.beginPath();
    context.moveTo(a.x, a.y);
    context.quadraticCurveTo(control.x, control.y, b.x, b.y);
    context.stroke();
    context.setLineDash([]);

    if (edge.kind === "main" || edge.kind === "retry") {
      const angle = Math.atan2(b.y - control.y, b.x - control.x);
      context.beginPath();
      context.moveTo(b.x - 5 * Math.cos(angle - 0.52), b.y - 5 * Math.sin(angle - 0.52));
      context.lineTo(b.x, b.y);
      context.lineTo(b.x - 5 * Math.cos(angle + 0.52), b.y - 5 * Math.sin(angle + 0.52));
      context.stroke();
    }

    if (illuminated && !reducedMotion.matches) {
      const t = clamp((now - replayStarted) / 580, 0, 1);
      const u = 1 - t;
      context.fillStyle = "#6656ef";
      context.beginPath();
      context.arc(
        u * u * a.x + 2 * u * t * control.x + t * t * b.x,
        u * u * a.y + 2 * u * t * control.y + t * t * b.y,
        3.6, 0, 2 * Math.PI,
      );
      context.fill();
    }
  }

  const resize = new ResizeObserver(([entry]) => {
    const previousWidth = width;
    const previousHeight = height;
    width = entry.contentRect.width;
    height = entry.contentRect.height;
    density = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    narrow = width < 560;
    const nextVertical = width < 530 && nodes.size < 18;
    if (!previousWidth || nextVertical !== vertical) {
      vertical = nextVertical;
      fit();
    } else {
      camera.x += (width - previousWidth) / 2;
      camera.y += (height - previousHeight) / 2;
      invalidate();
    }
  });
  resize.observe(surface);

  surface.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || drag) return;
    suppressClick = false;
    const button = event.target.closest(".network-node");
    const node = button ? [...nodes.values()].find((item) => item.button === button) : null;
    drag = {
      id: event.pointerId, node, x: event.clientX, y: event.clientY,
      startX: node?.dx ?? camera.x, startY: node?.dy ?? camera.y,
      moved: false,
    };
  });

  surface.addEventListener("pointermove", (event) => {
    if (event.pointerId !== drag?.id) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    if (!drag.moved) {
      drag.moved = true;
      surface.setPointerCapture(event.pointerId);
      surface.classList.add("dragging");
    }
    if (drag.node) {
      drag.node.dx = drag.startX + dx / camera.scale;
      drag.node.dy = drag.startY + dy / camera.scale;
    } else {
      camera.x = drag.startX + dx;
      camera.y = drag.startY + dy;
    }
    invalidate();
  });

  function endDrag(event) {
    if (event.pointerId !== drag?.id) return;
    suppressClick = drag.moved;
    drag = null;
    surface.classList.remove("dragging");
  }
  surface.addEventListener("pointerup", endDrag);
  surface.addEventListener("pointercancel", endDrag);
  surface.addEventListener("lostpointercapture", endDrag);
  surface.addEventListener("pointerleave", (event) => {
    if (!drag?.moved && event.pointerType === "mouse") endDrag(event);
  });

  surface.addEventListener("wheel", (event) => {
    event.preventDefault();
    const box = surface.getBoundingClientRect();
    zoom(Math.exp(clamp(-event.deltaY * 0.0015, -0.32, 0.32)), event.clientX - box.left, event.clientY - box.top);
  }, { passive: false });

  function updateNodeStates() {
    for (const [id, node] of nodes) {
      const active = id === selected;
      node.button.setAttribute("aria-pressed", String(active));
      node.button.dataset.future = String(replayOrder !== null && node.order > replayOrder);
    }
    invalidate();
  }

  function onMotionPreference(event) {
    if (event.matches) moving = false;
    invalidate();
  }
  reducedMotion.addEventListener("change", onMotionPreference);

  return {
    fit, zoom, reveal,
    isMoving: () => moving,
    toggleMotion() {
      moving = !moving;
      invalidate();
      return moving;
    },
    highlight(id, order) {
      selected = id;
      replayOrder = order;
      replayStarted = performance.now();
      updateNodeStates();
    },
    clearReplay() {
      replayOrder = null;
      updateNodeStates();
    },
    dispose() {
      resize.disconnect();
      cancelAnimationFrame(frame);
      reducedMotion.removeEventListener("change", onMotionPreference);
    },
  };
}
