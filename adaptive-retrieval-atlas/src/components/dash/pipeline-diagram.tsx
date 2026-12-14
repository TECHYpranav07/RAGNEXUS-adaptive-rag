import { STRATEGY_META } from "@/lib/ragnexus/analytics";
import { STRATEGIES, type Strategy } from "@/lib/ragnexus/types";

interface Node {
  x: number;
  y: number;
  w: number;
  label: string;
  sub?: string;
  color?: string;
  active?: boolean;
}

const H = 42;
const right = (n: Node) => [n.x + n.w, n.y + H / 2] as const;
const left = (n: Node) => [n.x, n.y + H / 2] as const;

function curve(from: readonly [number, number], to: readonly [number, number]) {
  const mid = (from[0] + to[0]) / 2;
  return `M${from[0]} ${from[1]} C${mid} ${from[1]}, ${mid} ${to[1]}, ${to[0]} ${to[1]}`;
}

function Edge({ d, color, active = false }: { d: string; color?: string; active?: boolean }) {
  return (
    <path
      d={d}
      fill="none"
      className="flow-line"
      stroke={color ?? "var(--muted-foreground)"}
      strokeWidth={active ? 2.2 : 1.3}
      opacity={active ? 1 : 0.45}
    />
  );
}

function Box({ node }: { node: Node }) {
  const color = node.color ?? "var(--primary)";
  return (
    <g>
      <rect
        x={node.x}
        y={node.y}
        width={node.w}
        height={H}
        rx={11}
        fill={`color-mix(in oklab, ${color} ${node.active ? 20 : 7}%, var(--card))`}
        stroke={color}
        strokeOpacity={node.active ? 1 : 0.4}
        strokeWidth={node.active ? 1.6 : 1}
        style={node.active ? { filter: `drop-shadow(0 0 10px ${color})` } : undefined}
      />
      <text
        x={node.x + node.w / 2}
        y={node.y + (node.sub ? 18 : 26)}
        textAnchor="middle"
        className="fill-foreground text-[12.5px] font-semibold"
      >
        {node.label}
      </text>
      {node.sub ? (
        <text
          x={node.x + node.w / 2}
          y={node.y + 33}
          textAnchor="middle"
          className="fill-muted-foreground text-[10.5px]"
        >
          {node.sub}
        </text>
      ) : null}
    </g>
  );
}

/**
 * The adaptive LangGraph workflow from workflow/graph.py:
 * route -> retrieve -> grade -> (generate -> verify | rewrite -> route | fallback).
 */
export function PipelineDiagram({
  counts,
  active,
  retried,
  fallbacks,
}: {
  counts: Record<Strategy, number>;
  active: Strategy | null;
  retried: number;
  fallbacks: number;
}) {
  const query: Node = { x: 4, y: 139, w: 104, label: "User query" };
  const router: Node = {
    x: 152,
    y: 139,
    w: 132,
    label: "Multi-signal router",
    sub: "keywords · cues · intent",
  };
  const retrievers = STRATEGIES.map((name, i): Node & { name: Strategy } => ({
    name,
    x: 344,
    y: 16 + i * 82,
    w: 138,
    label: STRATEGY_META[name].label + " retriever",
    sub: `${counts[name]} routed`,
    color: STRATEGY_META[name].color,
    active: active === name,
  }));
  const grade: Node = { x: 542, y: 139, w: 122, label: "Grade context", sub: "relevance check" };
  const generate: Node = {
    x: 716,
    y: 60,
    w: 116,
    label: "Generate",
    sub: "cited answer",
    color: "var(--success)",
  };
  const verify: Node = {
    x: 872,
    y: 60,
    w: 124,
    label: "Verify grounding",
    sub: "citations match",
    color: "var(--success)",
  };
  const fallback: Node = {
    x: 716,
    y: 218,
    w: 116,
    label: "Safe fallback",
    sub: `${fallbacks} used`,
    color: "var(--warning)",
  };
  const answer: Node = {
    x: 872,
    y: 139,
    w: 124,
    label: "Answer + sources",
    color: "var(--primary)",
    active: true,
  };
  const rewrite: Node = {
    x: 352,
    y: 344,
    w: 122,
    label: "Rewrite query",
    sub: `${retried} retried · max 2`,
    color: "var(--violet)",
  };

  return (
    <svg
      viewBox="0 0 1000 392"
      className="h-auto w-full min-w-[720px]"
      role="img"
      aria-label="Adaptive retrieval workflow: router, four retrievers, context grading, answer generation, grounding check, query rewrite and fallback"
    >
      <Edge d={curve(right(query), left(router))} color="var(--primary)" active />
      {retrievers.map((node) => (
        <g key={node.name}>
          <Edge
            d={curve(right(router), left(node))}
            color={STRATEGY_META[node.name].color}
            active={active === node.name}
          />
          <Edge
            d={curve(right(node), left(grade))}
            color={STRATEGY_META[node.name].color}
            active={active === node.name}
          />
        </g>
      ))}
      <Edge d={curve(right(grade), left(generate))} color="var(--success)" active />
      <Edge d={curve(right(grade), left(fallback))} color="var(--warning)" />
      <Edge d={curve(right(generate), left(verify))} color="var(--success)" active />
      <Edge
        d={`M${verify.x + verify.w / 2} ${verify.y + H} L${answer.x + answer.w / 2} ${answer.y}`}
        color="var(--success)"
        active
      />
      <Edge
        d={curve(right(fallback), [answer.x + answer.w / 2, answer.y + H])}
        color="var(--warning)"
      />
      <Edge
        d={`M${grade.x + grade.w / 2} ${grade.y + H} V${rewrite.y + H / 2} H${rewrite.x + rewrite.w}`}
        color="var(--violet)"
      />
      <Edge
        d={`M${rewrite.x} ${rewrite.y + H / 2} H${router.x + router.w / 2} V${router.y + H}`}
        color="var(--violet)"
      />
      {[query, router, ...retrievers, grade, generate, verify, fallback, answer, rewrite].map(
        (node) => (
          <Box key={node.label} node={node} />
        ),
      )}
    </svg>
  );
}
