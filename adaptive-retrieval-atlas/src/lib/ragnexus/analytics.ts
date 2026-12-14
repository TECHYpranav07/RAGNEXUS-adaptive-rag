// Pure helpers that turn conversation data into dashboard metrics.
import { STRATEGIES, type AssistantMessage, type ChatMessage, type Strategy } from "./types";

export const STRATEGY_META: Record<Strategy, { label: string; color: string; hint: string }> = {
  vector: {
    label: "Vector",
    color: "var(--strategy-vector)",
    hint: "Dense embeddings (FAISS) for conceptual, paraphrased questions",
  },
  bm25: {
    label: "BM25",
    color: "var(--strategy-bm25)",
    hint: "Sparse keyword ranking for exact terms, codes and identifiers",
  },
  pageindex: {
    label: "PageIndex",
    color: "var(--strategy-pageindex)",
    hint: "Structure-aware lookup by section, heading and page",
  },
  hybrid: {
    label: "Hybrid",
    color: "var(--strategy-hybrid)",
    hint: "Dense + sparse results fused with Reciprocal Rank Fusion (k=60)",
  },
};

export function toStrategy(value: unknown): Strategy | null {
  return STRATEGIES.find((name) => name === value) ?? null;
}

export const num = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

export const pct = (value: unknown, digits = 1): string => {
  const n = num(value);
  return n === null ? "—" : (n * 100).toFixed(digits) + "%";
};

export const metricName = (name: string) =>
  name
    .replace(/^avg_/, "")
    .replaceAll("_", " ")
    .replace(/^./, (letter) => letter.toUpperCase());

export type AnswerOutcome = "answered" | "fallback" | "error";

export interface AnswerPoint {
  index: number;
  id: string;
  question: string;
  strategy: Strategy | null;
  latencyMs: number;
  retries: number;
  confidence: number | null;
  outcome: AnswerOutcome;
  citations: number;
  feedback: AssistantMessage["feedback"];
  model: string;
}

export function answerPoints(messages: ChatMessage[]): AnswerPoint[] {
  const answers = messages.filter((m): m is AssistantMessage => m.role === "assistant");
  return answers.map((message, i) => {
    const metrics = message.metrics ?? {};
    const path = metrics.path ?? [];
    const attempts = metrics.attempts ?? [];
    const routeStep = path.find((step) => step.node === "route");
    const fellBack =
      path.some((step) => step.node === "fallback") ||
      attempts.some((attempt) => attempt.outcome === "fallback");
    return {
      index: i + 1,
      id: message.id,
      question: message.query,
      strategy: toStrategy(metrics.strategy),
      latencyMs: num(metrics.total_time_ms) ?? 0,
      retries: num(metrics.retries) ?? 0,
      confidence: num(routeStep?.confidence) ?? num(attempts[0]?.confidence),
      outcome: message.outcome === "error" ? "error" : fellBack ? "fallback" : "answered",
      citations: message.citations?.length ?? 0,
      feedback: message.feedback ?? null,
      model: message.model ?? "",
    };
  });
}

const mean = (values: number[]) =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;

export interface AnswerSummary {
  total: number;
  avgLatencyMs: number;
  avgConfidence: number | null;
  avgCitations: number;
  retried: number;
  fallbacks: number;
  errors: number;
  positive: number;
  negative: number;
  byStrategy: Record<
    Strategy,
    { count: number; avgLatencyMs: number; firstTry: number; rewritten: number; fallback: number }
  >;
}

export function summarize(points: AnswerPoint[]): AnswerSummary {
  const confidences = points.flatMap((p) => (p.confidence === null ? [] : [p.confidence]));
  const byStrategy = {} as AnswerSummary["byStrategy"];
  for (const name of STRATEGIES) {
    const own = points.filter((p) => p.strategy === name);
    byStrategy[name] = {
      count: own.length,
      avgLatencyMs: Math.round(mean(own.map((p) => p.latencyMs))),
      firstTry: own.filter((p) => p.retries === 0 && p.outcome === "answered").length,
      rewritten: own.filter((p) => p.retries > 0 && p.outcome === "answered").length,
      fallback: own.filter((p) => p.outcome !== "answered").length,
    };
  }
  return {
    total: points.length,
    avgLatencyMs: Math.round(mean(points.map((p) => p.latencyMs))),
    avgConfidence: confidences.length ? mean(confidences) : null,
    avgCitations: mean(points.map((p) => p.citations)),
    retried: points.filter((p) => p.retries > 0).length,
    fallbacks: points.filter((p) => p.outcome === "fallback").length,
    errors: points.filter((p) => p.outcome === "error").length,
    positive: points.filter((p) => p.feedback === "positive").length,
    negative: points.filter((p) => p.feedback === "negative").length,
    byStrategy,
  };
}

/** Mirrors the limits the backend enforces on POST /api/documents and /api/evaluation. */
export function validateIndexSettings(chunkSize: number, chunkOverlap: number, topK: number) {
  if (!Number.isInteger(chunkSize) || chunkSize < 200 || chunkSize > 1000) {
    return "Chunk size must be between 200 and 1000 characters.";
  }
  if (!Number.isInteger(chunkOverlap) || chunkOverlap < 0 || chunkOverlap > 200) {
    return "Chunk overlap must be between 0 and 200 characters.";
  }
  if (chunkOverlap >= chunkSize) return "Chunk overlap must be smaller than chunk size.";
  if (!Number.isInteger(topK) || topK < 1 || topK > 20) return "Top K must be between 1 and 20.";
  return null;
}

export function formatBytes(bytes: number) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

export interface BenchRow {
  strategy: Strategy;
  label: string;
  color: string;
  latency: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  mrr: number | null;
  pageF1: number | null;
  factF1: number | null;
  overlap: number | null;
  errors: number;
}

/** Reads the `summary` block of a 4-way benchmark response into chart-ready rows. */
export function benchRows(result: unknown): BenchRow[] {
  if (!result || typeof result !== "object" || !("summary" in result)) return [];
  const summary = result.summary;
  if (!summary || typeof summary !== "object") return [];
  const table = summary as Record<string, Record<string, unknown> | undefined>;
  return STRATEGIES.flatMap((strategy) => {
    const stats = table[strategy];
    if (!stats) return [];
    return [
      {
        strategy,
        label: STRATEGY_META[strategy].label,
        color: STRATEGY_META[strategy].color,
        latency: num(stats["avg_retrieval_time_ms"]),
        precision: num(stats["avg_precision_at_k"]),
        recall: num(stats["avg_recall_at_k"]),
        f1: num(stats["avg_f1_at_k"]),
        mrr: num(stats["avg_mrr"]),
        pageF1: num(stats["avg_page_f1"]),
        factF1: num(stats["avg_fact_f1"]),
        overlap: num(stats["avg_ground_truth_overlap"]),
        errors: num(stats["error_count"]) ?? 0,
      },
    ];
  });
}
