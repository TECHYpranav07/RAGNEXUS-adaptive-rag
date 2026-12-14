// Shapes returned by the RAGNEXUS FastAPI backend (frontend/api.py in the repository).

export type Strategy = "vector" | "bm25" | "pageindex" | "hybrid";
export const STRATEGIES: readonly Strategy[] = ["vector", "bm25", "pageindex", "hybrid"];

export interface IndexedFile {
  name: string;
  size: number;
  chunks: number;
}

export interface ChunkSample {
  text: string;
  source?: string | null;
  page_number?: number | null;
  chunk_id?: string | null;
}

export interface CorpusPreview {
  samples?: ChunkSample[];
  dimensions?: number;
  vectors?: number[][];
}

export interface Hit extends ChunkSample {
  rank: number;
  score: number;
}

export interface Citation {
  source: string;
  page: number;
  chunk_id?: string;
  retrievers?: string[];
  preview?: string;
  text?: string;
}

export interface PathStep {
  node: string;
  attempt?: number;
  strategy?: string;
  reason?: string;
  confidence?: number;
  grade?: string;
  outcome?: string;
  query?: string;
}

export interface Attempt {
  attempt?: number;
  query?: string;
  strategy?: string;
  reason?: string;
  confidence?: number;
  selected?: string;
  grade?: string;
  grade_reason?: string;
  outcome?: string;
  results?: Partial<Record<Strategy, { hits: Hit[]; error?: string }>>;
}

export interface AnswerMetrics {
  strategy?: string | null;
  retries?: number;
  total_time_ms?: number;
  learned?: boolean;
  trace?: string[];
  path?: PathStep[];
  attempts?: Attempt[];
}

export interface UserMessage {
  role: "user";
  content: string;
}

export interface AssistantMessage {
  role: "assistant";
  id: string;
  query: string;
  content: string;
  html?: string;
  feedback: "positive" | "negative" | null;
  outcome?: string | null;
  model?: string;
  rate_limited?: boolean;
  citations?: Citation[];
  metrics?: AnswerMetrics;
}

export type ChatMessage = UserMessage | AssistantMessage;

export interface WorkspaceSnapshot {
  files: IndexedFile[];
  chunks: number;
  preview: CorpusPreview;
  messages: ChatMessage[];
}

export interface WorkspaceInfo extends WorkspaceSnapshot {
  workspace_token?: string;
  key_configured: boolean;
  models: Record<string, string>;
  default_model: string;
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
}

export interface IndexProgress {
  stage?: string;
  failed_stage?: string;
  filename?: string;
  total?: number;
  files?: number;
  chunks?: number;
}

export interface TestCase {
  question: string;
  ground_truth?: string;
  [key: string]: unknown;
}

export type EvaluationMode = "benchmark" | "deterministic" | "ragas" | "comparison";
export type Pipeline = "adaptive" | Strategy;

export type MetricMap = Record<string, number | null | undefined>;

export interface RoutingSummary {
  total_labeled: number;
  correct: number;
  accuracy: number;
}

export interface BenchmarkCase {
  question: string;
  ground_truth?: string;
  strategies?: Record<string, Record<string, unknown>>;
}

export interface BenchmarkResult {
  total_test_cases: number;
  top_k?: number;
  summary: Record<string, MetricMap>;
  routing_summary?: RoutingSummary | null;
  results?: BenchmarkCase[];
  report?: string;
}

export interface DeterministicResult {
  pipeline: string;
  num_questions: number;
  aggregate: MetricMap;
  scoring_coverage?: {
    scored_questions?: number;
    outcomes?: Record<string, number>;
  };
  routing_summary?: RoutingSummary | null;
  per_question?: Record<string, unknown>[];
}

export interface EvaluationRun {
  id: string;
  mode: EvaluationMode;
  pipeline: Pipeline;
  at: number | null;
  demo: boolean;
  result: unknown;
}

export interface ActivityEvent {
  id: string;
  kind: "connect" | "index" | "ask" | "eval" | "alert" | "clear";
  title: string;
  detail?: string;
  at: number | null;
}

export interface ModelOptions {
  apiKey: string;
  model: string;
  chunkSize: number;
  chunkOverlap: number;
  topK: number;
}
