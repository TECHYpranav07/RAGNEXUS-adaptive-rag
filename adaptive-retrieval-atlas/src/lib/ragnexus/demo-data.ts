// DEMONSTRATION DATA ONLY.
// Everything in this file is sample content shown while no RAGNEXUS backend is connected.
// The interface labels it "Demo data" wherever it appears. To go live, connect the backend
// in Settings; nothing here is used once a connection succeeds.
import {
  STRATEGIES,
  type AssistantMessage,
  type BenchmarkResult,
  type ChatMessage,
  type CorpusPreview,
  type DeterministicResult,
  type Hit,
  type IndexedFile,
  type PathStep,
  type Strategy,
  type TestCase,
} from "./types";

export const DEMO_MODELS: Record<string, string> = {
  "GPT-OSS 120B": "openai/gpt-oss-120b",
  "GPT-OSS 20B": "openai/gpt-oss-20b",
  "Llama 3.3 70B": "llama-3.3-70b-versatile",
  "Llama 3.1 8B": "llama-3.1-8b-instant",
};

export const DEMO_FILES: IndexedFile[] = [
  { name: "ragnexus-architecture.pdf", size: 1_482_300, chunks: 64 },
  { name: "retrieval-benchmark-notes.docx", size: 312_800, chunks: 31 },
  { name: "langgraph-workflow-guide.txt", size: 48_100, chunks: 23 },
];

interface Passage {
  source: string;
  page_number: number;
  chunk_id: string;
  text: string;
}

const PASSAGES: Passage[] = [
  {
    source: "ragnexus-architecture.pdf",
    page_number: 2,
    chunk_id: "arch-0007",
    text: "RAGNEXUS routes every query through a multi-signal router that inspects exact identifiers, structural cues such as page or section, and semantic density before choosing a retriever.",
  },
  {
    source: "ragnexus-architecture.pdf",
    page_number: 4,
    chunk_id: "arch-0019",
    text: "Hybrid retrieval fuses dense vector scores with sparse BM25 rankings using Reciprocal Rank Fusion with the constant k set to 60.",
  },
  {
    source: "langgraph-workflow-guide.txt",
    page_number: 1,
    chunk_id: "flow-0003",
    text: "When retrieved context is graded inadequate, the workflow rewrites the query and retries. Retries are strictly limited to two, after which a safe fallback answer is returned.",
  },
  {
    source: "ragnexus-architecture.pdf",
    page_number: 3,
    chunk_id: "arch-0012",
    text: "Documents are parsed, cleaned and split by a recursive chunker, then indexed three ways: dense embeddings in FAISS, a sparse BM25 index, and a PageIndex outline tree.",
  },
  {
    source: "retrieval-benchmark-notes.docx",
    page_number: 5,
    chunk_id: "bench-0021",
    text: "The four-way benchmark runs Vector, BM25, PageIndex and Hybrid retrieval on identical test questions and compares latency, chunk volume and ground-truth overlap.",
  },
  {
    source: "retrieval-benchmark-notes.docx",
    page_number: 2,
    chunk_id: "bench-0006",
    text: "Evaluation reports are honest by design: when RAGAS dependencies or credentials are missing the status is reported as unavailable instead of producing mock scores.",
  },
  {
    source: "langgraph-workflow-guide.txt",
    page_number: 2,
    chunk_id: "flow-0011",
    text: "After generation, the verify-grounding node checks that every cited number matches a passage that was sent to the model.",
  },
  {
    source: "ragnexus-architecture.pdf",
    page_number: 6,
    chunk_id: "arch-0031",
    text: "Section 3.2 describes the PageIndex extractor, which detects numbered headings and builds a section hierarchy for page-specific navigation.",
  },
];

// Deterministic pseudo-values so server and browser render the same sample numbers.
const wave = (seed: number) => Math.sin(seed * 12.9898) * 0.5 + Math.sin(seed * 4.1414) * 0.5;

export const DEMO_PREVIEW: CorpusPreview = {
  samples: [PASSAGES[3], PASSAGES[4], PASSAGES[2]].flatMap((p) => (p ? [p] : [])),
  dimensions: 384,
  vectors: [0, 1, 2].map((row) =>
    Array.from({ length: 40 }, (_, col) => Number((wave(row * 40 + col + 1) * 0.12).toFixed(4))),
  ),
};

/** Simplified stand-in for workflow/router.py, used only for demo answers. */
export function demoRoute(question: string): {
  strategy: Strategy;
  reason: string;
  confidence: number;
} {
  const lower = question.toLowerCase();
  if (/\b(page|section|chapter|heading)\b|\b\d+\.\d+\b/.test(lower)) {
    return {
      strategy: "pageindex",
      reason: "Structural cue (page or section reference) suits PageIndex",
      confidence: 0.9,
    };
  }
  if (/\b(compare|versus|vs|both|difference)\b|\band\b.*\?.*|, and /.test(lower)) {
    return {
      strategy: "hybrid",
      reason: "Multi-part query combining reasoning and lookup intents suits Hybrid RRF",
      confidence: 0.8,
    };
  }
  if (/"[^"]+"|\b[A-Z]{2,}\d*\b|\w+_\w+|\bk\s*=/.test(question)) {
    return {
      strategy: "bm25",
      reason: "Exact identifier or quoted term suits BM25 keyword retrieval",
      confidence: 0.85,
    };
  }
  return {
    strategy: "vector",
    reason: "Conceptual question without exact identifiers suits dense vector retrieval",
    confidence: 0.75,
  };
}

function rankPassages(question: string): Passage[] {
  const words = question.toLowerCase().match(/[a-z0-9]{4,}/g) ?? [];
  return PASSAGES.map((passage, order) => {
    const text = passage.text.toLowerCase();
    return { passage, order, score: words.filter((word) => text.includes(word)).length };
  })
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .map((item) => item.passage);
}

interface DemoAnswerOptions {
  latencyMs: number;
  model: string;
  retries?: number;
  fallback?: boolean;
  feedback?: AssistantMessage["feedback"];
}

export function buildDemoAnswer(
  question: string,
  id: string,
  options: DemoAnswerOptions,
): AssistantMessage {
  const route = demoRoute(question);
  const ranked = rankPassages(question);
  const cited = options.fallback ? [] : ranked.slice(0, 3);
  const retries = options.retries ?? 0;
  const results: Partial<Record<Strategy, { hits: Hit[] }>> = {};
  STRATEGIES.forEach((name, shift) => {
    results[name] = {
      hits: ranked.slice(0, 5).map((_, i) => {
        const passage = ranked[(i + (name === route.strategy ? 0 : shift)) % ranked.length];
        return {
          ...(passage ?? PASSAGES[0]!),
          rank: i + 1,
          score: Number((0.92 - i * 0.11).toFixed(2)),
        };
      }),
    };
  });
  const attempts = Array.from({ length: retries + 1 }, (_, i) => {
    const last = i === retries;
    return {
      attempt: i + 1,
      query: i === 0 ? question : question + " (expanded keywords)",
      strategy: route.strategy,
      reason: route.reason,
      confidence: route.confidence,
      selected: route.strategy,
      grade: last && !options.fallback ? "relevant" : "inadequate",
      grade_reason:
        last && !options.fallback
          ? "Retrieved passages cover the question"
          : "Retrieved passages do not cover the question",
      ...(last ? { outcome: options.fallback ? "fallback" : "generated" } : {}),
      results,
    };
  });
  const path: PathStep[] = attempts.flatMap((attempt, i): PathStep[] => [
    {
      node: "route",
      attempt: attempt.attempt,
      strategy: route.strategy,
      reason: route.reason,
      confidence: route.confidence,
    },
    { node: "retrieve", attempt: attempt.attempt, strategy: route.strategy },
    {
      node: "grade_context",
      attempt: attempt.attempt,
      grade: attempt.grade,
      reason: attempt.grade_reason,
    },
    ...(i < retries
      ? [
          {
            node: "rewrite_query",
            attempt: attempt.attempt + 1,
            query: question + " (expanded keywords)",
          },
        ]
      : []),
  ]);
  path.push(
    ...(options.fallback
      ? [{ node: "fallback", attempt: retries + 1, reason: "No sufficient context after retries" }]
      : [
          { node: "generate", attempt: retries + 1, outcome: "generated" },
          { node: "verify_grounding", attempt: retries + 1 },
        ]),
  );
  return {
    role: "assistant",
    id,
    query: question,
    content: options.fallback
      ? "Information not found in uploaded documents."
      : "Sample answer assembled from the demo passages.\n\n" +
        cited.map((passage, i) => `${passage.text} [${i + 1}]`).join(" "),
    feedback: options.feedback ?? null,
    outcome: options.fallback ? "fallback" : "generated",
    model: options.model,
    rate_limited: false,
    citations: cited.map((passage) => ({
      source: passage.source,
      page: passage.page_number,
      chunk_id: passage.chunk_id,
      retrievers: [route.strategy],
      preview: passage.text.slice(0, 100),
      text: passage.text,
    })),
    metrics: {
      strategy: route.strategy,
      retries,
      total_time_ms: options.latencyMs,
      learned: false,
      trace: path.map((step) => step.node),
      path,
      attempts,
    },
  };
}

const SEED: [string, number, Partial<DemoAnswerOptions>][] = [
  ["How does the router decide which retriever to use?", 842, { feedback: "positive" }],
  ["What does section 3.2 say about the PageIndex extractor?", 655, {}],
  ["What value of k is used for RRF fusion?", 590, { feedback: "positive" }],
  ["Compare vector and BM25 retrieval for exact identifiers", 1480, { retries: 1 }],
  ["What happens when retrieved context is inadequate?", 930, {}],
  ["Which page explains the ingestion pipeline?", 720, { feedback: "positive" }],
  [
    "What is the refund policy for enterprise customers?",
    2140,
    { retries: 2, fallback: true, feedback: "negative" },
  ],
  ["How are citations verified after generation?", 1105, {}],
];

export const DEMO_MESSAGES: ChatMessage[] = SEED.flatMap(([question, latencyMs, extra], i) => [
  { role: "user" as const, content: question },
  buildDemoAnswer(question, "demo-" + (i + 1), {
    latencyMs,
    model: "openai/gpt-oss-120b",
    ...extra,
  }),
]);

export const SAMPLE_CASES: TestCase[] = [
  {
    question: "What is the main topic discussed in the document?",
    ground_truth: "The main topic should be identified from the document content.",
  },
  {
    question: "What are the key findings or conclusions presented?",
    ground_truth: "Key findings should be summarized from the document.",
  },
  {
    question: "Who are the authors or contributors mentioned?",
    ground_truth: "Author information should be extracted from the document metadata.",
  },
  {
    question: "What methodology or approach is described?",
    ground_truth: "The methodology should be described based on document content.",
  },
  {
    question: "What recommendations or future work are suggested?",
    ground_truth: "Recommendations should be identified from the concluding sections.",
  },
];

export const DEMO_CASES: TestCase[] = [
  {
    question: "What does section 3.2 describe?",
    ground_truth: "The PageIndex extractor and its section hierarchy.",
    category: "pageindex",
    expected_strategy: "pageindex",
  },
  {
    question: "What constant does RRF use?",
    ground_truth: "k is set to 60.",
    category: "bm25",
    expected_strategy: "bm25",
  },
  {
    question: "How does the system avoid endless retries?",
    ground_truth: "Retries are limited to two, then a safe fallback is returned.",
    category: "vector",
    expected_strategy: "vector",
  },
  {
    question: "Compare the three indexes built during ingestion and how the benchmark uses them",
    ground_truth: "FAISS, BM25 and PageIndex are built and benchmarked side by side.",
    category: "hybrid",
    expected_strategy: "hybrid",
  },
];

const BENCH_BASE: Record<Strategy, [number, number, number, number, number, number]> = {
  // latency ms, precision, recall, fact F1, MRR, page F1
  vector: [22.4, 0.62, 0.71, 0.66, 0.74, 0.58],
  bm25: [9.8, 0.58, 0.64, 0.61, 0.69, 0.55],
  pageindex: [16.3, 0.55, 0.6, 0.57, 0.63, 0.81],
  hybrid: [38.7, 0.71, 0.83, 0.77, 0.82, 0.7],
};

export const DEMO_BENCHMARK: BenchmarkResult = {
  total_test_cases: DEMO_CASES.length,
  top_k: 5,
  report: "demo-benchmark.json",
  summary: Object.fromEntries(
    STRATEGIES.map((name) => {
      const [latency, precision, recall, factF1, mrr, pageF1] = BENCH_BASE[name];
      return [
        name,
        {
          avg_retrieval_time_ms: latency,
          avg_chunks_retrieved: 5,
          avg_precision_at_k: precision,
          avg_recall_at_k: recall,
          avg_f1_at_k: Number(((2 * precision * recall) / (precision + recall)).toFixed(3)),
          avg_mrr: mrr,
          avg_page_f1: pageF1,
          avg_fact_f1: factF1,
          avg_ground_truth_overlap: Number((recall * 0.9).toFixed(3)),
          avg_answer_correctness: null,
          avg_faithfulness: null,
          error_count: 0,
        },
      ];
    }),
  ),
  routing_summary: { total_labeled: 4, correct: 3, accuracy: 0.75 },
  results: DEMO_CASES.map((testCase, row) => ({
    question: testCase.question,
    ground_truth: testCase.ground_truth ?? "",
    strategies: Object.fromEntries(
      STRATEGIES.map((name, col) => {
        const [latency, , recall, factF1] = BENCH_BASE[name];
        const boost =
          testCase["expected_strategy"] === name ? 0.14 : wave(row * 4 + col + 3) * 0.08;
        return [
          name,
          {
            num_chunks: 5,
            retrieval_time_ms: Number((latency * (1 + wave(row + col) * 0.15)).toFixed(1)),
            fact_f1: Number(Math.min(1, factF1 + boost).toFixed(3)),
            recall_at_k: Number(Math.min(1, recall + boost).toFixed(3)),
            error: null,
          },
        ];
      }),
    ),
  })),
};

export const DEMO_DETERMINISTIC: DeterministicResult = {
  pipeline: "adaptive",
  num_questions: DEMO_CASES.length,
  aggregate: {
    precision_at_k: 0.68,
    recall_at_k: 0.8,
    f1_at_k: 0.735,
    mrr: 0.79,
    fact_precision: 0.7,
    fact_recall: 0.82,
    fact_f1: 0.755,
    page_f1: 0.72,
    ground_truth_overlap: 0.74,
  },
  scoring_coverage: {
    scored_questions: 4,
    outcomes: { covered: 2, partial: 1, miss: 1, unscored: 0 },
  },
  routing_summary: { total_labeled: 4, correct: 3, accuracy: 0.75 },
  per_question: DEMO_CASES.map((testCase, i) => ({
    question: testCase.question,
    outcome: ["covered", "covered", "partial", "miss"][i] ?? "unscored",
    expected_strategy: testCase["expected_strategy"],
    routed_strategy: i === 3 ? "vector" : testCase["expected_strategy"],
    route_correct: i !== 3,
    recall_at_k: [1, 0.9, 0.7, 0.4][i] ?? null,
    fact_f1: [0.92, 0.88, 0.71, 0.38][i] ?? null,
    mrr: [1, 1, 0.5, 0.33][i] ?? null,
  })),
};
