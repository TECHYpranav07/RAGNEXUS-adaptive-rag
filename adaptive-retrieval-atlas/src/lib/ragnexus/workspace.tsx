// Workspace state shared by every page: connection mode, documents, conversation, evaluations.
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { ApiError, DEFAULT_BACKEND_URL, createApi } from "./api";
import {
  DEMO_BENCHMARK,
  DEMO_CASES,
  DEMO_DETERMINISTIC,
  DEMO_FILES,
  DEMO_MESSAGES,
  DEMO_MODELS,
  DEMO_PREVIEW,
  SAMPLE_CASES,
  buildDemoAnswer,
} from "./demo-data";
import type {
  ActivityEvent,
  ChatMessage,
  CorpusPreview,
  EvaluationMode,
  EvaluationRun,
  IndexProgress,
  IndexedFile,
  ModelOptions,
  Pipeline,
  TestCase,
  WorkspaceSnapshot,
} from "./types";

export type Mode = "connecting" | "live" | "demo" | "offline";
const URL_KEY = "ragnexus.backendUrl";
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const uid = () => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
  });
};

interface Corpus {
  files: IndexedFile[];
  chunks: number;
  preview: CorpusPreview;
  messages: ChatMessage[];
}

const EMPTY: Corpus = { files: [], chunks: 0, preview: {}, messages: [] };
const DEMO_CORPUS: Corpus = {
  files: DEMO_FILES,
  chunks: DEMO_FILES.reduce((sum, file) => sum + file.chunks, 0),
  preview: DEMO_PREVIEW,
  messages: DEMO_MESSAGES,
};

interface WorkspaceValue extends Corpus {
  mode: Mode;
  connectionError: string;
  baseUrl: string;
  keyConfigured: boolean;
  models: Record<string, string>;
  options: ModelOptions;
  indexProgress: IndexProgress | null;
  asking: { question: string; stage: string } | null;
  evaluating: boolean;
  evaluations: EvaluationRun[];
  activity: ActivityEvent[];
  exportUrl: string | null;
  connect: (url: string) => Promise<boolean>;
  useDemo: () => void;
  saveOptions: (next: ModelOptions) => void;
  refreshModels: (apiKey: string) => Promise<void>;
  uploadDocuments: (files: File[]) => Promise<boolean>;
  clearDocuments: () => Promise<void>;
  clearChat: () => Promise<void>;
  ask: (question: string) => Promise<boolean>;
  sendFeedback: (id: string, positive: boolean) => Promise<void>;
  loadCases: (kind: "sample" | "generated") => Promise<TestCase[]>;
  runEvaluation: (input: {
    mode: EvaluationMode;
    pipeline: Pipeline;
    generateAnswers: boolean;
    cases: TestCase[];
  }) => Promise<void>;
}

const WorkspaceContext = createContext<WorkspaceValue | null>(null);

export function useWorkspace() {
  const value = useContext(WorkspaceContext);
  if (!value) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return value;
}

const message = (error: unknown) =>
  error instanceof ApiError
    ? error.message
    : error instanceof Error && error.name !== "TypeError"
      ? error.message
      : "The backend could not be reached.";

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<Mode>("connecting");
  const [connectionError, setConnectionError] = useState("");
  const connection = useRef(0);
  const [baseUrl, setBaseUrl] = useState(DEFAULT_BACKEND_URL);
  const [corpus, setCorpus] = useState<Corpus>(EMPTY);
  const [keyConfigured, setKeyConfigured] = useState(false);
  const [models, setModels] = useState<Record<string, string>>(DEMO_MODELS);
  const [options, setOptions] = useState<ModelOptions>({
    apiKey: "",
    model: "openai/gpt-oss-20b",
    chunkSize: 500,
    chunkOverlap: 100,
    topK: 5,
  });
  const [indexProgress, setIndexProgress] = useState<IndexProgress | null>(null);
  const [asking, setAsking] = useState<WorkspaceValue["asking"]>(null);
  const activeAsk = useRef<string | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [evaluations, setEvaluations] = useState<EvaluationRun[]>([]);
  const [activity, setActivity] = useState<ActivityEvent[]>([]);
  const started = useRef(false);

  const live = mode === "live";
  const api = createApi(baseUrl);

  const log = (kind: ActivityEvent["kind"], title: string, detail?: string) =>
    setActivity((events) =>
      [{ id: uid(), kind, title, at: Date.now(), ...(detail ? { detail } : {}) }, ...events].slice(
        0,
        40,
      ),
    );

  const applySnapshot = (snapshot: WorkspaceSnapshot) =>
    setCorpus({
      files: snapshot.files ?? [],
      chunks: snapshot.chunks ?? 0,
      preview: snapshot.preview ?? {},
      messages: snapshot.messages ?? [],
    });

  const loadDemo = () => {
    connection.current++;
    setCorpus(DEMO_CORPUS);
    setKeyConfigured(false);
    setModels(DEMO_MODELS);
    setEvaluations([
      {
        id: "demo-benchmark",
        mode: "benchmark",
        pipeline: "adaptive",
        at: null,
        demo: true,
        result: DEMO_BENCHMARK,
      },
    ]);
    setActivity([
      {
        id: "demo-3",
        kind: "eval",
        title: "Sample 4-way benchmark loaded",
        detail: "4 questions · 4 strategies",
        at: null,
      },
      {
        id: "demo-2",
        kind: "ask",
        title: "8 sample questions answered",
        detail: "Routes: Vector, BM25, PageIndex, Hybrid",
        at: null,
      },
      {
        id: "demo-1",
        kind: "index",
        title: "3 sample documents indexed",
        detail: "118 chunks",
        at: null,
      },
    ]);
    setMode("demo");
  };

  const connect = async (url: string) => {
    const id = ++connection.current;
    const target = url.trim() || DEFAULT_BACKEND_URL;
    setConnectionError("");
    setMode("connecting");
    setBaseUrl(target);
    for (let attempt = 1; attempt <= 3; attempt++) {
      if (id !== connection.current) return false;
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 30000);
      try {
        const info = await createApi(target).workspace(controller.signal);
        if (id !== connection.current) return false;
        if (!info.workspace_token || !Array.isArray(info.files)) {
          throw new ApiError(400, "This address did not return a RAGNEXUS workspace.");
        }
        applySnapshot(info);
        setKeyConfigured(Boolean(info.key_configured));
        setModels(info.models ?? DEMO_MODELS);
        setOptions((current) => ({
          ...current,
          model: info.default_model ?? current.model,
          chunkSize: info.chunk_size ?? current.chunkSize,
          chunkOverlap: info.chunk_overlap ?? current.chunkOverlap,
          topK: info.top_k ?? current.topK,
        }));
        setEvaluations([]);
        setActivity([]);
        setMode("live");
        log("connect", "Connected to RAGNEXUS backend", target);
        try {
          window.localStorage.setItem(URL_KEY, target);
        } catch {
          /* Storage is optional. */
        }
        return true;
      } catch (error) {
        if (id !== connection.current) return false;
        if (attempt === 3 || (error instanceof ApiError && error.status < 500)) {
          setConnectionError(
            controller.signal.aborted ? "The server took too long to respond." : message(error),
          );
          setMode("offline");
          return false;
        }
        await new Promise((resolve) => window.setTimeout(resolve, 2000 * attempt));
      } finally {
        window.clearTimeout(timer);
      }
    }
    return false;
  };

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    let saved = "";
    try {
      saved = window.localStorage.getItem(URL_KEY) || "";
    } catch {
      /* Use the deployment URL. */
    }
    void connect(saved || DEFAULT_BACKEND_URL);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const poll = (read: () => Promise<void>) => {
    let stopped = false;
    const tick = async () => {
      await read().catch(() => undefined);
      if (!stopped) timer = window.setTimeout(tick, 300);
    };
    let timer = window.setTimeout(tick, 300);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  };

  const uploadDocuments = async (files: File[]) => {
    setIndexProgress({ stage: "upload", total: files.length });
    try {
      if (live) {
        const progressId = uid();
        const stop = poll(async () => {
          const progress = await api.documentProgress(progressId);
          if (progress.stage) setIndexProgress(progress);
        });
        try {
          const result = await api.upload(
            files,
            options.chunkSize,
            options.chunkOverlap,
            progressId,
          );
          applySnapshot(result);
          setIndexProgress({ stage: "ready", files: result.files.length, chunks: result.chunks });
          for (const warning of result.warnings ?? []) toast.warning(warning);
          log("index", `${result.files.length} document(s) indexed`, `${result.chunks} chunks`);
        } finally {
          stop();
        }
      } else {
        // Demo mode: nothing is parsed. Chunk counts are estimated from file size.
        const step = Math.max(1, options.chunkSize - options.chunkOverlap);
        const added = files.map((file) => ({
          name: file.name,
          size: file.size,
          chunks: Math.max(1, Math.ceil(file.size / step)),
        }));
        const total = added.reduce((sum, file) => sum + file.chunks, 0);
        for (const stage of ["parse", "chunk", "vector", "bm25", "pageindex"]) {
          setIndexProgress({ stage, total: files.length, files: files.length, chunks: total });
          await wait(450);
        }
        setCorpus({ files: added, chunks: total, preview: DEMO_PREVIEW, messages: [] });
        setIndexProgress({ stage: "ready", files: added.length, chunks: total });
        log("index", `${added.length} document(s) added (demo)`, `~${total} estimated chunks`);
      }
      toast.success("Documents indexed and ready to search");
      return true;
    } catch (error) {
      setIndexProgress((current) => ({ stage: "failed", failed_stage: current?.stage ?? "parse" }));
      toast.error(message(error));
      log("alert", "Indexing failed", message(error));
      return false;
    }
  };

  const reset = async (what: "documents" | "chat") => {
    try {
      if (live) {
        applySnapshot(what === "documents" ? await api.clearDocuments() : await api.clearChat());
      } else if (what === "documents") {
        setCorpus(EMPTY);
      } else {
        setCorpus((current) => ({ ...current, messages: [] }));
      }
      if (what === "documents") setIndexProgress(null);
      log("clear", what === "documents" ? "Document library cleared" : "Conversation cleared");
    } catch (error) {
      toast.error(message(error));
    }
  };

  const ask = async (question: string) => {
    const query = question.trim();
    if (!query || activeAsk.current || (mode !== "live" && mode !== "demo")) return false;
    if (!corpus.files.length) {
      toast.error("Index a document first.");
      return false;
    }
    if (live && !keyConfigured && !options.apiKey) {
      toast.error("Add a Groq API key in Settings to continue.");
      return false;
    }
    const progressId = uid();
    activeAsk.current = progressId;
    setAsking({ question: query, stage: "route" });
    try {
      let added: ChatMessage[];
      if (live) {
        const stop = poll(async () => {
          const update = await api.chatProgress(progressId);
          // A poll already in flight may finish after the answer or during the next turn.
          const stage = update.stage;
          if (activeAsk.current === progressId && stage) {
            setAsking((current) => (current ? { ...current, stage } : null));
          }
        });
        try {
          added = (
            await api.ask({
              api_key: options.apiKey,
              model: options.model,
              question: query,
              progress_id: progressId,
            })
          ).messages;
        } finally {
          stop();
        }
      } else {
        const startedAt = performance.now();
        for (const stage of [
          "route",
          "retrieve",
          "grade_context",
          "generate",
          "verify_grounding",
        ]) {
          setAsking({ question: query, stage });
          await wait(380);
        }
        added = [
          { role: "user", content: query },
          buildDemoAnswer(query, uid(), {
            latencyMs: Math.round(performance.now() - startedAt),
            model: options.model,
          }),
        ];
      }
      setCorpus((current) => ({ ...current, messages: [...current.messages, ...added] }));
      log("ask", "Question answered", query);
      return true;
    } catch (error) {
      toast.error(message(error));
      log("alert", "Answer failed", message(error));
      return false;
    } finally {
      activeAsk.current = null;
      setAsking(null);
    }
  };

  const sendFeedback = async (id: string, positive: boolean) => {
    try {
      const feedback = live
        ? (await api.feedback(id, positive)).feedback
        : positive
          ? ("positive" as const)
          : ("negative" as const);
      setCorpus((current) => ({
        ...current,
        messages: current.messages.map((item) =>
          item.role === "assistant" && item.id === id ? { ...item, feedback } : item,
        ),
      }));
      toast.success("Feedback recorded");
    } catch (error) {
      toast.error(message(error));
    }
  };

  const loadCases = async (kind: "sample" | "generated") => {
    try {
      if (!live) return kind === "sample" ? SAMPLE_CASES : DEMO_CASES;
      return kind === "sample" ? await api.sampleCases() : (await api.generateCases()).cases;
    } catch (error) {
      toast.error(message(error));
      return [];
    }
  };

  const runEvaluation: WorkspaceValue["runEvaluation"] = async (input) => {
    if (!corpus.files.length) {
      toast.error("Index a document first.");
      return;
    }
    const needsKey = input.mode === "ragas" || input.mode === "comparison" || input.generateAnswers;
    if (live && needsKey && !keyConfigured && !options.apiKey) {
      toast.error("Add a Groq API key in Settings to continue.");
      return;
    }
    setEvaluating(true);
    try {
      let result: unknown;
      if (live) {
        result = await api.evaluate({
          api_key: options.apiKey,
          model: options.model,
          mode: input.mode,
          pipeline: input.pipeline,
          top_k: options.topK,
          generate_answers: input.generateAnswers,
          cases: input.cases,
        });
      } else if (input.mode === "benchmark" || input.mode === "deterministic") {
        await wait(1200);
        result = input.mode === "benchmark" ? DEMO_BENCHMARK : DEMO_DETERMINISTIC;
      } else {
        throw new Error("This evaluation needs the connected backend and a Groq key.");
      }
      setEvaluations((runs) => [
        {
          id: uid(),
          mode: input.mode,
          pipeline: input.pipeline,
          at: Date.now(),
          demo: !live,
          result,
        },
        ...runs,
      ]);
      log("eval", "Evaluation finished", `${input.mode} · ${input.cases.length} questions`);
      toast.success("Evaluation finished");
    } catch (error) {
      toast.error(message(error));
      log("alert", "Evaluation failed", message(error));
    } finally {
      setEvaluating(false);
    }
  };

  const value: WorkspaceValue = {
    ...corpus,
    mode,
    connectionError,
    baseUrl,
    keyConfigured,
    models,
    options,
    indexProgress,
    asking,
    evaluating,
    evaluations,
    activity,
    exportUrl: live ? api.exportUrl : null,
    connect,
    useDemo: loadDemo,
    saveOptions: setOptions,
    refreshModels: async (apiKey) => {
      if (!live) {
        toast.info("Connect the backend to load the models available to your key.");
        return;
      }
      try {
        setModels(await api.models(apiKey));
        toast.success("Model options updated");
      } catch (error) {
        toast.error(message(error));
      }
    },
    uploadDocuments,
    clearDocuments: () => reset("documents"),
    clearChat: () => reset("chat"),
    ask,
    sendFeedback,
    loadCases,
    runEvaluation,
  };

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}
