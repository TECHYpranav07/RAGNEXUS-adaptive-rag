// The single place that talks to the RAGNEXUS backend. Paths and payloads mirror frontend/api.py.
import type {
  AssistantMessage,
  ChatMessage,
  EvaluationMode,
  IndexProgress,
  Pipeline,
  TestCase,
  WorkspaceInfo,
  WorkspaceSnapshot,
  Attempt,
} from "./types";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const envBackendUrl =
  typeof import.meta !== "undefined" && import.meta.env
    ? (import.meta.env["VITE_BACKEND_URL"] as string | undefined)?.trim()
    : undefined;

export const DEFAULT_BACKEND_URL = envBackendUrl || "http://127.0.0.1:8000";

const workspaceTokens = new Map<string, string>();
const TOKEN_STORAGE_PREFIX = "ragnexus.workspaceToken:";

function getStoredToken(root: string): string | undefined {
  const cached = workspaceTokens.get(root);
  if (cached) return cached;
  if (typeof window !== "undefined") {
    let stored: string | null;
    try {
      stored = window.sessionStorage.getItem(TOKEN_STORAGE_PREFIX + root);
    } catch {
      return undefined;
    }
    if (stored) {
      workspaceTokens.set(root, stored);
      return stored;
    }
  }
  return undefined;
}

function setStoredToken(root: string, token: string | undefined): void {
  if (!token) return;
  workspaceTokens.set(root, token);
  if (typeof window !== "undefined") {
    try {
      window.sessionStorage.setItem(TOKEN_STORAGE_PREFIX + root, token);
    } catch {
      /* Keep the token in memory when storage is unavailable. */
    }
  }
}

export function createApi(baseUrl: string) {
  const root = baseUrl.trim().replace(/\/+$/, "") + "/api";

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    // Send both credentials (cookie) and X-Workspace-Token header so sessions work
    // across localhost/127.0.0.1 and cross-site production origins (Vercel -> Render).
    const headers = new Headers(init.headers);
    const token = getStoredToken(root);
    if (token && !headers.has("X-Workspace-Token")) {
      headers.set("X-Workspace-Token", token);
    }
    const response = await fetch(root + path, { credentials: "include", ...init, headers });
    if (!response.ok) {
      let detail = response.statusText || "Request failed";
      try {
        const body: unknown = await response.json();
        if (
          body &&
          typeof body === "object" &&
          "detail" in body &&
          typeof body.detail === "string"
        ) {
          detail = body.detail;
        }
      } catch {
        // Keep the status text.
      }
      throw new ApiError(response.status, detail);
    }
    return (await response.json()) as T;
  }

  const json = (method: string, body: unknown): RequestInit => ({
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const activeToken = getStoredToken(root);
  const exportUrl = activeToken
    ? `${root}/chat/export?token=${encodeURIComponent(activeToken)}`
    : `${root}/chat/export`;

  return {
    exportUrl,
    workspace: async (signal?: AbortSignal) => {
      const info = await request<WorkspaceInfo>("/workspace", signal ? { signal } : {});
      setStoredToken(root, info.workspace_token);
      return info;
    },
    models: (apiKey: string) =>
      request<Record<string, string>>("/models", json("POST", { api_key: apiKey })),
    upload(files: File[], chunkSize: number, chunkOverlap: number, progressId: string) {
      const form = new FormData();
      for (const file of files) form.append("files", file);
      form.append("chunk_size", String(chunkSize));
      form.append("chunk_overlap", String(chunkOverlap));
      form.append("progress_id", progressId);
      return request<WorkspaceSnapshot & { warnings: string[] }>("/documents", {
        method: "POST",
        body: form,
      });
    },
    documentProgress: (id: string) => request<IndexProgress>("/documents/progress/" + id),
    clearDocuments: () => request<WorkspaceSnapshot>("/documents", { method: "DELETE" }),
    clearChat: () => request<WorkspaceSnapshot>("/chat", { method: "DELETE" }),
    ask: (body: { api_key: string; model: string; question: string; progress_id: string }) =>
      request<{ messages: ChatMessage[] }>("/chat", json("POST", body)),
    chatProgress: (id: string) =>
      request<{ stage?: string; attempt?: Attempt }>("/chat/progress/" + id),
    feedback: (id: string, positive: boolean) =>
      request<{ feedback: AssistantMessage["feedback"] }>(
        "/chat/" + encodeURIComponent(id) + "/feedback",
        json("POST", { positive }),
      ),
    sampleCases: () => request<TestCase[]>("/evaluation/sample"),
    generateCases: () =>
      request<{ cases: TestCase[]; total: number }>(
        "/evaluation/generate",
        json("POST", { max_per_category: 2, max_cases: 4 }),
      ),
    evaluate: (body: {
      api_key: string;
      model: string;
      mode: EvaluationMode;
      pipeline: Pipeline;
      top_k: number;
      generate_answers: boolean;
      cases: TestCase[];
    }) => request<unknown>("/evaluation", json("POST", body)),
  };
}

export type RagnexusApi = ReturnType<typeof createApi>;
