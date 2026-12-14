import { describe, expect, it } from "vitest";
import { answerPoints, summarize, validateIndexSettings } from "@/lib/ragnexus/analytics";
import type { ChatMessage } from "@/lib/ragnexus/types";

const answer = (id: string, strategy: string, ms: number, retries = 0): ChatMessage => ({
  role: "assistant",
  id,
  query: "q" + id,
  content: "a",
  feedback: null,
  metrics: { strategy, total_time_ms: ms, retries },
});

describe("answer analytics", () => {
  it("averages response time and counts routes from the conversation", () => {
    const summary = summarize(
      answerPoints([
        { role: "user", content: "q1" },
        answer("1", "vector", 100),
        answer("2", "hybrid", 300, 1),
      ]),
    );
    expect(summary.total).toBe(2);
    expect(summary.avgLatencyMs).toBe(200);
    expect(summary.byStrategy.vector.count).toBe(1);
    expect(summary.byStrategy.hybrid.rewritten).toBe(1);
    expect(summary.retried).toBe(1);
    expect(summary.avgConfidence).toBeNull();
  });
});

describe("index settings limits", () => {
  it("requires the overlap to be smaller than the chunk size", () => {
    expect(validateIndexSettings(200, 200, 5)).toBe(
      "Chunk overlap must be smaller than chunk size.",
    );
  });
  it("enforces the backend ranges", () => {
    expect(validateIndexSettings(500, 100, 5)).toBeNull();
    expect(validateIndexSettings(1200, 100, 5)).toMatch(/Chunk size/);
    expect(validateIndexSettings(500, 100, 21)).toMatch(/Top K/);
  });
});
