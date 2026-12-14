import { answerPoints, benchRows, summarize } from "./analytics";
import { useWorkspace } from "./workspace";

/** Metrics derived from the current conversation and the latest benchmark run. */
export function useStats() {
  const { messages, evaluations } = useWorkspace();
  const points = answerPoints(messages);
  const benchmark = evaluations.find((run) => run.mode === "benchmark") ?? null;
  return { points, summary: summarize(points), benchmark, bench: benchRows(benchmark?.result) };
}
