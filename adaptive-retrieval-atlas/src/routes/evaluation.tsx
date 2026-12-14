import { createFileRoute } from "@tanstack/react-router";
import {
  Download,
  FileJson,
  FlaskConical,
  Grid3x3,
  ListChecks,
  Loader2,
  Play,
  Route as RouteIcon,
  Sparkles,
  Trophy,
  Upload,
} from "lucide-react";
import { useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { toast } from "sonner";
import { AXIS, ChartTip, GRID } from "@/components/dash/chart-tip";
import { DataTable } from "@/components/dash/data-table";
import { Gauge } from "@/components/dash/gauge";
import { Heatmap } from "@/components/dash/heatmap";
import {
  DemoTag,
  EmptyState,
  PageHeader,
  Panel,
  PanelHeader,
  StrategyBadge,
} from "@/components/dash/panel";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  STRATEGY_META,
  benchRows,
  metricName,
  num,
  pct,
  type BenchRow,
} from "@/lib/ragnexus/analytics";
import {
  STRATEGIES,
  type BenchmarkResult,
  type DeterministicResult,
  type EvaluationMode,
  type EvaluationRun,
  type Pipeline,
  type TestCase,
} from "@/lib/ragnexus/types";
import { useWorkspace } from "@/lib/ragnexus/workspace";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/evaluation")({
  head: () => ({
    meta: [
      { title: "Evaluation — RAGNEXUS" },
      {
        name: "description",
        content:
          "Run the same questions across Vector, BM25, PageIndex and Hybrid retrieval and compare quality and latency.",
      },
      { property: "og:title", content: "Evaluation — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Run the same questions across Vector, BM25, PageIndex and Hybrid retrieval and compare quality and latency.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: EvaluationPage,
});

const MODES: { value: EvaluationMode; label: string; hint: string }[] = [
  {
    value: "benchmark",
    label: "Compare all retrieval strategies",
    hint: "4-way benchmark on identical questions",
  },
  {
    value: "deterministic",
    label: "Score one retrieval pipeline",
    hint: "Deterministic metrics, no LLM judging",
  },
  { value: "ragas", label: "RAGAS quality metrics", hint: "Needs a Groq key" },
  { value: "comparison", label: "Direct LLM vs RAG", hint: "Needs a Groq key" },
];

const PIPELINES: { value: Pipeline; label: string }[] = [
  { value: "adaptive", label: "Adaptive routing" },
  ...STRATEGIES.map((name) => ({ value: name, label: STRATEGY_META[name].label })),
];

const BENCH_METRICS = [
  { key: "factF1", label: "Fact F1", percent: true },
  { key: "recall", label: "Recall@K", percent: true },
  { key: "precision", label: "Precision@K", percent: true },
  { key: "mrr", label: "MRR", percent: true },
  { key: "latency", label: "Latency", percent: false },
] as const satisfies readonly { key: keyof BenchRow; label: string; percent: boolean }[];

function EvaluationPage() {
  const { files, evaluations, evaluating, runEvaluation, loadCases } = useWorkspace();
  const [mode, setMode] = useState<EvaluationMode>("benchmark");
  const [pipeline, setPipeline] = useState<Pipeline>("adaptive");
  const [generateAnswers, setGenerateAnswers] = useState(false);
  const [casesText, setCasesText] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const run = evaluations.find((item) => item.id === selected) ?? evaluations[0] ?? null;
  const showPipeline = mode === "ragas" || mode === "deterministic";
  const showGenerate = mode === "benchmark" || mode === "deterministic";

  const fill = async (kind: "sample" | "generated") => {
    const cases = await loadCases(kind);
    if (!cases.length) return;
    setCasesText(JSON.stringify(cases, null, 2));
    toast.success(`${cases.length} test cases loaded`);
  };

  const parseCases = (text: string): TestCase[] | null => {
    try {
      const parsed: unknown = JSON.parse(text);
      if (!Array.isArray(parsed) || !parsed.length) return null;
      return parsed as TestCase[];
    } catch {
      return null;
    }
  };

  const submit = async () => {
    const cases = parseCases(casesText);
    if (!cases) {
      toast.error("Load or enter a JSON array of test cases.");
      return;
    }
    setSelected(null);
    await runEvaluation({
      mode,
      pipeline,
      generateAnswers: showGenerate && generateAnswers,
      cases,
    });
  };

  return (
    <div>
      <PageHeader eyebrow="Retrieval & quality" title="Evaluation">
        Run the same questions across retrieval strategies and review honest, measured results —
        metrics that cannot be computed are shown as unavailable, never invented.
      </PageHeader>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-4 xl:self-start">
          <PanelHeader icon={FlaskConical} title="New evaluation" demo={false} />
          <div className="space-y-4">
            <div>
              <Label htmlFor="eval-mode">Evaluation type</Label>
              <Select value={mode} onValueChange={(value) => setMode(value as EvaluationMode)}>
                <SelectTrigger id="eval-mode" className="mt-1.5 bg-background/40">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {MODES.map((item) => (
                    <SelectItem key={item.value} value={item.value}>
                      {item.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="mt-1 text-xs text-muted-foreground">
                {MODES.find((item) => item.value === mode)?.hint}
              </p>
            </div>

            {showPipeline ? (
              <div>
                <Label htmlFor="eval-pipeline">Retrieval pipeline</Label>
                <Select value={pipeline} onValueChange={(value) => setPipeline(value as Pipeline)}>
                  <SelectTrigger id="eval-pipeline" className="mt-1.5 bg-background/40">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {PIPELINES.map((item) => (
                      <SelectItem key={item.value} value={item.value}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            ) : null}

            {showGenerate ? (
              <div className="flex items-center justify-between gap-3 rounded-lg bg-muted/30 px-3 py-2.5">
                <Label
                  htmlFor="generate-answers"
                  className="text-sm font-normal text-muted-foreground"
                >
                  Also generate answers with the LLM (slower)
                </Label>
                <Switch
                  id="generate-answers"
                  checked={generateAnswers}
                  onCheckedChange={setGenerateAnswers}
                />
              </div>
            ) : null}

            <div>
              <Label htmlFor="test-cases">Test cases (JSON)</Label>
              <div className="mt-1.5 flex flex-wrap gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void fill("generated")}
                  disabled={!files.length}
                >
                  <Sparkles /> Generate from documents
                </Button>
                <Button variant="outline" size="sm" onClick={() => void fill("sample")}>
                  <ListChecks /> Sample questions
                </Button>
                <Button variant="outline" size="sm" onClick={() => fileInput.current?.click()}>
                  <Upload /> Import JSON
                </Button>
                <input
                  ref={fileInput}
                  type="file"
                  accept=".json,application/json"
                  className="sr-only"
                  aria-label="Import test cases from a JSON file"
                  onChange={async (event) => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (!file) return;
                    const text = await file.text();
                    const cases = parseCases(text);
                    if (!cases) {
                      toast.error("Import a JSON file containing a nonempty array of test cases.");
                      return;
                    }
                    setCasesText(JSON.stringify(cases, null, 2));
                    toast.success(`${cases.length} test cases loaded`);
                  }}
                />
              </div>
              <Textarea
                id="test-cases"
                value={casesText}
                onChange={(event) => setCasesText(event.target.value)}
                rows={9}
                spellCheck={false}
                placeholder='[{"question": "…", "ground_truth": "…"}]'
                className="mt-2 bg-background/40 font-mono text-xs"
              />
            </div>

            <Button
              variant="brand"
              className="w-full"
              disabled={evaluating}
              onClick={() => void submit()}
            >
              {evaluating ? <Loader2 className="animate-spin" /> : <Play />}
              {evaluating ? "Running evaluation…" : "Run evaluation"}
            </Button>
          </div>
        </Panel>

        <div className="space-y-4 xl:col-span-8">
          {evaluations.length > 1 ? (
            <div className="flex flex-wrap gap-2" role="tablist" aria-label="Evaluation runs">
              {evaluations.map((item, i) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={item.id === run?.id}
                  onClick={() => setSelected(item.id)}
                  className={cn(
                    "rounded-full border px-3 py-1 text-xs transition-colors",
                    item.id === run?.id
                      ? "border-primary/60 bg-primary/10 text-foreground"
                      : "border-border text-muted-foreground hover:text-foreground",
                  )}
                >
                  Run {evaluations.length - i} · {item.mode}
                  {item.demo ? " · demo" : ""}
                </button>
              ))}
            </div>
          ) : null}

          {evaluating ? (
            <div className="space-y-4" aria-busy="true" aria-label="Running evaluation">
              <Skeleton className="h-72 rounded-2xl" />
              <Skeleton className="h-48 rounded-2xl" />
            </div>
          ) : run ? (
            <Results run={run} />
          ) : (
            <Panel>
              <EmptyState icon={Trophy} title="No evaluation results yet">
                Load test cases and run an evaluation to see how the retrieval strategies compare.
              </EmptyState>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}

function download(run: EvaluationRun) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(run.result, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = `ragnexus-${run.mode}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Results({ run }: { run: EvaluationRun }) {
  const downloadButton = (
    <Button variant="outline" size="sm" onClick={() => download(run)}>
      <Download /> JSON
    </Button>
  );
  if (run.mode === "benchmark")
    return <BenchmarkResults result={run.result as BenchmarkResult} action={downloadButton} />;
  if (run.mode === "deterministic")
    return (
      <DeterministicResults result={run.result as DeterministicResult} action={downloadButton} />
    );
  return <GenericResults run={run} action={downloadButton} />;
}

function BenchmarkResults({
  result,
  action,
}: {
  result: BenchmarkResult;
  action: React.ReactNode;
}) {
  const [metric, setMetric] = useState<(typeof BENCH_METRICS)[number]["key"]>("factF1");
  const rows = benchRows(result);
  const active = BENCH_METRICS.find((item) => item.key === metric) ?? BENCH_METRICS[0];
  const data = rows.map((row) => ({
    ...row,
    score: active.percent ? (row[active.key] ?? 0) * 100 : (row[active.key] ?? 0),
  }));
  const cases = result.results ?? [];
  const best = rows.reduce<BenchRow | null>(
    (top, row) => ((row.factF1 ?? -1) > (top?.factF1 ?? -1) ? row : top),
    null,
  );

  return (
    <>
      <div className="grid gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-8">
          <PanelHeader
            icon={Trophy}
            title="Retrieval quality by strategy"
            description={`${result.total_test_cases} questions · top ${result.top_k ?? "K"} passages · averaged over the same questions`}
            action={action}
          />
          <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Metric">
            {BENCH_METRICS.map((item) => (
              <button
                key={item.key}
                type="button"
                aria-pressed={item.key === metric}
                onClick={() => setMetric(item.key)}
                className={cn(
                  "rounded-full border px-3 py-1 text-xs transition-colors",
                  item.key === metric
                    ? "border-primary/60 bg-primary/10 text-foreground"
                    : "border-border text-muted-foreground hover:text-foreground",
                )}
              >
                {item.label}
              </button>
            ))}
          </div>
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={data} margin={{ left: -10, right: 6, top: 6 }}>
                <defs>
                  {rows.map((row) => (
                    <linearGradient
                      key={row.strategy}
                      id={`eval-bar-${row.strategy}`}
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop offset="0" stopColor={row.color} />
                      <stop offset="1" stopColor={row.color} stopOpacity={0.2} />
                    </linearGradient>
                  ))}
                </defs>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="label" tick={AXIS} tickLine={false} axisLine={false} />
                <YAxis
                  tick={AXIS}
                  tickLine={false}
                  axisLine={false}
                  {...(active.percent ? { domain: [0, 100] } : {})}
                />
                <Tooltip
                  content={<ChartTip unit={active.percent ? "%" : " ms"} />}
                  cursor={{ fill: "oklch(1 0 0 / 4%)" }}
                />
                <Bar dataKey="score" name={active.label} radius={[8, 8, 0, 0]}>
                  {rows.map((row) => (
                    <Cell key={row.strategy} fill={`url(#eval-bar-${row.strategy})`} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {best ? (
            <p className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              Highest Fact F1 in this run: <StrategyBadge strategy={best.strategy} />
              <span className="font-mono text-foreground">{pct(best.factF1)}</span>
            </p>
          ) : null}
        </Panel>
        <Panel className="lg:col-span-4">
          <PanelHeader
            icon={RouteIcon}
            title="Router accuracy"
            description="Did the router pick the expected strategy?"
          />
          <Gauge
            value={result.routing_summary ? result.routing_summary.accuracy : null}
            label={
              result.routing_summary
                ? `${result.routing_summary.correct} of ${result.routing_summary.total_labeled} labeled questions`
                : "No labeled questions in this run"
            }
          />
        </Panel>
      </div>

      <div>
        <Panel>
          <PanelHeader
            icon={ListChecks}
            title="Comparison table"
            description="Search and sort every measured metric"
          />
          <DataTable
            rows={rows}
            rowKey={(row) => row.strategy}
            searchText={(row) => row.label}
            placeholder="Filter strategies…"
            columns={[
              {
                key: "strategy",
                header: "Strategy",
                sort: (row) => row.label,
                cell: (row) => <StrategyBadge strategy={row.strategy} />,
              },
              {
                key: "latency",
                header: "Latency",
                align: "right",
                sort: (row) => row.latency ?? 0,
                cell: (row) => (row.latency === null ? "—" : row.latency + " ms"),
              },
              {
                key: "precision",
                header: "Precision@K",
                align: "right",
                sort: (row) => row.precision ?? -1,
                cell: (row) => pct(row.precision),
              },
              {
                key: "recall",
                header: "Recall@K",
                align: "right",
                sort: (row) => row.recall ?? -1,
                cell: (row) => pct(row.recall),
              },
              {
                key: "factF1",
                header: "Fact F1",
                align: "right",
                sort: (row) => row.factF1 ?? -1,
                cell: (row) => pct(row.factF1),
              },
              {
                key: "overlap",
                header: "Ref. overlap",
                align: "right",
                sort: (row) => row.overlap ?? -1,
                cell: (row) => pct(row.overlap),
              },
              {
                key: "errors",
                header: "Errors",
                align: "right",
                sort: (row) => row.errors,
                cell: (row) => row.errors,
              },
            ]}
          />
        </Panel>
      </div>

      {cases.length ? (
        <Panel>
          <PanelHeader
            icon={Grid3x3}
            title="Same question, four retrievers"
            description="Fact F1 per question and strategy — brighter is better"
          />
          <Heatmap
            rows={cases.map((item, i) => `${String(i + 1).padStart(2, "0")} ${item.question}`)}
            columns={STRATEGIES.map((name) => STRATEGY_META[name].label)}
            values={cases.map((item) =>
              STRATEGIES.map((name) => num(item.strategies?.[name]?.["fact_f1"]) ?? 0),
            )}
            format={(value) => (value * 100).toFixed(0) + "%"}
          />
        </Panel>
      ) : null}
    </>
  );
}

const OUTCOMES = [
  ["covered", "Covered", "text-success border-success/30 bg-success/10"],
  ["partial", "Partial", "text-warning border-warning/30 bg-warning/10"],
  ["miss", "Missed", "text-destructive border-destructive/30 bg-destructive/10"],
  ["unscored", "Unscored", "text-muted-foreground border-border bg-muted/30"],
] as const;

const METRIC_GROUPS: [string, string[]][] = [
  ["Retrieval", ["precision_at_k", "recall_at_k", "f1_at_k", "mrr"]],
  ["Evidence coverage", ["fact_precision", "fact_recall", "fact_f1", "page_f1"]],
  ["Answer quality", ["answer_correctness", "faithfulness", "ground_truth_overlap"]],
];

function DeterministicResults({
  result,
  action,
}: {
  result: DeterministicResult;
  action: React.ReactNode;
}) {
  const outcomes = result.scoring_coverage?.outcomes ?? {};
  const questions = result.per_question ?? [];
  return (
    <>
      <Panel>
        <PanelHeader
          icon={ListChecks}
          title={`${PIPELINES.find((item) => item.value === result.pipeline)?.label ?? result.pipeline} pipeline`}
          description={`${result.scoring_coverage?.scored_questions ?? 0} of ${result.num_questions} questions had usable ground truth`}
          action={action}
        />
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {OUTCOMES.map(([key, label, tone]) => (
            <div key={key} className={cn("rounded-xl border px-4 py-3", tone)}>
              <p className="font-display text-2xl font-semibold">{outcomes[key] ?? 0}</p>
              <p className="text-xs">{label}</p>
            </div>
          ))}
        </div>
        <div className="mt-5 grid gap-5 md:grid-cols-3">
          {METRIC_GROUPS.map(([title, keys]) => (
            <div key={title}>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                {title}
              </h3>
              <ul className="space-y-2.5">
                {keys
                  .filter((key) => key in result.aggregate)
                  .map((key) => {
                    const value = num(result.aggregate[key]);
                    return (
                      <li key={key}>
                        <div className="flex justify-between text-xs">
                          <span className="text-foreground">{metricName(key)}</span>
                          <span className="font-mono text-muted-foreground">
                            {value === null ? "Unavailable" : pct(value)}
                          </span>
                        </div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-muted">
                          <div
                            className="bg-brand h-full rounded-full"
                            style={{ width: `${Math.max(0, Math.min(1, value ?? 0)) * 100}%` }}
                          />
                        </div>
                      </li>
                    );
                  })}
              </ul>
            </div>
          ))}
        </div>
      </Panel>

      <div className="grid gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-8">
          <PanelHeader icon={ListChecks} title="Question by question" />
          <DataTable
            rows={questions.map((item, i): Record<string, unknown> => ({
              ...item,
              _id: String(i),
            }))}
            rowKey={(row) => String(row["_id"])}
            searchText={(row) => String(row["question"] ?? "")}
            placeholder="Search questions…"
            columns={[
              {
                key: "question",
                header: "Question",
                sort: (row) => String(row["question"] ?? ""),
                cell: (row) => (
                  <span className="line-clamp-2 min-w-48">{String(row["question"] ?? "")}</span>
                ),
              },
              {
                key: "outcome",
                header: "Outcome",
                sort: (row) => String(row["outcome"] ?? ""),
                cell: (row) => (
                  <span className="capitalize">{String(row["outcome"] ?? "unscored")}</span>
                ),
              },
              {
                key: "route",
                header: "Routed",
                cell: (row) => (
                  <StrategyBadge strategy={row["routed_strategy"] ?? row["expected_strategy"]} />
                ),
              },
              {
                key: "recall",
                header: "Recall@K",
                align: "right",
                sort: (row) => num(row["recall_at_k"]) ?? -1,
                cell: (row) => pct(row["recall_at_k"]),
              },
              {
                key: "fact",
                header: "Fact F1",
                align: "right",
                sort: (row) => num(row["fact_f1"]) ?? -1,
                cell: (row) => pct(row["fact_f1"]),
              },
            ]}
          />
        </Panel>
        <Panel className="lg:col-span-4">
          <PanelHeader icon={RouteIcon} title="Router accuracy" />
          <Gauge
            value={result.routing_summary ? result.routing_summary.accuracy : null}
            label={
              result.routing_summary
                ? `${result.routing_summary.correct} of ${result.routing_summary.total_labeled} labeled questions`
                : "No labeled questions in this run"
            }
          />
        </Panel>
      </div>
    </>
  );
}

/** RAGAS and Direct-vs-RAG results: shows whatever numeric scores the backend returned. */
function GenericResults({ run, action }: { run: EvaluationRun; action: React.ReactNode }) {
  const result = (run.result ?? {}) as Record<string, unknown>;
  const warning = typeof result["warning"] === "string" ? result["warning"] : null;
  const tables: [string, Record<string, unknown>][] = [];
  const aggregate = result["aggregate"];
  if (aggregate && typeof aggregate === "object")
    tables.push(["Score", aggregate as Record<string, unknown>]);
  const summary = result["summary"];
  if (summary && typeof summary === "object") {
    const parts = summary as Record<string, unknown>;
    for (const [key, label] of [
      ["direct_llm", "Direct LLM"],
      ["hybrid_rag", "Hybrid RAG"],
    ] as const) {
      const part = parts[key];
      if (part && typeof part === "object") tables.push([label, part as Record<string, unknown>]);
    }
  }
  const names = Array.from(new Set(tables.flatMap(([, table]) => Object.keys(table))));
  return (
    <Panel>
      <PanelHeader
        icon={FileJson}
        title={run.mode === "ragas" ? "RAGAS quality metrics" : "Direct LLM vs RAG"}
        action={action}
      />
      {warning ? (
        <p className="mb-3 rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-sm text-warning">
          {warning}
        </p>
      ) : null}
      {names.length ? (
        <div className="overflow-x-auto rounded-xl border border-border">
          <table className="w-full text-sm">
            <thead className="bg-muted/40 text-xs uppercase tracking-wider text-muted-foreground">
              <tr>
                <th scope="col" className="px-3 py-2.5 text-left font-medium">
                  Metric
                </th>
                {tables.map(([label]) => (
                  <th key={label} scope="col" className="px-3 py-2.5 text-right font-medium">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {names.map((name) => (
                <tr key={name} className="border-t border-border">
                  <td className="px-3 py-2.5">{metricName(name)}</td>
                  {tables.map(([label, table]) => {
                    const value = num(table[name]);
                    return (
                      <td key={label} className="px-3 py-2.5 text-right font-mono">
                        {value === null ? "Unavailable" : value.toFixed(3)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <EmptyState icon={FileJson} title="No scores were returned">
          Download the JSON to inspect the full response.
        </EmptyState>
      )}
      <DemoTag className="mt-3 inline-block" />
    </Panel>
  );
}
