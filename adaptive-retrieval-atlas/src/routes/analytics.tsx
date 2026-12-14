import { createFileRoute, Link } from "@tanstack/react-router";
import {
  BarChart3,
  Grid3x3,
  LineChart as LineIcon,
  ListFilter,
  Radar as RadarIcon,
  Target,
  ThumbsUp,
} from "lucide-react";
import { useState } from "react";
import {
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  RadialBar,
  RadialBarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AXIS, ChartTip, GRID } from "@/components/dash/chart-tip";
import { DataTable } from "@/components/dash/data-table";
import { Heatmap } from "@/components/dash/heatmap";
import { EmptyState, PageHeader, Panel, PanelHeader, StrategyBadge } from "@/components/dash/panel";
import { Button } from "@/components/ui/button";
import { STRATEGY_META, summarize } from "@/lib/ragnexus/analytics";
import { STRATEGIES, type Strategy } from "@/lib/ragnexus/types";
import { useStats } from "@/lib/ragnexus/use-stats";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/analytics")({
  head: () => ({
    meta: [
      { title: "Analytics — RAGNEXUS" },
      {
        name: "description",
        content:
          "Deeper insight into routing decisions, response times, retries and benchmark quality across retrieval strategies.",
      },
      { property: "og:title", content: "Analytics — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Deeper insight into routing decisions, response times, retries and benchmark quality across retrieval strategies.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: AnalyticsPage,
});

const RADAR_AXES = [
  ["precision", "Precision@K"],
  ["recall", "Recall@K"],
  ["f1", "F1@K"],
  ["mrr", "MRR"],
  ["pageF1", "Page F1"],
  ["factF1", "Fact F1"],
] as const;

const OUTCOME_LABEL = { answered: "Answered", fallback: "Safe fallback", error: "Error" } as const;

function AnalyticsPage() {
  const { points, bench } = useStats();
  const [filter, setFilter] = useState<Strategy | "all">("all");
  const [hidden, setHidden] = useState<Strategy[]>([]);

  const visible = filter === "all" ? points : points.filter((point) => point.strategy === filter);
  const summary = summarize(visible);
  const firstTry = visible.filter(
    (point) => point.retries === 0 && point.outcome === "answered",
  ).length;
  const rewritten = visible.filter(
    (point) => point.retries > 0 && point.outcome === "answered",
  ).length;
  const unresolved = visible.length - firstTry - rewritten;
  const share = (count: number) => (visible.length ? (count / visible.length) * 100 : 0);
  const radial = [
    { name: "Safe fallback or error", value: share(unresolved), fill: "var(--warning)" },
    { name: "Answered after rewrite", value: share(rewritten), fill: "var(--violet)" },
    { name: "Answered first try", value: share(firstTry), fill: "var(--success)" },
  ];
  const radarData = RADAR_AXES.map(([key, label]) => ({
    metric: label,
    ...Object.fromEntries(
      bench.map((row) => [row.strategy, Number(((row[key] ?? 0) * 100).toFixed(1))]),
    ),
  }));
  const rated = summary.positive + summary.negative;

  if (!points.length && !bench.length) {
    return (
      <div>
        <PageHeader eyebrow="Insights" title="Analytics" />
        <Panel>
          <EmptyState
            icon={BarChart3}
            title="Nothing to analyze yet"
            action={
              <Button asChild variant="brand" size="sm" className="mt-2">
                <Link to="/ask">Ask a question</Link>
              </Button>
            }
          >
            Analytics are built from the questions you ask and the benchmarks you run in this
            session.
          </EmptyState>
        </Panel>
      </div>
    );
  }

  return (
    <div>
      <PageHeader
        eyebrow="Insights"
        title="Analytics"
        action={
          <div
            className="flex flex-wrap items-center gap-1.5"
            role="group"
            aria-label="Filter by retriever"
          >
            <ListFilter className="size-4 text-muted-foreground" />
            {(["all", ...STRATEGIES] as const).map((name) => (
              <button
                key={name}
                type="button"
                aria-pressed={filter === name}
                onClick={() => setFilter(name)}
                className={cn(
                  "rounded-full border px-3 py-1 text-xs transition-colors",
                  filter === name
                    ? "border-primary/60 bg-primary/10 text-foreground"
                    : "border-border text-muted-foreground hover:text-foreground",
                )}
              >
                {name === "all" ? "All routes" : STRATEGY_META[name].label}
              </button>
            ))}
          </div>
        }
      >
        Built from the questions asked and benchmarks run in this session.
      </PageHeader>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-8">
          <PanelHeader
            icon={LineIcon}
            title="Response time and retries"
            description="Bars are coloured by the retriever that answered; the line shows query rewrites"
          />
          {visible.length ? (
            <div className="h-72">
              <ResponsiveContainer>
                <ComposedChart data={visible} margin={{ left: -10, right: -18, top: 6 }}>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="index" tick={AXIS} tickLine={false} axisLine={false} />
                  <YAxis yAxisId="ms" tick={AXIS} tickLine={false} axisLine={false} />
                  <YAxis
                    yAxisId="retries"
                    orientation="right"
                    allowDecimals={false}
                    domain={[0, 2]}
                    tick={AXIS}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    content={<ChartTip labelPrefix="Question " />}
                    cursor={{ fill: "oklch(1 0 0 / 4%)" }}
                  />
                  <Bar
                    yAxisId="ms"
                    dataKey="latencyMs"
                    name="Response time (ms)"
                    radius={[6, 6, 0, 0]}
                    maxBarSize={38}
                    isAnimationActive={false}
                  >
                    {visible.map((point) => (
                      <Cell
                        key={point.id}
                        fill={
                          point.strategy
                            ? STRATEGY_META[point.strategy].color
                            : "var(--muted-foreground)"
                        }
                        fillOpacity={0.8}
                      />
                    ))}
                  </Bar>
                  <Line
                    yAxisId="retries"
                    type="stepAfter"
                    dataKey="retries"
                    name="Rewrites"
                    stroke="var(--foreground)"
                    strokeWidth={1.5}
                    dot={{ r: 3 }}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState icon={LineIcon} title="No questions for this route" />
          )}
        </Panel>

        <Panel className="xl:col-span-4">
          <PanelHeader icon={Target} title="Resolution" description="How questions were resolved" />
          {visible.length ? (
            <>
              <div className="h-44">
                <ResponsiveContainer>
                  <RadialBarChart
                    data={radial}
                    innerRadius="35%"
                    outerRadius="100%"
                    startAngle={90}
                    endAngle={-270}
                  >
                    <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
                    <RadialBar
                      dataKey="value"
                      background={{ fill: "var(--muted)" }}
                      cornerRadius={8}
                      isAnimationActive={false}
                    />
                    <Tooltip content={<ChartTip unit="%" />} />
                  </RadialBarChart>
                </ResponsiveContainer>
              </div>
              <ul className="mt-2 space-y-1.5 text-xs">
                {[...radial].reverse().map((item) => (
                  <li key={item.name} className="flex items-center gap-2 text-muted-foreground">
                    <span className="size-2 rounded-full" style={{ backgroundColor: item.fill }} />
                    {item.name}
                    <span className="ml-auto font-mono text-foreground">
                      {item.value.toFixed(0)}%
                    </span>
                  </li>
                ))}
              </ul>
              <p className="mt-3 flex items-center gap-2 border-t border-border pt-3 text-xs text-muted-foreground">
                <ThumbsUp className="size-3.5 text-success" />
                {rated
                  ? `${summary.positive} of ${rated} rated answers marked helpful`
                  : "No answers have been rated yet"}
              </p>
            </>
          ) : (
            <EmptyState icon={Target} title="No questions for this route" />
          )}
        </Panel>

        <Panel className="xl:col-span-6">
          <PanelHeader
            icon={RadarIcon}
            title="Strategy profile"
            description="Benchmark metrics per retriever — select a legend entry to hide it"
          />
          {bench.length ? (
            <div className="h-80">
              <ResponsiveContainer>
                <RadarChart data={radarData} outerRadius="72%">
                  <PolarGrid stroke={GRID} />
                  <PolarAngleAxis dataKey="metric" tick={AXIS} />
                  <Tooltip content={<ChartTip unit="%" />} />
                  <Legend
                    wrapperStyle={{ fontSize: 12, cursor: "pointer" }}
                    onClick={(entry) => {
                      const key = STRATEGIES.find((name) => name === entry.dataKey);
                      if (key)
                        setHidden((list) =>
                          list.includes(key) ? list.filter((item) => item !== key) : [...list, key],
                        );
                    }}
                  />
                  {bench.map((row) => (
                    <Radar
                      key={row.strategy}
                      dataKey={row.strategy}
                      name={row.label}
                      stroke={row.color}
                      fill={row.color}
                      fillOpacity={0.14}
                      strokeWidth={2}
                      hide={hidden.includes(row.strategy)}
                    />
                  ))}
                </RadarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={RadarIcon}
              title="No benchmark yet"
              action={
                <Button asChild size="sm" variant="outline" className="mt-1">
                  <Link to="/evaluation">Run the 4-way benchmark</Link>
                </Button>
              }
            >
              Run a benchmark to compare the four retrievers across six metrics.
            </EmptyState>
          )}
        </Panel>

        <Panel className="xl:col-span-6">
          <PanelHeader
            icon={Grid3x3}
            title="Route × outcome"
            description="How each retriever's questions ended (all routes)"
          />
          {points.length ? (
            <>
              <Heatmap
                rows={STRATEGIES.map((name) => STRATEGY_META[name].label)}
                columns={["First try", "After rewrite", "Fallback / error"]}
                values={STRATEGIES.map((name) => {
                  const stats = summarize(points).byStrategy[name];
                  return [stats.firstTry, stats.rewritten, stats.fallback];
                })}
              />
              <ul className="mt-4 space-y-2 border-t border-border pt-4">
                {STRATEGIES.map((name) => (
                  <li
                    key={name}
                    className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-3 text-xs"
                  >
                    <StrategyBadge strategy={name} />
                    <span className="truncate text-muted-foreground">
                      {STRATEGY_META[name].hint}
                    </span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <EmptyState icon={Grid3x3} title="No questions yet" />
          )}
        </Panel>

        <Panel className="xl:col-span-12">
          <PanelHeader
            icon={BarChart3}
            title="Question log"
            description={`${visible.length} ${visible.length === 1 ? "question" : "questions"} · search, sort, or filter by route above`}
          />
          <DataTable
            rows={visible}
            rowKey={(point) => point.id}
            searchText={(point) => point.question}
            placeholder="Search questions…"
            empty="No questions match."
            columns={[
              {
                key: "index",
                header: "#",
                sort: (point) => point.index,
                cell: (point) => (
                  <span className="font-mono text-muted-foreground">
                    {String(point.index).padStart(2, "0")}
                  </span>
                ),
              },
              {
                key: "question",
                header: "Question",
                sort: (point) => point.question,
                cell: (point) => <span className="line-clamp-2 min-w-56">{point.question}</span>,
              },
              {
                key: "strategy",
                header: "Route",
                sort: (point) => point.strategy ?? "",
                cell: (point) => <StrategyBadge strategy={point.strategy} />,
              },
              {
                key: "confidence",
                header: "Confidence",
                align: "right",
                sort: (point) => point.confidence ?? -1,
                cell: (point) =>
                  point.confidence === null ? "—" : Math.round(point.confidence * 100) + "%",
              },
              {
                key: "latency",
                header: "Time",
                align: "right",
                sort: (point) => point.latencyMs,
                cell: (point) => point.latencyMs + " ms",
              },
              {
                key: "retries",
                header: "Rewrites",
                align: "right",
                sort: (point) => point.retries,
                cell: (point) => point.retries,
              },
              {
                key: "citations",
                header: "Citations",
                align: "right",
                sort: (point) => point.citations,
                cell: (point) => point.citations,
              },
              {
                key: "outcome",
                header: "Outcome",
                sort: (point) => point.outcome,
                cell: (point) => (
                  <span
                    className={cn(
                      "text-xs font-medium",
                      point.outcome === "answered"
                        ? "text-success"
                        : point.outcome === "fallback"
                          ? "text-warning"
                          : "text-destructive",
                    )}
                  >
                    {OUTCOME_LABEL[point.outcome]}
                  </span>
                ),
              },
            ]}
          />
        </Panel>
      </div>
    </div>
  );
}
