import { createFileRoute, Link } from "@tanstack/react-router";
import { formatDistanceToNow } from "date-fns";
import {
  Activity,
  AlertTriangle,
  BellRing,
  Boxes,
  CheckCircle2,
  FileStack,
  FlaskConical,
  Gauge as GaugeIcon,
  Info,
  MessagesSquare,
  PieChart as PieIcon,
  Timer,
  Trophy,
  Workflow,
  XCircle,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AXIS, ChartTip, GRID } from "@/components/dash/chart-tip";
import { Gauge } from "@/components/dash/gauge";
import { KpiCard } from "@/components/dash/kpi-card";
import {
  EmptyState,
  Panel,
  PanelHeader,
  StatusDot,
  StrategyBadge,
  type Tone,
} from "@/components/dash/panel";
import { PipelineDiagram } from "@/components/dash/pipeline-diagram";
import { Button } from "@/components/ui/button";
import { STRATEGY_META } from "@/lib/ragnexus/analytics";
import { STRATEGIES, type Strategy } from "@/lib/ragnexus/types";
import { useStats } from "@/lib/ragnexus/use-stats";
import { useWorkspace } from "@/lib/ragnexus/workspace";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Overview — RAGNEXUS" },
      {
        name: "description",
        content:
          "The whole RAGNEXUS adaptive retrieval system at a glance: documents, routing, response times and benchmark results.",
      },
      { property: "og:title", content: "Overview — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Documents, routing decisions, response times and benchmark results in one dashboard.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Overview,
});

const ACTIVITY_ICON = {
  connect: CheckCircle2,
  index: FileStack,
  ask: MessagesSquare,
  eval: FlaskConical,
  alert: AlertTriangle,
  clear: XCircle,
} as const;

function Overview() {
  const { files, chunks, mode, keyConfigured, options, activity, preview } = useWorkspace();
  const { points, summary, bench } = useStats();
  const latest = points.at(-1) ?? null;

  const counts = Object.fromEntries(
    STRATEGIES.map((name) => [name, summary.byStrategy[name].count]),
  ) as Record<Strategy, number>;
  const routeData = STRATEGIES.map((name) => ({
    name: STRATEGY_META[name].label,
    value: counts[name],
    fill: STRATEGY_META[name].color,
  })).filter((slice) => slice.value > 0);

  const hasKey = keyConfigured || Boolean(options.apiKey);
  const health: { label: string; tone: Tone; detail: string }[] = [
    {
      label: "Backend",
      tone: mode === "live" ? "good" : "warn",
      detail: mode === "live" ? "Connected" : "Not connected",
    },
    {
      label: "Vector · BM25 · PageIndex",
      tone: files.length ? (mode === "live" ? "good" : "warn") : "idle",
      detail: files.length
        ? mode === "live"
          ? "Indexes built"
          : "Sample library"
        : "Nothing indexed",
    },
    {
      label: "Groq API key",
      tone: hasKey ? "good" : "warn",
      detail: hasKey ? "Available" : "Not set",
    },
    {
      label: "Embeddings",
      tone: preview.dimensions ? "good" : "idle",
      detail: preview.dimensions ? `${preview.dimensions} dimensions` : "—",
    },
  ];

  const alerts: {
    tone: Tone;
    icon: typeof Info;
    text: string;
    to?: "/settings" | "/documents" | "/evaluation";
  }[] = [];
  if (mode === "demo")
    alerts.push({
      tone: "warn",
      icon: Info,
      text: "Demonstration data is shown. Connect your backend to see real results.",
      to: "/settings",
    });
  if (!files.length)
    alerts.push({
      tone: "warn",
      icon: FileStack,
      text: "No documents are indexed yet.",
      to: "/documents",
    });
  if (mode === "live" && !hasKey)
    alerts.push({
      tone: "warn",
      icon: AlertTriangle,
      text: "Add a Groq API key to generate answers.",
      to: "/settings",
    });
  if (summary.fallbacks > 0)
    alerts.push({
      tone: "warn",
      icon: AlertTriangle,
      text: `${summary.fallbacks} question(s) ended in the safe fallback — no sufficient context after retries.`,
    });
  if (summary.errors > 0)
    alerts.push({
      tone: "bad",
      icon: XCircle,
      text: `${summary.errors} answer(s) failed during generation.`,
    });
  if (summary.negative > 0)
    alerts.push({
      tone: "bad",
      icon: BellRing,
      text: `${summary.negative} answer(s) received negative feedback.`,
    });
  if (!bench.length && files.length)
    alerts.push({
      tone: "idle",
      icon: FlaskConical,
      text: "No benchmark has been run in this session.",
      to: "/evaluation",
    });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-primary">
            System overview
          </p>
          <h1 className="mt-1 text-3xl font-semibold md:text-4xl">
            Adaptive retrieval, <span className="text-brand">at a glance</span>
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
            Every question is routed to the retriever that fits it, graded, and answered only from
            your documents — with citations.
          </p>
        </div>
        <div className="flex gap-2">
          <Button asChild variant="outline">
            <Link to="/evaluation">
              <FlaskConical /> Run benchmark
            </Link>
          </Button>
          <Button asChild variant="brand">
            <Link to="/ask">
              <MessagesSquare /> Ask a question
            </Link>
          </Button>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Documents indexed"
          value={files.length}
          icon={FileStack}
          hint="PDF, DOCX and TXT"
        />
        <KpiCard
          label="Searchable chunks"
          value={chunks}
          icon={Boxes}
          color="var(--violet)"
          hint={`${options.chunkSize} characters · ${options.chunkOverlap} overlap`}
        />
        <KpiCard
          label="Questions answered"
          value={summary.total}
          icon={MessagesSquare}
          color="var(--success)"
          hint={`${summary.retried} needed a query rewrite`}
        />
        <KpiCard
          label="Avg. response time"
          value={summary.avgLatencyMs}
          unit="ms"
          icon={Timer}
          color="var(--warning)"
          hint="Routing, retrieval and generation"
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-12">
          <PanelHeader
            icon={Workflow}
            title="Adaptive workflow"
            description={
              latest
                ? "Highlighted route: the retriever chosen for the most recent question."
                : "How a question travels from router to cited answer."
            }
          />
          <div className="overflow-x-auto">
            <PipelineDiagram
              counts={counts}
              active={latest?.strategy ?? null}
              retried={summary.retried}
              fallbacks={summary.fallbacks}
            />
          </div>
        </Panel>
      </div>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-4">
          <PanelHeader
            icon={GaugeIcon}
            title="Router confidence"
            description="Average confidence of routing decisions"
          />
          <Gauge
            value={summary.avgConfidence}
            label={summary.total ? `Across ${summary.total} questions` : "No questions yet"}
          />
          <ul className="mt-4 space-y-2.5 border-t border-border pt-4">
            {health.map((item) => (
              <li key={item.label} className="flex items-center gap-2 text-sm">
                <StatusDot tone={item.tone} pulse={item.tone === "good"} />
                <span className="truncate text-muted-foreground">{item.label}</span>
                <span className="ml-auto shrink-0 text-xs font-medium text-foreground">
                  {item.detail}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
        <Panel className="xl:col-span-5">
          <PanelHeader
            icon={Activity}
            title="Response time"
            description="Per question, in the order asked"
          />
          {points.length ? (
            <div className="h-56">
              <ResponsiveContainer>
                <AreaChart data={points} margin={{ left: -14, right: 6, top: 6 }}>
                  <defs>
                    <linearGradient id="latency-fill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0" stopColor="var(--primary)" stopOpacity={0.5} />
                      <stop offset="1" stopColor="var(--primary)" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="index" tick={AXIS} tickLine={false} axisLine={false} />
                  <YAxis tick={AXIS} tickLine={false} axisLine={false} />
                  <Tooltip
                    content={<ChartTip unit=" ms" labelPrefix="Question " />}
                    cursor={{ stroke: "var(--primary)", strokeOpacity: 0.4 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="latencyMs"
                    name="Response time"
                    stroke="var(--primary)"
                    strokeWidth={2}
                    fill="url(#latency-fill)"
                    activeDot={{ r: 5 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState icon={Activity} title="No questions yet">
              Ask a question to start the trend.
            </EmptyState>
          )}
        </Panel>

        <Panel className="xl:col-span-3">
          <PanelHeader icon={PieIcon} title="Route mix" description="Which retriever answered" />
          {routeData.length ? (
            <>
              <div className="relative h-40">
                <ResponsiveContainer>
                  <PieChart>
                    <Pie
                      data={routeData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={48}
                      outerRadius={70}
                      paddingAngle={3}
                      stroke="none"
                    >
                      {routeData.map((slice) => (
                        <Cell key={slice.name} fill={slice.fill} />
                      ))}
                    </Pie>
                    <Tooltip content={<ChartTip unit=" questions" />} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
                  <div>
                    <p className="font-display text-2xl font-semibold">{summary.total}</p>
                    <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
                      routed
                    </p>
                  </div>
                </div>
              </div>
              <ul className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
                {STRATEGIES.map((name) => (
                  <li key={name} className="flex items-center gap-1.5 text-muted-foreground">
                    <span
                      className="size-2 rounded-full"
                      style={{ backgroundColor: STRATEGY_META[name].color }}
                    />
                    {STRATEGY_META[name].label}
                    <span className="ml-auto font-mono text-foreground">{counts[name]}</span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <EmptyState icon={PieIcon} title="No routes yet" />
          )}
        </Panel>
      </div>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-6 2xl:col-span-3">
          <PanelHeader
            icon={Trophy}
            title="4-way benchmark"
            description="Fact F1 by retrieval strategy (latest run)"
          />
          {bench.length ? (
            <div className="h-56">
              <ResponsiveContainer>
                <BarChart
                  data={bench.map((row) => ({ ...row, score: (row.factF1 ?? 0) * 100 }))}
                  margin={{ left: -14, right: 6, top: 6 }}
                >
                  <defs>
                    {bench.map((row) => (
                      <linearGradient
                        key={row.strategy}
                        id={`bar-${row.strategy}`}
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop offset="0" stopColor={row.color} stopOpacity={1} />
                        <stop offset="1" stopColor={row.color} stopOpacity={0.25} />
                      </linearGradient>
                    ))}
                  </defs>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <XAxis dataKey="label" tick={AXIS} tickLine={false} axisLine={false} />
                  <YAxis tick={AXIS} tickLine={false} axisLine={false} domain={[0, 100]} />
                  <Tooltip content={<ChartTip unit="%" />} cursor={{ fill: "oklch(1 0 0 / 4%)" }} />
                  <Bar dataKey="score" name="Fact F1" radius={[8, 8, 0, 0]}>
                    {bench.map((row) => (
                      <Cell key={row.strategy} fill={`url(#bar-${row.strategy})`} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={Trophy}
              title="No benchmark yet"
              action={
                <Button asChild size="sm" variant="outline" className="mt-1">
                  <Link to="/evaluation">Run the 4-way benchmark</Link>
                </Button>
              }
            >
              Compare Vector, BM25, PageIndex and Hybrid on the same questions.
            </EmptyState>
          )}
        </Panel>
        <Panel className="xl:col-span-6 2xl:col-span-3">
          <PanelHeader
            icon={MessagesSquare}
            title="Latest answer"
            description="Most recent routing decision"
          />
          {latest ? (
            <div className="space-y-3">
              <p className="line-clamp-2 text-sm font-medium text-foreground">{latest.question}</p>
              <div className="flex flex-wrap items-center gap-2">
                <StrategyBadge strategy={latest.strategy} />
                <span className="rounded-full border border-border px-2 py-0.5 text-xs text-muted-foreground">
                  {latest.outcome === "answered"
                    ? "Answered"
                    : latest.outcome === "fallback"
                      ? "Safe fallback"
                      : "Generation error"}
                </span>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-xs text-muted-foreground">
                  <span>Router confidence</span>
                  <span className="font-mono text-foreground">
                    {latest.confidence === null ? "—" : Math.round(latest.confidence * 100) + "%"}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-muted">
                  <div
                    className="bg-brand h-full rounded-full transition-[width] duration-700"
                    style={{ width: `${(latest.confidence ?? 0) * 100}%` }}
                  />
                </div>
              </div>
              <dl className="grid grid-cols-3 gap-2 text-center">
                {[
                  ["Time", latest.latencyMs + " ms"],
                  ["Retries", String(latest.retries)],
                  ["Citations", String(latest.citations)],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-lg bg-muted/40 py-2">
                    <dd className="font-mono text-sm font-medium text-foreground">{value}</dd>
                    <dt className="text-[10px] uppercase tracking-wider text-muted-foreground">
                      {label}
                    </dt>
                  </div>
                ))}
              </dl>
            </div>
          ) : (
            <EmptyState icon={MessagesSquare} title="No answers yet">
              Your latest routing decision will appear here.
            </EmptyState>
          )}
        </Panel>

        <Panel className="xl:col-span-6 2xl:col-span-3">
          <PanelHeader
            icon={Activity}
            title="Recent activity"
            description="What happened in this session"
          />
          {activity.length ? (
            <ol className="max-h-64 space-y-3 overflow-y-auto pr-1">
              {activity.slice(0, 8).map((event) => {
                const Icon = ACTIVITY_ICON[event.kind];
                return (
                  <li
                    key={event.id}
                    className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-start gap-3"
                  >
                    <span
                      className={`grid size-7 place-items-center rounded-full ${event.kind === "alert" ? "bg-destructive/15 text-destructive" : "bg-primary/10 text-primary"}`}
                    >
                      <Icon className="size-3.5" />
                    </span>
                    <div className="min-w-0">
                      <p className="truncate text-sm text-foreground">{event.title}</p>
                      {event.detail ? (
                        <p className="truncate text-xs text-muted-foreground">{event.detail}</p>
                      ) : null}
                    </div>
                    <span className="shrink-0 text-[11px] text-muted-foreground">
                      {event.at === null
                        ? "sample"
                        : formatDistanceToNow(event.at, { addSuffix: true })}
                    </span>
                  </li>
                );
              })}
            </ol>
          ) : (
            <EmptyState icon={Activity} title="Nothing yet">
              Indexing, questions and evaluations are listed here.
            </EmptyState>
          )}
        </Panel>

        <Panel className="xl:col-span-6 2xl:col-span-3">
          <PanelHeader
            icon={BellRing}
            title="Alerts"
            description="Things that need attention"
            demo={false}
          />
          {alerts.length ? (
            <ul className="space-y-2">
              {alerts.map((alert) => {
                const body = (
                  <>
                    <alert.icon
                      className={`mt-0.5 size-4 shrink-0 ${alert.tone === "bad" ? "text-destructive" : alert.tone === "warn" ? "text-warning" : "text-muted-foreground"}`}
                    />
                    <span className="text-sm text-foreground">{alert.text}</span>
                  </>
                );
                const className =
                  "flex items-start gap-2.5 rounded-lg border border-border bg-muted/30 px-3 py-2.5";
                return (
                  <li key={alert.text}>
                    {alert.to ? (
                      <Link
                        to={alert.to}
                        className={className + " transition-colors hover:border-primary/40"}
                      >
                        {body}
                      </Link>
                    ) : (
                      <div className={className}>{body}</div>
                    )}
                  </li>
                );
              })}
            </ul>
          ) : (
            <EmptyState icon={CheckCircle2} title="All clear">
              No issues detected in this session.
            </EmptyState>
          )}
        </Panel>
      </div>
    </div>
  );
}
