import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { STRATEGY_META, toStrategy } from "@/lib/ragnexus/analytics";
import { useWorkspace } from "@/lib/ragnexus/workspace";

export function Panel({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <section className={cn("panel p-5 transition-colors hover:border-primary/25", className)}>
      {children}
    </section>
  );
}

export function PanelHeader({
  title,
  description,
  icon: Icon,
  action,
  demo = true,
}: {
  title: string;
  description?: string;
  icon?: LucideIcon;
  action?: ReactNode;
  /** Shows the demo tag while sample data is in use. */
  demo?: boolean;
}) {
  return (
    <header className="mb-4 grid grid-cols-[minmax(0,1fr)_auto] items-start gap-3">
      <div className="flex min-w-0 items-start gap-3">
        {Icon ? (
          <span className="mt-0.5 grid size-8 shrink-0 place-items-center rounded-lg border border-primary/20 bg-primary/10 text-primary">
            <Icon className="size-4" />
          </span>
        ) : null}
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-foreground">{title}</h2>
          {description ? (
            <p className="mt-0.5 text-xs text-muted-foreground">{description}</p>
          ) : null}
        </div>
      </div>
      <div className="flex shrink-0 items-center gap-2">
        {demo ? <DemoTag /> : null}
        {action}
      </div>
    </header>
  );
}

/** Rendered only while the app shows demonstration data. */
export function DemoTag({ className }: { className?: string }) {
  const { mode } = useWorkspace();
  if (mode !== "demo") return null;
  return (
    <span
      title="Demonstration data — not real results"
      className={cn(
        "shrink-0 whitespace-nowrap rounded-full border border-warning/40 bg-warning/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-warning",
        className,
      )}
    >
      Demo
    </span>
  );
}

export function StrategyBadge({ strategy }: { strategy: unknown }) {
  const key = toStrategy(strategy);
  if (!key) return <span className="text-xs text-muted-foreground">—</span>;
  const meta = STRATEGY_META[key];
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium"
      style={{
        color: meta.color,
        borderColor: `color-mix(in oklab, ${meta.color} 40%, transparent)`,
        backgroundColor: `color-mix(in oklab, ${meta.color} 12%, transparent)`,
      }}
    >
      <span className="size-1.5 rounded-full" style={{ backgroundColor: meta.color }} />
      {meta.label}
    </span>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  children,
  action,
}: {
  icon: LucideIcon;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="flex h-full min-h-40 flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border px-6 py-8 text-center">
      <span className="grid size-10 place-items-center rounded-full bg-muted text-muted-foreground">
        <Icon className="size-5" />
      </span>
      <p className="text-sm font-medium text-foreground">{title}</p>
      {children ? <p className="max-w-sm text-xs text-muted-foreground">{children}</p> : null}
      {action}
    </div>
  );
}

const TONES = {
  good: "bg-success text-success",
  warn: "bg-warning text-warning",
  bad: "bg-destructive text-destructive",
  idle: "bg-muted-foreground text-muted-foreground",
} as const;
export type Tone = keyof typeof TONES;

export function StatusDot({ tone, pulse = false }: { tone: Tone; pulse?: boolean }) {
  return (
    <span
      className={cn("inline-block size-2 shrink-0 rounded-full", TONES[tone], pulse && "pulse-dot")}
    />
  );
}

export function PageHeader({
  eyebrow,
  title,
  children,
  action,
}: {
  eyebrow: string;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-primary">{eyebrow}</p>
        <h1 className="mt-1 text-2xl font-semibold text-foreground md:text-3xl">{title}</h1>
        {children ? (
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">{children}</p>
        ) : null}
      </div>
      {action}
    </div>
  );
}
