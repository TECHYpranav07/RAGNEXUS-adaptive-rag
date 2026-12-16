import { Link, useRouterState } from "@tanstack/react-router";
import {
  BarChart3,
  FlaskConical,
  LayoutDashboard,
  Library,
  Menu,
  MessagesSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  X,
} from "lucide-react";
import { useState, type ReactNode } from "react";
import { BrandMark } from "@/components/brand-mark";
import { StatusDot } from "@/components/dash/panel";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useWorkspace } from "@/lib/ragnexus/workspace";
import { DEFAULT_BACKEND_URL } from "@/lib/ragnexus/api";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/ask", label: "Ask documents", icon: MessagesSquare },
  { to: "/documents", label: "Document library", icon: Library },
  { to: "/evaluation", label: "Evaluation", icon: FlaskConical },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/settings", label: "Settings", icon: Settings },
] as const;

export function AppShell({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const { mode, files, chunks, options, models, baseUrl, connect, useDemo, connectionError } =
    useWorkspace();
  const current = NAV.find((item) => item.to === pathname);
  const modelLabel =
    Object.entries(models).find(([, id]) => id === options.model)?.[0] ?? options.model;

  const status =
    mode === "live"
      ? { tone: "good" as const, text: "Live backend" }
      : mode === "demo"
        ? { tone: "warn" as const, text: "Demo data" }
        : mode === "offline"
          ? { tone: "warn" as const, text: "Disconnected" }
          : { tone: "idle" as const, text: "Connecting…" };

  return (
    <div className="relative flex min-h-screen">
      <div className="grid-backdrop pointer-events-none fixed inset-0" aria-hidden="true" />

      {mobileOpen ? (
        <button
          type="button"
          aria-label="Close navigation"
          className="fixed inset-0 z-30 bg-background/70 backdrop-blur-sm md:hidden"
          onClick={() => setMobileOpen(false)}
        />
      ) : null}

      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex flex-col border-r border-sidebar-border bg-sidebar/85 backdrop-blur-xl transition-[width,translate] duration-300 md:sticky md:top-0 md:h-screen md:translate-x-0",
          collapsed ? "md:w-[72px]" : "md:w-60",
          mobileOpen ? "w-64 translate-x-0" : "w-64 -translate-x-full",
        )}
      >
        <div className="flex h-16 items-center gap-3 px-4">
          <BrandMark className="size-9 shrink-0" />
          <div className={cn("min-w-0", collapsed && "md:hidden")}>
            <p className="font-display text-base font-bold tracking-wide text-foreground">
              RAGNEXUS
            </p>
            <p className="truncate text-[11px] text-muted-foreground">Adaptive retrieval</p>
          </div>
          <button
            type="button"
            className="ml-auto text-muted-foreground md:hidden"
            aria-label="Close navigation"
            onClick={() => setMobileOpen(false)}
          >
            <X className="size-5" />
          </button>
        </div>

        <nav aria-label="Main" className="flex-1 space-y-1 px-3 py-3">
          {NAV.map(({ to, label, icon: Icon }) => (
            <Link
              key={to}
              to={to}
              onClick={() => setMobileOpen(false)}
              title={label}
              activeOptions={{ exact: true }}
              className="group relative flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground"
              activeProps={{
                className: "bg-sidebar-accent text-foreground panel-glow [&_svg]:text-primary",
              }}
            >
              <Icon className="size-[18px] shrink-0 transition-transform group-hover:scale-110" />
              <span className={cn("truncate", collapsed && "md:hidden")}>{label}</span>
            </Link>
          ))}
        </nav>

        <div className="space-y-3 border-t border-sidebar-border p-3">
          <div
            className={cn("rounded-lg bg-sidebar-accent/60 p-3 text-xs", collapsed && "md:hidden")}
          >
            <div className="flex items-center gap-2 font-medium text-foreground">
              <StatusDot tone={status.tone} pulse={mode !== "demo"} />
              {status.text}
            </div>
            <p className="mt-1 text-muted-foreground">
              {files.length} {files.length === 1 ? "document" : "documents"} ·{" "}
              {chunks.toLocaleString("en-US")} chunks
            </p>
          </div>
          <button
            type="button"
            onClick={() => setCollapsed((value) => !value)}
            className="hidden w-full items-center gap-3 rounded-lg px-3 py-2 text-sm text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground md:flex"
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? (
              <PanelLeftOpen className="size-[18px]" />
            ) : (
              <PanelLeftClose className="size-[18px]" />
            )}
            <span className={cn(collapsed && "hidden")}>Collapse</span>
          </button>
        </div>
      </aside>

      <div className="relative flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-border bg-background/70 px-4 backdrop-blur-xl md:px-6">
          <button
            type="button"
            className="text-muted-foreground md:hidden"
            aria-label="Open navigation"
            onClick={() => setMobileOpen(true)}
          >
            <Menu className="size-5" />
          </button>
          <div className="min-w-0 text-sm">
            <span className="text-muted-foreground">Workspace / </span>
            <span className="font-medium text-foreground">{current?.label ?? "Not found"}</span>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <span className="hidden max-w-44 truncate rounded-full border border-border bg-muted/40 px-3 py-1 font-mono text-xs text-muted-foreground lg:inline">
              {modelLabel}
            </span>
            <Link
              to="/settings"
              className={cn(
                "inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition-colors",
                mode === "live"
                  ? "border-success/40 bg-success/10 text-success"
                  : mode === "demo"
                    ? "border-warning/40 bg-warning/10 text-warning hover:bg-warning/20"
                    : "border-border text-muted-foreground",
              )}
            >
              <StatusDot tone={status.tone} pulse={mode !== "demo"} />
              {status.text}
            </Link>
            <Button asChild size="sm" variant="brand" className="hidden sm:inline-flex">
              <Link to="/ask">
                <MessagesSquare /> Ask
              </Link>
            </Button>
          </div>
        </header>

        {mode === "demo" ? (
          <div className="border-b border-warning/25 bg-warning/10 px-4 py-2 text-xs text-warning md:px-6">
            You are viewing demonstration data — no backend is connected, so these numbers are
            samples, not real results.{" "}
            <Link to="/settings" className="font-semibold underline underline-offset-2">
              Connect your RAGNEXUS backend
            </Link>
          </div>
        ) : null}

        <main
          key={pathname}
          className="mx-auto w-full max-w-[1500px] flex-1 px-4 py-6 duration-300 animate-in fade-in slide-in-from-bottom-2 md:px-6"
        >
          {mode === "offline" ? (
            <section className="mb-6 space-y-3 rounded-xl border border-border bg-muted/30 p-6">
              <h2 role="alert" className="font-semibold">
                {connectionError}
              </h2>
              <p className="break-all text-sm text-muted-foreground">{baseUrl}</p>
              <div className="flex flex-wrap gap-3">
                <Button variant="brand" onClick={() => void connect(baseUrl)}>
                  Retry connection
                </Button>
                {baseUrl !== DEFAULT_BACKEND_URL && (
                  <Button variant="outline" onClick={() => void connect(DEFAULT_BACKEND_URL)}>
                    Use default backend
                  </Button>
                )}
                <Button variant="outline" onClick={useDemo}>
                  Use demo data
                </Button>
              </div>
            </section>
          ) : null}
          {mode === "offline" && pathname !== "/settings" ? null : mode === "connecting" ? (
            <div
              className="grid gap-4 md:grid-cols-4"
              aria-busy="true"
              aria-label="Loading workspace"
            >
              <p role="status" className="text-sm text-muted-foreground md:col-span-4">
                Connecting to your workspace… The server may take a minute to wake up. We’ll retry
                automatically.
              </p>
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-36 rounded-2xl" />
              ))}
              <Skeleton className="h-80 rounded-2xl md:col-span-3" />
              <Skeleton className="h-80 rounded-2xl" />
            </div>
          ) : (
            children
          )}
        </main>
      </div>
    </div>
  );
}
