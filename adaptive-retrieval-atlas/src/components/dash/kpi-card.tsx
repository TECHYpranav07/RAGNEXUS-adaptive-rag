import type { LucideIcon } from "lucide-react";
import { useEffect, useState } from "react";
import { DemoTag } from "./panel";

/** Animates from the previous value to the next one; jumps straight there for reduced motion. */
export function useCountUp(target: number, duration = 900) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setValue(target);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const from = value;
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setValue(from + (target - from) * eased);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
    // Restart only when the target changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, duration]);
  return value;
}

export function KpiCard({
  label,
  value,
  unit,
  decimals = 0,
  hint,
  icon: Icon,
  color = "var(--primary)",
}: {
  label: string;
  value: number;
  unit?: string;
  decimals?: number;
  hint?: string;
  icon: LucideIcon;
  color?: string;
}) {
  const animated = useCountUp(value);
  return (
    <section className="panel group overflow-hidden p-5 transition-all hover:-translate-y-0.5 hover:border-primary/30">
      <div
        className="pointer-events-none absolute -right-10 -top-10 size-32 rounded-full opacity-25 blur-2xl transition-opacity group-hover:opacity-45"
        style={{ backgroundColor: color }}
      />
      <div className="flex items-center justify-between gap-2">
        <span
          className="grid size-9 place-items-center rounded-xl border"
          style={{
            color,
            borderColor: `color-mix(in oklab, ${color} 35%, transparent)`,
            backgroundColor: `color-mix(in oklab, ${color} 12%, transparent)`,
          }}
        >
          <Icon className="size-4" />
        </span>
        <DemoTag />
      </div>
      <p className="mt-4 text-xs font-medium uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <p className="mt-1 font-display text-3xl font-semibold tabular-nums text-foreground">
        {animated.toLocaleString("en-US", {
          minimumFractionDigits: decimals,
          maximumFractionDigits: decimals,
        })}
        {unit ? (
          <span className="ml-1 text-base font-medium text-muted-foreground">{unit}</span>
        ) : null}
      </p>
      {hint ? <p className="mt-1 truncate text-xs text-muted-foreground">{hint}</p> : null}
    </section>
  );
}
