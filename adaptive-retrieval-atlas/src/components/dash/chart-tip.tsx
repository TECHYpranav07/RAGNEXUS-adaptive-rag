interface TipEntry {
  name?: string | number;
  value?: number | string | (number | string)[];
  color?: string;
  payload?: { fill?: string; question?: string };
}

/** Shared tooltip for every chart so they all read the same. */
export function ChartTip({
  active,
  payload,
  label,
  unit = "",
  labelPrefix = "",
}: {
  active?: boolean;
  payload?: TipEntry[];
  label?: string | number;
  unit?: string;
  labelPrefix?: string;
}) {
  if (!active || !payload?.length) return null;
  const question = payload[0]?.payload?.question;
  return (
    <div className="max-w-64 rounded-lg border border-border bg-popover/95 px-3 py-2 text-xs shadow-xl backdrop-blur">
      {label !== undefined && label !== "" ? (
        <p className="mb-1 font-medium text-foreground">
          {labelPrefix}
          {label}
        </p>
      ) : null}
      {question ? <p className="mb-1 line-clamp-2 text-muted-foreground">{question}</p> : null}
      {payload.map((entry, i) => (
        <p key={i} className="flex items-center gap-2 text-muted-foreground">
          <span
            className="size-2 rounded-full"
            style={{ backgroundColor: entry.color ?? entry.payload?.fill ?? "var(--primary)" }}
          />
          <span>{entry.name}</span>
          <span className="ml-auto font-mono text-foreground">
            {typeof entry.value === "number" ? Number(entry.value.toFixed(2)) : String(entry.value)}
            {unit}
          </span>
        </p>
      ))}
    </div>
  );
}

export const AXIS = { fontSize: 11, fill: "var(--muted-foreground)" } as const;
export const GRID = "oklch(1 0 0 / 7%)";
