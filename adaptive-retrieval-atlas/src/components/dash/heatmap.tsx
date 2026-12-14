import { Fragment } from "react";

/** Grid of cells shaded by value. `signed` centres the scale on zero (negative = violet). */
export function Heatmap({
  rows,
  columns,
  values,
  signed = false,
  format = (value) => String(value),
  compact = false,
}: {
  rows: string[];
  columns: string[];
  values: number[][];
  signed?: boolean;
  format?: (value: number) => string;
  compact?: boolean;
}) {
  const max = Math.max(1e-9, ...values.flat().map((value) => Math.abs(value)));
  return (
    <div className="overflow-x-auto">
      <div
        className="grid min-w-max items-center gap-1 text-xs"
        style={{
          gridTemplateColumns: `auto repeat(${columns.length}, minmax(${compact ? "10px" : "64px"}, 1fr))`,
        }}
      >
        {compact ? null : (
          <>
            <span />
            {columns.map((column) => (
              <span key={column} className="px-1 text-center text-muted-foreground">
                {column}
              </span>
            ))}
          </>
        )}
        {rows.map((row, r) => (
          <Fragment key={row}>
            <span className="max-w-40 truncate pr-2 text-muted-foreground">{row}</span>
            {columns.map((column, c) => {
              const value = values[r]?.[c] ?? 0;
              const strength = Math.round((Math.abs(value) / max) * 85);
              const color = signed && value < 0 ? "var(--violet)" : "var(--primary)";
              return (
                <span
                  key={column}
                  title={`${row} · ${column}: ${format(value)}`}
                  className={
                    compact
                      ? "h-7 rounded-[3px]"
                      : "grid h-10 place-items-center rounded-md font-mono font-medium text-foreground"
                  }
                  style={{
                    backgroundColor: `color-mix(in oklab, ${color} ${strength}%, var(--muted))`,
                  }}
                >
                  {compact ? null : format(value)}
                </span>
              );
            })}
          </Fragment>
        ))}
      </div>
    </div>
  );
}
