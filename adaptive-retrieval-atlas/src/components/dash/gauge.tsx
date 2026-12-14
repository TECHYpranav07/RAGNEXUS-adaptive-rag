import { useCountUp } from "./kpi-card";

/** Half-circle gauge for a 0..1 value. Pass null when there is nothing to measure yet. */
export function Gauge({
  value,
  label,
  color = "var(--primary)",
}: {
  value: number | null;
  label: string;
  color?: string;
}) {
  const shown = useCountUp(value ?? 0);
  const length = Math.PI * 80;
  const tone =
    value === null
      ? "var(--muted-foreground)"
      : value >= 0.75
        ? "var(--success)"
        : value >= 0.5
          ? color
          : "var(--warning)";
  return (
    <div className="flex flex-col items-center">
      <svg
        viewBox="0 0 200 116"
        className="w-full max-w-56"
        role="img"
        aria-label={`${label}: ${value === null ? "not available" : Math.round(value * 100) + "%"}`}
      >
        <path
          d="M20 104 A80 80 0 0 1 180 104"
          fill="none"
          stroke="var(--muted)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M20 104 A80 80 0 0 1 180 104"
          fill="none"
          stroke={tone}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={length}
          strokeDashoffset={length * (1 - Math.max(0, Math.min(1, shown)))}
          style={{ filter: `drop-shadow(0 0 8px ${tone})` }}
        />
        <text
          x="100"
          y="92"
          textAnchor="middle"
          className="fill-foreground font-display text-[34px] font-semibold"
        >
          {value === null ? "—" : Math.round(shown * 100) + "%"}
        </text>
      </svg>
      <p className="-mt-1 text-xs text-muted-foreground">{label}</p>
    </div>
  );
}
