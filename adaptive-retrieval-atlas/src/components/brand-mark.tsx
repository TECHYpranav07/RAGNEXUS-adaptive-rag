export function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden="true">
      <defs>
        <linearGradient id="brand-mark-gradient" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--primary)" />
          <stop offset="1" stopColor="var(--violet)" />
        </linearGradient>
      </defs>
      <g stroke="url(#brand-mark-gradient)" strokeWidth="3.5" strokeLinecap="round">
        <path d="M32 32 16 18M32 32l16-14M32 32 16 46M32 32l16 14" />
      </g>
      <g fill="url(#brand-mark-gradient)">
        <circle cx="16" cy="18" r="5" />
        <circle cx="48" cy="18" r="5" />
        <circle cx="16" cy="46" r="5" />
        <circle cx="48" cy="46" r="5" />
      </g>
      <circle
        cx="32"
        cy="32"
        r="7.5"
        fill="var(--background)"
        stroke="url(#brand-mark-gradient)"
        strokeWidth="3.5"
      />
    </svg>
  );
}
