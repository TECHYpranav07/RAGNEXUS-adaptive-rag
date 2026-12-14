import { ArrowDown, ArrowUp, ArrowUpDown, Search } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export interface Column<T> {
  key: string;
  header: string;
  cell: (row: T) => ReactNode;
  sort?: (row: T) => number | string;
  align?: "right";
}

/** Table with built-in search and click-to-sort headers. */
export function DataTable<T>({
  rows,
  columns,
  rowKey,
  searchText,
  placeholder = "Search…",
  toolbar,
  empty = "Nothing matches your search.",
}: {
  rows: T[];
  columns: Column<T>[];
  rowKey: (row: T) => string;
  searchText: (row: T) => string;
  placeholder?: string;
  toolbar?: ReactNode;
  empty?: string;
}) {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ key: string; desc: boolean } | null>(null);

  const needle = query.trim().toLowerCase();
  let visible = needle
    ? rows.filter((row) => searchText(row).toLowerCase().includes(needle))
    : rows;
  const sorter = sort ? columns.find((column) => column.key === sort.key)?.sort : undefined;
  if (sort && sorter) {
    visible = [...visible].sort((a, b) => {
      const left = sorter(a);
      const right = sorter(b);
      const order =
        typeof left === "number" && typeof right === "number"
          ? left - right
          : String(left).localeCompare(String(right));
      return sort.desc ? -order : order;
    });
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <div className="relative min-w-48 flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={placeholder}
            aria-label={placeholder}
            className="bg-background/40 pl-9"
          />
        </div>
        {toolbar}
      </div>
      <div className="overflow-x-auto rounded-xl border border-border">
        <table className="w-full text-sm">
          <thead className="bg-muted/40 text-xs uppercase tracking-wider text-muted-foreground">
            <tr>
              {columns.map((column) => {
                const active = sort?.key === column.key;
                const Icon = !active ? ArrowUpDown : sort.desc ? ArrowDown : ArrowUp;
                return (
                  <th
                    key={column.key}
                    scope="col"
                    className={cn(
                      "px-3 py-2.5 font-medium",
                      column.align === "right" ? "text-right" : "text-left",
                    )}
                  >
                    {column.sort ? (
                      <button
                        type="button"
                        onClick={() =>
                          setSort({ key: column.key, desc: active ? !sort.desc : false })
                        }
                        className={cn(
                          "inline-flex items-center gap-1 uppercase tracking-wider hover:text-foreground",
                          active && "text-primary",
                        )}
                      >
                        {column.header}
                        <Icon className="size-3" />
                      </button>
                    ) : (
                      column.header
                    )}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {visible.map((row) => (
              <tr
                key={rowKey(row)}
                className="border-t border-border transition-colors hover:bg-muted/30"
              >
                {columns.map((column) => (
                  <td
                    key={column.key}
                    className={cn(
                      "px-3 py-2.5 align-middle",
                      column.align === "right" &&
                        "whitespace-nowrap text-right font-mono tabular-nums",
                    )}
                  >
                    {column.cell(row)}
                  </td>
                ))}
              </tr>
            ))}
            {visible.length === 0 ? (
              <tr>
                <td
                  colSpan={columns.length}
                  className="px-3 py-8 text-center text-sm text-muted-foreground"
                >
                  {empty}
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  );
}
