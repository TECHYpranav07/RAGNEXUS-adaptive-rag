import { createFileRoute } from "@tanstack/react-router";
import {
  CheckCircle2,
  CircleDashed,
  Copy,
  FileText,
  Fingerprint,
  Library,
  Loader2,
  Quote,
  Trash2,
  UploadCloud,
  X,
  XCircle,
} from "lucide-react";
import { useRef, useState } from "react";
import { toast } from "sonner";
import { DataTable } from "@/components/dash/data-table";
import { Heatmap } from "@/components/dash/heatmap";
import { EmptyState, PageHeader, Panel, PanelHeader } from "@/components/dash/panel";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { formatBytes } from "@/lib/ragnexus/analytics";
import { useWorkspace } from "@/lib/ragnexus/workspace";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/documents")({
  head: () => ({
    meta: [
      { title: "Document library — RAGNEXUS" },
      {
        name: "description",
        content:
          "Upload PDF, DOCX and TXT files and watch them get parsed, chunked and indexed for vector, keyword and structure-aware search.",
      },
      { property: "og:title", content: "Document library — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Upload PDF, DOCX and TXT files and watch them get parsed, chunked and indexed for vector, keyword and structure-aware search.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: DocumentsPage,
});

const STAGES = [
  ["upload", "Receive files"],
  ["parse", "Parse and clean"],
  ["chunk", "Split into chunks"],
  ["vector", "Build vector index"],
  ["bm25", "Build BM25 index"],
  ["pageindex", "Build PageIndex"],
  ["ready", "Ready to search"],
] as const;

const ALLOWED = /\.(pdf|docx|txt)$/i;
const MAX_TOTAL = 200 * 1024 * 1024;

function DocumentsPage() {
  const { files, chunks, preview, mode, indexProgress, uploadDocuments, clearDocuments, options } =
    useWorkspace();
  const [pending, setPending] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const stage = indexProgress?.stage;
  const failed = stage === "failed";
  const activeIndex = STAGES.findIndex(
    ([id]) => id === (failed ? indexProgress?.failed_stage : stage),
  );
  const busy = Boolean(stage) && stage !== "ready" && !failed;

  const select = (list: FileList | null) => {
    const picked = Array.from(list ?? []);
    const valid = picked.filter((file) => ALLOWED.test(file.name));
    if (valid.length < picked.length) toast.error("Only PDF, DOCX and TXT files can be indexed.");
    const next = [
      ...pending,
      ...valid.filter((file) => !pending.some((p) => p.name === file.name)),
    ];
    if (next.reduce((sum, file) => sum + file.size, 0) > MAX_TOTAL) {
      toast.error("Choose documents totaling 200 MB or less.");
      return;
    }
    setPending(next);
  };

  const index = async () => {
    if (await uploadDocuments(pending)) setPending([]);
  };

  return (
    <div>
      <PageHeader
        eyebrow="Ingestion & indexing"
        title="Document library"
        action={
          files.length ? (
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" size="sm" disabled={busy}>
                  <Trash2 /> Clear library
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Clear the document library?</AlertDialogTitle>
                  <AlertDialogDescription>
                    This removes the document index and clears the current conversation.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Cancel</AlertDialogCancel>
                  <AlertDialogAction onClick={() => void clearDocuments()}>
                    Clear library
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          ) : null
        }
      >
        Each document is parsed, cleaned and chunked, then indexed three ways: dense vectors, BM25
        keywords and a PageIndex outline.
      </PageHeader>

      <div className="grid gap-4 xl:grid-cols-12">
        <Panel className="xl:col-span-5">
          <PanelHeader
            icon={UploadCloud}
            title="Add documents"
            description={`Chunk size ${options.chunkSize} · overlap ${options.chunkOverlap}`}
            demo={false}
          />
          <label
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              select(event.dataTransfer.files);
            }}
            className={cn(
              "flex cursor-pointer flex-col items-center gap-2 rounded-xl border-2 border-dashed px-6 py-9 text-center transition-colors",
              dragging
                ? "border-primary bg-primary/10"
                : "border-border hover:border-primary/50 hover:bg-muted/30",
            )}
          >
            <input
              ref={input}
              type="file"
              accept=".pdf,.docx,.txt"
              multiple
              className="sr-only"
              onChange={(event) => {
                select(event.target.files);
                event.target.value = "";
              }}
            />
            <span className="bg-brand grid size-11 place-items-center rounded-full text-primary-foreground">
              <UploadCloud className="size-5" />
            </span>
            <span className="text-sm font-medium text-foreground">
              Drop documents here or browse
            </span>
            <span className="text-xs text-muted-foreground">
              PDF, DOCX, TXT · up to 200 MB total
            </span>
          </label>

          {pending.length ? (
            <ul className="mt-3 space-y-1.5" aria-label="Files ready to index">
              {pending.map((file) => (
                <li
                  key={file.name}
                  className="grid grid-cols-[auto_minmax(0,1fr)_auto_auto] items-center gap-2 rounded-lg bg-muted/40 px-3 py-2 text-sm"
                >
                  <FileText className="size-4 text-primary" />
                  <span className="truncate">{file.name}</span>
                  <span className="font-mono text-xs text-muted-foreground">
                    {formatBytes(file.size)}
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove ${file.name}`}
                    className="text-muted-foreground hover:text-foreground"
                    onClick={() => setPending(pending.filter((p) => p !== file))}
                  >
                    <X className="size-4" />
                  </button>
                </li>
              ))}
            </ul>
          ) : null}

          <Button
            variant="brand"
            className="mt-3 w-full"
            disabled={!pending.length || busy}
            onClick={() => void index()}
          >
            {busy ? <Loader2 className="animate-spin" /> : <UploadCloud />}
            {busy ? "Indexing…" : "Index documents"}
          </Button>
          {mode === "demo" ? (
            <p className="mt-2 text-xs text-warning">
              Demo mode: files are not read or uploaded anywhere, and chunk counts are estimated
              from file size.
            </p>
          ) : null}
        </Panel>

        <Panel className="xl:col-span-7">
          <PanelHeader
            icon={Loader2}
            title="Indexing pipeline"
            description="Live progress of the current run"
            demo={false}
          />
          <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {STAGES.map(([id, title], i) => {
              const done = stage === "ready" || (activeIndex > -1 && i < activeIndex);
              const current = i === activeIndex && !done;
              const Icon = done
                ? CheckCircle2
                : current
                  ? failed
                    ? XCircle
                    : Loader2
                  : CircleDashed;
              return (
                <li
                  key={id}
                  aria-current={current ? "step" : undefined}
                  className={cn(
                    "rounded-xl border px-3 py-3 text-sm transition-colors",
                    done && "border-success/30 bg-success/10 text-foreground",
                    current &&
                      !failed &&
                      "border-primary/50 bg-primary/10 text-foreground panel-glow",
                    current && failed && "border-destructive/50 bg-destructive/10 text-foreground",
                    !done && !current && "border-border text-muted-foreground",
                  )}
                >
                  <div className="flex items-center gap-2">
                    <Icon
                      className={cn(
                        "size-4 shrink-0",
                        done && "text-success",
                        current && !failed && "animate-spin text-primary",
                        current && failed && "text-destructive",
                      )}
                    />
                    <span className="truncate font-medium">{title}</span>
                  </div>
                  <p className="mt-1 truncate pl-6 text-xs text-muted-foreground">
                    {current && failed
                      ? "Stopped"
                      : current && id === "parse"
                        ? (indexProgress?.filename ?? "")
                        : id === "chunk" && indexProgress?.chunks != null && (done || current)
                          ? `${indexProgress.chunks} chunks`
                          : id === "ready" && done
                            ? `${indexProgress?.files ?? files.length} documents`
                            : `Step ${i + 1}`}
                  </p>
                </li>
              );
            })}
          </ol>
          {!stage ? (
            <p className="mt-3 text-xs text-muted-foreground">
              Add documents and select Index documents to start a run.
            </p>
          ) : null}
        </Panel>

        <Panel className="xl:col-span-7">
          <PanelHeader
            icon={Library}
            title="Indexed files"
            description={`${files.length} ${files.length === 1 ? "document" : "documents"} · ${chunks.toLocaleString("en-US")} chunks`}
          />
          {files.length ? (
            <DataTable
              rows={files}
              rowKey={(file) => file.name}
              searchText={(file) => file.name}
              placeholder="Search files…"
              columns={[
                {
                  key: "name",
                  header: "File",
                  sort: (file) => file.name,
                  cell: (file) => (
                    <span className="flex items-center gap-2">
                      <FileText className="size-4 shrink-0 text-primary" />
                      <span className="truncate">{file.name}</span>
                    </span>
                  ),
                },
                {
                  key: "size",
                  header: "Size",
                  align: "right",
                  sort: (file) => file.size,
                  cell: (file) => formatBytes(file.size),
                },
                {
                  key: "chunks",
                  header: "Chunks",
                  align: "right",
                  sort: (file) => file.chunks,
                  cell: (file) => file.chunks,
                },
                {
                  key: "share",
                  header: "Share of index",
                  sort: (file) => file.chunks,
                  cell: (file) => (
                    <span className="flex items-center gap-2">
                      <span className="h-1.5 w-24 overflow-hidden rounded-full bg-muted">
                        <span
                          className="bg-brand block h-full rounded-full"
                          style={{ width: `${chunks ? (file.chunks / chunks) * 100 : 0}%` }}
                        />
                      </span>
                      <span className="font-mono text-xs text-muted-foreground">
                        {chunks ? Math.round((file.chunks / chunks) * 100) : 0}%
                      </span>
                    </span>
                  ),
                },
              ]}
            />
          ) : (
            <EmptyState icon={Library} title="No documents indexed">
              Indexed files appear here with their size and chunk counts.
            </EmptyState>
          )}
        </Panel>

        <div className="space-y-4 xl:col-span-5">
          <Panel>
            <PanelHeader
              icon={Fingerprint}
              title="Embedding fingerprint"
              description={
                preview.dimensions
                  ? `First ${Math.min(40, preview.dimensions)} of ${preview.dimensions} dimensions · Open a sample below to inspect its values`
                  : "Dense vector preview"
              }
            />
            {preview.vectors?.length ? (
              <Heatmap
                compact
                signed
                rows={preview.vectors.map((_, i) => `Sample ${i + 1}`)}
                columns={Array.from(
                  { length: Math.min(40, preview.vectors[0]?.length ?? 0) },
                  (_, i) => `d${i + 1}`,
                )}
                values={preview.vectors.map((row) => row.slice(0, 40))}
                format={(value) => value.toFixed(4)}
              />
            ) : (
              <EmptyState icon={Fingerprint} title="No vectors yet">
                A preview of the dense embeddings appears after indexing.
              </EmptyState>
            )}
          </Panel>
          <Panel>
            <PanelHeader
              icon={Quote}
              title="Sample chunks"
              description="What the retrievers actually search"
            />
            {preview.samples?.length ? (
              <ul className="space-y-2">
                {preview.samples.map((sample, i) => (
                  <li key={i} className="rounded-xl border border-border bg-muted/30 p-3 text-xs">
                    <p className="mb-1 flex justify-between gap-2 text-muted-foreground">
                      <span className="truncate text-foreground">Sample {i + 1} · {sample.source}</span>
                      {sample.page_number != null ? (
                        <span className="shrink-0">Page {sample.page_number}</span>
                      ) : null}
                    </p>
                    <p className="line-clamp-3 leading-relaxed text-muted-foreground">
                      {sample.text}
                    </p>
                    {preview.vectors?.[i]?.length ? (
                      <EmbeddingValues
                        values={preview.vectors[i]}
                        dimensions={preview.dimensions}
                        demo={mode === "demo"}
                      />
                    ) : null}
                  </li>
                ))}
              </ul>
            ) : (
              <EmptyState icon={Quote} title="No chunks yet" />
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}

function EmbeddingValues({
  values,
  dimensions,
  demo,
}: {
  values: number[];
  dimensions: number | undefined;
  demo: boolean;
}) {
  const [open, setOpen] = useState(false);
  const partial = dimensions != null && values.length < dimensions;
  const label = demo ? "Demo embedding" : partial ? "Embedding preview" : "Embedding";
  async function copyValues() {
    try {
      await navigator.clipboard.writeText(JSON.stringify(values));
      toast.success(`Copied ${values.length} values as JSON`);
    } catch {
      toast.error("Clipboard unavailable. Select the values below to copy them.");
    }
  }

  return (
    <div className="mt-3 border-t border-border pt-2">
      <button
        type="button"
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 text-left font-medium text-primary"
        onClick={() => setOpen(!open)}
      >
        <span>{label} · {values.length}{partial ? ` of ${dimensions}` : ""} values</span>
        <span>{open ? "Hide values" : "View values"}</span>
      </button>
      {open ? (
        <>
          <div className="my-2 flex items-center justify-between gap-2">
            <span className="text-muted-foreground">In dimension order, starting at d1</span>
            <Button type="button" variant="outline" size="sm" onClick={copyValues}>
              <Copy className="size-3" /> Copy JSON
            </Button>
          </div>
          <pre tabIndex={0} className="max-h-48 select-text overflow-auto whitespace-pre-wrap break-all rounded-lg bg-background p-3 font-mono text-xs leading-6 text-foreground">
            [{values.join(", ")}]
          </pre>
        </>
      ) : (
        <p className="mt-1 truncate font-mono text-xs text-muted-foreground">
          [{values.slice(0, 4).map((v) => v.toFixed(6)).join(", ")}{values.length > 4 ? ", …" : ""}]
        </p>
      )}
    </div>
  );
}
