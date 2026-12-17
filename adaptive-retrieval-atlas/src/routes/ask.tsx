import { createFileRoute, Link } from "@tanstack/react-router";
import {
  ChevronDown,
  Download,
  FileText,
  Library,
  Loader2,
  MessagesSquare,
  Plus,
  SendHorizontal,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { DemoTag, EmptyState, PageHeader, StrategyBadge } from "@/components/dash/panel";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { STRATEGY_META } from "@/lib/ragnexus/analytics";
import { STRATEGIES, type AssistantMessage } from "@/lib/ragnexus/types";
import { useWorkspace } from "@/lib/ragnexus/workspace";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/ask")({
  head: () => ({
    meta: [
      { title: "Ask documents — RAGNEXUS" },
      {
        name: "description",
        content:
          "Ask questions about your indexed documents and see the route, passages and citations behind every answer.",
      },
      { property: "og:title", content: "Ask documents — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Ask questions about your indexed documents and see the route, passages and citations behind every answer.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: AskPage,
});

const STAGES = [
  ["route", "Choosing a retriever"],
  ["retrieve", "Finding passages"],
  ["grade_context", "Checking relevance"],
  ["generate", "Writing the answer"],
  ["verify_grounding", "Checking citations"],
] as const;

const SUGGESTIONS = [
  "Summarize the key points in my documents.",
  "Which sections should I read first, and why?",
  "What does section 1 cover?",
  "Compare the main approaches described and their trade-offs",
];

function AskPage() {
  const { messages, files, asking, ask, clearChat, exportUrl } = useWorkspace();
  const [draft, setDraft] = useState("");
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, asking?.stage]);

  const submit = async (text: string) => {
    const question = text.trim();
    if (!question || asking) return;
    setDraft("");
    if (!(await ask(question))) setDraft(question);
  };

  const stageIndex = STAGES.findIndex(([id]) => id === asking?.stage);

  return (
    <div className="mx-auto flex max-w-5xl flex-col">
      <PageHeader
        eyebrow="Document chat"
        title="Ask your documents"
        action={
          <div className="flex gap-2">
            {exportUrl ? (
              <Button asChild variant="outline" size="sm">
                <a href={exportUrl}>
                  <Download /> Export chat
                </a>
              </Button>
            ) : null}
            <Button
              variant="outline"
              size="sm"
              disabled={!messages.length || Boolean(asking)}
              onClick={() => void clearChat()}
            >
              <Plus /> New conversation
            </Button>
          </div>
        }
      >
        Answers come only from your indexed documents. Each one shows which retriever was chosen and
        where the evidence came from.
      </PageHeader>

      {!files.length ? (
        <EmptyState
          icon={Library}
          title="Index a document to get started"
          action={
            <Button asChild variant="brand" size="sm" className="mt-2">
              <Link to="/documents">Open document library</Link>
            </Button>
          }
        >
          Upload a PDF, DOCX or TXT file and it becomes searchable in seconds.
        </EmptyState>
      ) : (
        <>
          <div className="space-y-5 pb-4" role="log" aria-label="Conversation">
            {!messages.length && !asking ? (
              <div className="panel p-6">
                <p className="flex items-center gap-2 text-sm font-medium text-foreground">
                  <Sparkles className="size-4 text-primary" /> Try asking
                </p>
                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {SUGGESTIONS.map((suggestion) => (
                    <button
                      key={suggestion}
                      type="button"
                      onClick={() => setDraft(suggestion)}
                      className="rounded-xl border border-border bg-muted/30 px-4 py-3 text-left text-sm text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}

            {messages.map((item, i) =>
              item.role === "user" ? (
                <div key={i} className="flex justify-end">
                  <p className="bg-brand max-w-[85%] rounded-2xl rounded-br-md px-4 py-2.5 text-sm font-medium text-primary-foreground">
                    {item.content}
                  </p>
                </div>
              ) : (
                <AnswerCard key={item.id} message={item} />
              ),
            )}

            {asking ? (
              <>
                <div className="flex justify-end">
                  <p className="bg-brand max-w-[85%] rounded-2xl rounded-br-md px-4 py-2.5 text-sm font-medium text-primary-foreground">
                    {asking.question}
                  </p>
                </div>
                <div className="panel panel-glow p-5" role="status">
                  <ol className="flex flex-wrap gap-x-5 gap-y-2">
                    {STAGES.map(([id, label], i) => (
                      <li
                        key={id}
                        className={cn(
                          "flex items-center gap-2 text-xs",
                          i < stageIndex
                            ? "text-success"
                            : i === stageIndex
                              ? "text-primary"
                              : "text-muted-foreground",
                        )}
                      >
                        {i === stageIndex ? (
                          <Loader2 className="size-3.5 animate-spin" />
                        ) : (
                          <span className="size-1.5 rounded-full bg-current" />
                        )}
                        {label}
                      </li>
                    ))}
                  </ol>
                </div>
              </>
            ) : null}
            <div ref={end} />
          </div>

          <form
            className="panel sticky bottom-4 p-3"
            onSubmit={(event) => {
              event.preventDefault();
              void submit(draft);
            }}
          >
            <div className="flex items-end gap-2">
              <Textarea
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    void submit(draft);
                  }
                }}
                rows={1}
                maxLength={6000}
                aria-label="Question about your documents"
                placeholder="Ask a question about your documents…"
                className="max-h-40 min-h-10 resize-none border-0 bg-transparent shadow-none focus-visible:ring-0"
              />
              <Button
                type="submit"
                variant="brand"
                size="icon"
                disabled={!draft.trim() || Boolean(asking)}
                aria-label="Send question"
              >
                {asking ? <Loader2 className="animate-spin" /> : <SendHorizontal />}
              </Button>
            </div>
            <p className="mt-1 px-3 text-[11px] text-muted-foreground">
              Enter to send · Shift + Enter for a new line
            </p>
          </form>
        </>
      )}
    </div>
  );
}

function AnswerCard({ message }: { message: AssistantMessage }) {
  const { sendFeedback } = useWorkspace();
  const [open, setOpen] = useState(false);
  const metrics = message.metrics ?? {};
  const attempts = metrics.attempts ?? [];
  const last = attempts.at(-1);
  const shown = STRATEGIES.filter((name) => last?.results?.[name]);
  const pageOnly = shown.length === 1 && shown[0] === "pageindex";
  const confidence =
    attempts[0]?.confidence ?? metrics.path?.find((step) => step.node === "route")?.confidence;
  const citations = message.citations ?? [];

  return (
    <article className="panel p-5">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="grid size-7 place-items-center rounded-full bg-primary/10 text-primary">
          <MessagesSquare className="size-3.5" />
        </span>
        <StrategyBadge strategy={metrics.strategy} />
        {typeof confidence === "number" ? (
          <span className="rounded-full border border-border px-2 py-0.5 text-xs text-muted-foreground">
            Confidence{" "}
            <span className="font-mono text-foreground">{Math.round(confidence * 100)}%</span>
          </span>
        ) : null}
        {typeof metrics.total_time_ms === "number" ? (
          <span className="rounded-full border border-border px-2 py-0.5 font-mono text-xs text-muted-foreground">
            {metrics.total_time_ms} ms
          </span>
        ) : null}
        {metrics.retries ? (
          <span className="rounded-full border border-violet/40 bg-violet/10 px-2 py-0.5 text-xs text-violet">
            {metrics.retries} rewrite{metrics.retries > 1 ? "s" : ""}
          </span>
        ) : null}
        {metrics.learned ? (
          <span className="rounded-full border border-success/40 bg-success/10 px-2 py-0.5 text-xs text-success">
            Learned route
          </span>
        ) : null}
        {message.rate_limited ? (
          <span className="rounded-full border border-warning/40 bg-warning/10 px-2 py-0.5 text-xs text-warning">
            Rate limited
          </span>
        ) : null}
        <DemoTag className="ml-auto" />
      </div>

      {message.html ? (
        <div
          className="space-y-2.5 text-sm leading-relaxed text-foreground [&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-xs [&_h1]:text-base [&_h1]:font-semibold [&_h2]:text-base [&_h2]:font-semibold [&_h3]:font-semibold [&_li]:my-0.5 [&_ol]:list-decimal [&_ol]:space-y-1 [&_ol]:pl-5 [&_p]:leading-relaxed [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-muted/60 [&_pre]:p-3 [&_strong]:font-semibold [&_table]:w-full [&_table]:border-collapse [&_table]:text-xs [&_td]:border [&_td]:border-border [&_td]:px-2.5 [&_td]:py-1.5 [&_th]:border [&_th]:border-border [&_th]:bg-muted/50 [&_th]:px-2.5 [&_th]:py-1.5 [&_th]:text-left [&_th]:font-semibold [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-5"
          dangerouslySetInnerHTML={{ __html: message.html }}
        />
      ) : (
        <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">
          {message.content}
        </p>
      )}

      {citations.length ? (
        <div className="mt-4 grid gap-2 sm:grid-cols-2">
          {citations.map((citation, i) => (
            <details
              key={i}
              className="group rounded-xl border border-border bg-muted/30 px-3 py-2 text-xs"
            >
              <summary className="flex cursor-pointer list-none items-center gap-2 text-muted-foreground">
                <span className="grid size-5 shrink-0 place-items-center rounded-md bg-primary/15 font-mono text-[10px] text-primary">
                  {i + 1}
                </span>
                <FileText className="size-3.5 shrink-0" />
                <span className="truncate text-foreground">{citation.source}</span>
                <span className="ml-auto shrink-0">Page {citation.page}</span>
              </summary>
              <p className="mt-2 leading-relaxed text-muted-foreground">
                {citation.text ?? citation.preview}
              </p>
            </details>
          ))}
        </div>
      ) : null}

      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-border pt-3">
        {last?.results ? (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setOpen((value) => !value)}
            aria-expanded={open}
          >
            <ChevronDown className={cn("transition-transform", open && "rotate-180")} />
            {open ? "Hide" : "Show"} retrieval path
          </Button>
        ) : null}
        <div className="ml-auto flex items-center gap-1">
          <span className="mr-1 text-xs text-muted-foreground">
            {message.feedback ? "Feedback recorded" : "Was this helpful?"}
          </span>
          <Button
            variant="ghost"
            size="icon"
            aria-label="Helpful"
            disabled={message.feedback !== null}
            className={cn(message.feedback === "positive" && "text-success disabled:opacity-100")}
            onClick={() => void sendFeedback(message.id, true)}
          >
            <ThumbsUp />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            aria-label="Not helpful"
            disabled={message.feedback !== null}
            className={cn(
              message.feedback === "negative" && "text-destructive disabled:opacity-100",
            )}
            onClick={() => void sendFeedback(message.id, false)}
          >
            <ThumbsDown />
          </Button>
        </div>
      </div>

      {open && last?.results ? (
        <div className="mt-3 space-y-3 duration-300 animate-in fade-in">
          {attempts.map((attempt, i) => (
            <p key={i} className="rounded-lg bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
              <span className="font-medium text-foreground">
                Attempt {attempt.attempt ?? i + 1}:
              </span>{" "}
              {attempt.reason}
              {attempt.grade ? (
                <span className={attempt.grade === "relevant" ? "text-success" : "text-warning"}>
                  {" "}
                  — context {attempt.grade}
                </span>
              ) : null}
            </p>
          ))}
          <p className="text-xs text-muted-foreground">
            {pageOnly
              ? "Page lookup · Only passages from the requested pages were searched."
              : "Compare ranks within each retriever. Scores use different scales."}
          </p>
          <div className={cn("grid gap-3", shown.length > 1 && "md:grid-cols-2 xl:grid-cols-4")}>
            {shown.map((name) => {
              const hits = last.results?.[name]?.hits ?? [];
              const selected = last.selected === name;
              return (
                <div
                  key={name}
                  className={cn(
                    "rounded-xl border p-3",
                    selected ? "bg-muted/40" : "border-border bg-muted/20",
                  )}
                  style={selected ? { borderColor: STRATEGY_META[name].color } : undefined}
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <StrategyBadge strategy={name} />
                    {selected ? (
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-foreground">
                        Selected
                      </span>
                    ) : null}
                  </div>
                  {hits.length ? (
                    <ol className="space-y-1.5">
                      {hits.slice(0, pageOnly ? hits.length : 3).map((hit) => (
                        <li
                          key={hit.rank}
                          className="text-[11px] leading-snug text-muted-foreground"
                        >
                          <span className="font-mono text-foreground">#{hit.rank}</span> ·{" "}
                          Score {hit.score.toFixed(3)}
                          <details className="mt-1 break-words">
                            <summary className="cursor-pointer text-xs text-foreground hover:underline">
                              {hit.page_number ? `Page ${hit.page_number} · ` : ""}
                              {hit.source || "View passage"}
                            </summary>
                            <p className="whitespace-pre-wrap py-2 text-xs leading-relaxed">{hit.text}</p>
                          </details>
                          <span className="line-clamp-2 [details[open]+&]:hidden">{hit.text}</span>
                        </li>
                      ))}
                    </ol>
                  ) : (
                    <p className="text-[11px] text-muted-foreground">No passages returned.</p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ) : null}
    </article>
  );
}
