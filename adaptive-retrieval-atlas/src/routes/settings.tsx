import { createFileRoute, Link } from "@tanstack/react-router";
import {
  CheckCircle2,
  KeyRound,
  Loader2,
  PlugZap,
  RefreshCw,
  Save,
  SlidersHorizontal,
} from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { PageHeader, Panel, PanelHeader, StatusDot } from "@/components/dash/panel";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { validateIndexSettings } from "@/lib/ragnexus/analytics";
import { useWorkspace } from "@/lib/ragnexus/workspace";

export const Route = createFileRoute("/settings")({
  head: () => ({
    meta: [
      { title: "Settings — RAGNEXUS" },
      {
        name: "description",
        content:
          "Connect the RAGNEXUS backend, choose a Groq model and tune how documents are chunked and retrieved.",
      },
      { property: "og:title", content: "Settings — RAGNEXUS" },
      {
        property: "og:description",
        content:
          "Connect the RAGNEXUS backend, choose a Groq model and tune how documents are chunked and retrieved.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: SettingsPage,
});

function SettingsPage() {
  const {
    mode,
    baseUrl,
    connect,
    useDemo,
    options,
    saveOptions,
    models,
    refreshModels,
    keyConfigured,
  } = useWorkspace();
  const [url, setUrl] = useState(baseUrl);
  const [connecting, setConnecting] = useState(false);
  const [apiKey, setApiKey] = useState(options.apiKey);
  const [model, setModel] = useState(options.model);
  const [chunkSize, setChunkSize] = useState(String(options.chunkSize));
  const [chunkOverlap, setChunkOverlap] = useState(String(options.chunkOverlap));
  const [topK, setTopK] = useState(String(options.topK));
  const [error, setError] = useState<string | null>(null);
  const origin = typeof window === "undefined" ? "" : window.location.origin;

  const modelEntries = Object.entries(models);
  if (!modelEntries.some(([, id]) => id === model)) modelEntries.unshift([model, model]);

  const onConnect = async () => {
    setConnecting(true);
    const ok = await connect(url);
    setConnecting(false);
    if (ok) toast.success("Connected to the RAGNEXUS backend");
  };

  const onSave = () => {
    const problem = validateIndexSettings(Number(chunkSize), Number(chunkOverlap), Number(topK));
    setError(problem);
    if (problem) return;
    saveOptions({
      apiKey: apiKey.trim(),
      model,
      chunkSize: Number(chunkSize),
      chunkOverlap: Number(chunkOverlap),
      topK: Number(topK),
    });
    toast.success("Settings saved");
  };

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader eyebrow="Workspace" title="Settings">
        Connect your backend, choose a model and tune how documents are indexed.
      </PageHeader>

      <div className="space-y-4">
        <Panel>
          <PanelHeader
            icon={PlugZap}
            title="Backend connection"
            description="Where your RAGNEXUS FastAPI server is running"
            demo={false}
          />
          <div className="flex flex-wrap items-end gap-2">
            <div className="min-w-60 flex-1">
              <Label htmlFor="backend-url">Backend address</Label>
              <Input
                id="backend-url"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="http://127.0.0.1:8000"
                className="mt-1.5 bg-background/40 font-mono"
              />
            </div>
            <Button variant="brand" onClick={() => void onConnect()} disabled={connecting}>
              {connecting ? <Loader2 className="animate-spin" /> : <PlugZap />} Connect
            </Button>
            {mode === "live" ? (
              <Button variant="outline" onClick={useDemo}>
                Use demo data
              </Button>
            ) : null}
          </div>
          <p className="mt-3 flex items-center gap-2 text-sm">
            <StatusDot
              tone={mode === "live" ? "good" : mode === "demo" ? "warn" : "idle"}
              pulse={mode === "live"}
            />
            {mode === "live"
              ? "Connected — every number in the app comes from your backend."
              : mode === "demo"
                ? "Not connected — the app is showing demonstration data."
                : mode === "offline"
                  ? "Connection failed. Check the address and reconnect."
                  : "Connecting…"}
          </p>
          <details className="mt-4 rounded-xl border border-border bg-muted/30 p-4 text-sm">
            <summary className="cursor-pointer font-medium text-foreground">
              How to connect your backend
            </summary>
            <ol className="mt-3 list-decimal space-y-2 pl-5 text-muted-foreground">
              <li>
                Start the server from your repository with{" "}
                <code className="font-mono text-foreground">python app.py</code>.
              </li>
              <li>
                Allow this app to call it. In{" "}
                <code className="font-mono text-foreground">app.py</code>, after{" "}
                <code className="font-mono text-foreground">app = FastAPI(...)</code>:
                <pre className="mt-2 overflow-x-auto rounded-lg bg-background/60 p-3 font-mono text-xs text-foreground">{`from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["${origin}"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)`}</pre>
              </li>
              <li>
                Let the workspace cookie travel between the two addresses. In{" "}
                <code className="font-mono text-foreground">frontend/api.py</code>, change the
                cookie to:
                <pre className="mt-2 overflow-x-auto rounded-lg bg-background/60 p-3 font-mono text-xs text-foreground">{`response.set_cookie(cookie_name, token, httponly=True, samesite="none", secure=True)`}</pre>
              </li>
              <li>Enter the server address above and select Connect.</li>
            </ol>
            <p className="mt-3 text-xs text-muted-foreground">
              No other backend code changes are needed: this app calls the same{" "}
              <code className="font-mono">/api</code> endpoints as the original interface.
            </p>
          </details>
        </Panel>

        <Panel>
          <PanelHeader
            icon={KeyRound}
            title="Language model"
            description="Groq model used to write answers"
            demo={false}
          />
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <Label htmlFor="api-key">Groq API key</Label>
              <Input
                id="api-key"
                type="password"
                autoComplete="off"
                maxLength={500}
                value={apiKey}
                onChange={(event) => setApiKey(event.target.value)}
                placeholder="Enter your Groq API key"
                className="mt-1.5 bg-background/40"
              />
              <p className="mt-1.5 flex items-center gap-1.5 text-xs text-muted-foreground">
                {keyConfigured ? <CheckCircle2 className="size-3.5 text-success" /> : null}
                {keyConfigured
                  ? "A key is configured on the server. Leave blank to use it."
                  : "Kept only in this page until you reload. It is sent to your backend, never stored."}
              </p>
            </div>
            <div>
              <Label htmlFor="model">Model</Label>
              <div className="mt-1.5 flex gap-2">
                <Select value={model} onValueChange={setModel}>
                  <SelectTrigger id="model" className="bg-background/40">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {modelEntries.map(([label, id]) => (
                      <SelectItem key={id} value={id}>
                        {label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  variant="outline"
                  onClick={() => void refreshModels(apiKey.trim())}
                  aria-label="Refresh models"
                >
                  <RefreshCw /> Refresh
                </Button>
              </div>
            </div>
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            icon={SlidersHorizontal}
            title="Indexing and retrieval"
            description="Applied to the next indexing run and evaluation"
            demo={false}
          />
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <Label htmlFor="chunk-size">Chunk size (characters)</Label>
              <Input
                id="chunk-size"
                type="number"
                min={200}
                max={1000}
                value={chunkSize}
                onChange={(event) => setChunkSize(event.target.value)}
                className="mt-1.5 bg-background/40 font-mono"
              />
              <p className="mt-1 text-xs text-muted-foreground">200 – 1000</p>
            </div>
            <div>
              <Label htmlFor="chunk-overlap">Chunk overlap (characters)</Label>
              <Input
                id="chunk-overlap"
                type="number"
                min={0}
                max={200}
                value={chunkOverlap}
                onChange={(event) => setChunkOverlap(event.target.value)}
                className="mt-1.5 bg-background/40 font-mono"
              />
              <p className="mt-1 text-xs text-muted-foreground">0 – 200</p>
            </div>
            <div>
              <Label htmlFor="top-k">Evaluation top K</Label>
              <Input
                id="top-k"
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
                className="mt-1.5 bg-background/40 font-mono"
              />
              <p className="mt-1 text-xs text-muted-foreground">1 – 20 passages</p>
            </div>
          </div>
          {error ? (
            <p role="alert" className="mt-3 text-sm text-destructive">
              {error}
            </p>
          ) : null}
        </Panel>

        <div className="flex items-center justify-between gap-3">
          <Link
            to="/documents"
            className="text-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
          >
            Go to document library
          </Link>
          <Button variant="brand" onClick={onSave}>
            <Save /> Save settings
          </Button>
        </div>
      </div>
    </div>
  );
}
