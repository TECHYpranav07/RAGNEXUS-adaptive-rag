<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `get_connector_setup_url` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## Project rules

- `src/lib/ragnexus/api.ts` is the only module that calls the external RAGNEXUS FastAPI backend; paths and payloads mirror `frontend/api.py` in the user's repo. Why: one place to keep in sync with the backend.
- All sample content lives in `src/lib/ragnexus/demo-data.ts` and is used only when `mode === "demo"`; anything rendered from it carries `<DemoTag />`. Why: demo numbers must never pass as real results.
- Shared state (connection mode, documents, chat, evaluations) lives in `WorkspaceProvider` (`src/lib/ragnexus/workspace.tsx`), mounted in `__root.tsx`; pages read it with `useWorkspace()` / `useStats()`. Why: the backend holds one in-memory workspace per browser session, so state is session-scoped, not per route.
- Metric maths lives in pure functions in `src/lib/ragnexus/analytics.ts`, tested in `src/test/`. Why: charts stay presentational.
- The Groq API key is kept in React state only, never in storage. Why: matches the backend's "lasts until reload" behaviour.
- The app is dark-only: `:root` and `.dark` share one palette in `src/styles.css`; strategy colours are the `--strategy-*` tokens. Why: single source for chart and badge colours.
- Dashboard tiles use `Panel`/`PanelHeader`, tables use `DataTable`, charts use `ChartTip` from `src/components/dash/`. Why: consistent look without restyling per page.
