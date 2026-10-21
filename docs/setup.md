# External setup

Two things have to be created by hand before `relay` can touch real data: a Google OAuth client and a Supabase project. Nothing here is committed; all secrets go in `.env` or `credentials/`, both git-ignored.

## 1. Google OAuth client (for both Gmail accounts)

One OAuth client serves any number of Gmail accounts. Each account signs in once and gets its own token file.

1. Go to https://console.cloud.google.com and create a project, for example `relay-dev`.
2. APIs & Services, then Library: enable **Gmail API**.
3. APIs & Services, then OAuth consent screen: choose **External**, fill in the app name and your email, and add both Gmail addresses under **Test users**. Keep the app in testing mode; it does not need verification for your own accounts.
4. Add these scopes: `.../auth/gmail.readonly` and `.../auth/gmail.compose`.
5. APIs & Services, then Credentials: **Create credentials, OAuth client ID**, application type **Desktop app**. Download the JSON.
6. Save it as `credentials/google_client_secret.json` in this repo (create the folder if needed).
7. Run `uv run relay gmail auth` once per account. A browser window opens; sign in with the account you want to add. The token is saved as `credentials/<email>.token.json` and the account row is created in the database.

Tokens for apps in testing mode expire after 7 days. Re-run `relay gmail auth` for that account when a sync fails with an auth error.

## 2. Supabase project

1. Create a project at https://supabase.com. Pick the region closest to you.
2. Click the **Connect** button in the top bar of the project page. On the Connection String tab, choose type URI and method **Session pooler** (port 5432), then copy the string. Do not use the transaction pooler, because migrations run in transactions with advisory locks.
3. Put it in `.env` as `DATABASE_URL=postgresql://postgres.<ref>:<password>@...`.
4. Run `uv run relay migrate`. Then `uv run relay db-check` should list every table with zero rows.

Row-level security is enabled on every table with no policies. That means the anon and authenticated keys cannot read anything; only the server-side database connection can. Keep it that way. If a dashboard is added later, give it its own narrow policy rather than disabling RLS.

## 3. Anthropic key

Create a key at https://console.anthropic.com and put it in `.env` as `ANTHROPIC_API_KEY`. Triage uses Haiku; drafting will use Sonnet. Tests never call the API.

## 4. Optional: LangSmith tracing

Set `LANGSMITH_API_KEY` and `LANGCHAIN_TRACING_V2=true` in `.env` to trace every graph run. Useful once the Agent Inbox phase starts.

## Running the Agent Inbox server

Agent Inbox talks to a LangGraph server. `langgraph-cli[inmem]` is a dev dependency, so no Docker or LangSmith account is needed.

```bash
uv run langgraph dev --no-browser --port 2024
```

- Server URL: `http://localhost:2024` (health check: `curl localhost:2024/ok`, API docs at `/docs`). It loads the graph `relay_draft` from `langgraph.json` (`src/relay/drafting/graph.py:graph`) and reads `.env`, so `DATABASE_URL` and `ANTHROPIC_API_KEY` must be set. If `DATABASE_URL` points at the local embedded Postgres, start it first with `uv run python scripts/localdb.py`.
- `LANGSMITH_API_KEY` is not required. Verified with it empty: the server starts, `/ok` returns `{"ok":true,...}`, and `POST /assistants/search` lists `relay_draft`. The in-memory server runs without a license key; the key only matters for LangSmith tracing and for opening LangSmith Studio.
- In Agent Inbox (https://dev.agentinbox.ai), add an inbox with graph/assistant ID `relay_draft` and deployment URL `http://localhost:2024`. Leave the LangSmith API key field blank. The server answers CORS preflights from any origin (including private-network requests), so Chrome works. Safari and Firefox may block an https page from calling `http://localhost`; use Chrome if the inbox shows a connection error.
- State is in memory and also pickled to `.langgraph_api/` (git-ignored). Restarting the server loses the in-memory runs and threads unless that folder is kept. The decision log in Postgres is unaffected.
- The `.claude/launch.json` entry `agent-inbox-server` runs the same command.

To trigger a run, create a thread and start a run with the graph input. This calls the drafting model, so only do it when you mean to. Use a real `thread_id` from the `threads` table and set `skip_gmail` to avoid creating a Gmail draft.

```bash
THREAD=$(curl -s -X POST localhost:2024/threads -H 'content-type: application/json' -d '{}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["thread_id"])')
curl -s -N -X POST localhost:2024/threads/$THREAD/runs/stream \
  -H 'content-type: application/json' \
  -d '{"assistant_id":"relay_draft","stream_mode":["updates"],"input":{"thread_id":"<relay-thread-uuid>","kind":"followup","skip_gmail":true}}'
```

The stateless form works too: `POST /runs/stream` with the same body. Note that the LangGraph thread (`$THREAD`) is the server's checkpoint thread and is separate from the relay email `thread_id` in the input. The `review` node pauses for a human decision, which is what shows up in Agent Inbox.

## Local development without Supabase

Tests spin up an embedded Postgres through `pgserver`, so `uv run pytest` works with no `DATABASE_URL`. To run the CLI against a local database instead of Supabase:

```bash
uv run python scripts/localdb.py
```

This starts an embedded Postgres with its data in `~/.relay-pgdata` (outside the repo, because pgserver cannot handle the space in this folder's name), leaves it running, and prints the URI to put in `.env` as `DATABASE_URL`. Re-run it after a reboot. Stop it with `uv run python scripts/localdb.py stop`. When you move to Supabase, change `DATABASE_URL` and run `relay migrate` again.

## Keeping it running (live mode)

Preferred: install the two launchd agents once. They start at login and restart if they
exit, so a sleeping Mac only pauses them.

```bash
scripts/install-launchd.sh
```

A third agent runs `caffeinate` so the Mac does not idle-sleep on mains power (a closed lid still sleeps). Logs land in `~/Library/Logs/relay/` (`watch.log`, `server.log`, plus `.err.log` files).
`scripts/install-launchd.sh --uninstall` removes them. Rerun the installer after moving
the project folder. While the agents are installed, do not also run the two commands
below by hand, or two loops will compete.

Manual alternative: two processes, each in its own terminal tab, both from the project folder:

```bash
uv run langgraph dev --no-browser --port 2024
```

```bash
uv run relay watch loop --interval 10
```

The first is the server that Agent Inbox talks to. The second is the loop: every 10
minutes it syncs new mail for every account, triages it, submits any thread that needs
a reply or follow-up to the server (one card per thread in Agent Inbox), and links
outcomes as replies arrive. Threads you have already answered are never submitted.

What you do: reply from Gmail as usual. Every draft the agent writes is saved as a
Gmail draft in the thread the moment it is written, so it sits under the message in
Gmail; send it, edit it there, or write your own reply instead. The loop notices what
you sent, logs it as your decision, and removes any stale agent draft.

The Agent Inbox card (https://dev.agentinbox.ai in Chrome, pointed at
`http://localhost:2024`, graph id `relay_draft`) is for feedback: Respond answers the
agent's questions or tells it why to drop the thread, Edit updates the Gmail draft,
Ignore removes it from Gmail. `relay draft gmail-sync` reconciles Gmail drafts with the
log if they ever drift.

Things that stop it:

- **Gmail tokens expire every 7 days** while the Google OAuth app is in Testing mode.
  The loop prints `run relay gmail auth for <email>` when that happens; re-run it for
  that account and the loop continues on the next cycle.
- **The Mac asleep or the lid closed.** Nothing runs; it catches up on wake.
- **Server not running.** The loop reports it and skips submission that cycle; triage
  and outcome linking still run.

To check what it did, read the loop's output, or run `relay triage digest --days 1`
and `relay evals summary`.

## Eval dashboard

One page of aggregates read from Supabase: totals, triage volume and eval history
(precision/recall per rules version), drafting decisions and accept rate, prediction
accuracy, the context-gap split, replay results and outcomes. No message content,
names or addresses appear on it, so it is safe to screenshot.

```bash
uv run relay dashboard build --out reports/dashboard.html
```

```bash
uv run relay dashboard serve --port 8765
```

The first writes a static file (git-ignored under `reports/`). The second serves it at
http://localhost:8765 and rebuilds on every refresh. Every `relay triage eval` and
`relay evals replay` run records a row in `eval_runs`, which is where the history
sections come from; pass `--no-record` to skip.
