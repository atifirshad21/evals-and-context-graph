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

## Local development without Supabase

Tests spin up an embedded Postgres through `pgserver`, so `uv run pytest` works with no `DATABASE_URL`. To run the CLI against a local database instead of Supabase:

```bash
uv run python scripts/localdb.py
```

This starts an embedded Postgres with its data in `~/.relay-pgdata` (outside the repo, because pgserver cannot handle the space in this folder's name), leaves it running, and prints the URI to put in `.env` as `DATABASE_URL`. Re-run it after a reboot. Stop it with `uv run python scripts/localdb.py stop`. When you move to Supabase, change `DATABASE_URL` and run `relay migrate` again.
