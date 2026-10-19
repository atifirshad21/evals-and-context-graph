# Relay: Evals and Context Graph

A portfolio project for Kal Prince at Ghost (ghostgtm.ai). An agent triages Atif's email and drafts replies and follow-ups from relationship context: Gmail across two accounts, plus Granola meeting notes. Triage is its own workflow (ignore, notify, draft reply, draft follow-up) with its own eval, and the agent predicts accept, edit or rewrite before each draft is shown.

Every human decision (accept, edit, respond, ignore) is logged to Postgres (Supabase) as an append-only event log, together with the edit category (style/tone gap versus missing context) and the agent trajectory. The logged decisions drive a replay eval harness and outcome linking. Past sent mail is backfilled as labeled cases, with Atif's real reply acting as the edit.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The project pins Python 3.12 (`.python-version`) because the `pgserver` test dependency has no Python 3.13 wheels yet.

```bash
uv sync
cp .env.example .env      # then fill in DATABASE_URL and keys
uv run relay migrate      # apply migrations/*.sql
uv run relay db-check     # migration status and row counts
```

## Tests

Tests start a throwaway Postgres via the `pgserver` package, apply the migrations, and tear it down. No external services or API keys are needed.

```bash
uv run pytest
uv run ruff check
```

## Safety

Never commit `.env`, `credentials/` or `*.token.json`. The database holds other people's email; every table has row-level security enabled with no policies, so only the service-role connection can read it.
