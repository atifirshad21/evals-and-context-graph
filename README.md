# Relay

An email agent that drafts replies for one person, and an evaluation loop built from every decision that person makes about those drafts.

Relay reads two Gmail inboxes and a set of Granola meeting notes. For each new email it decides whether to ignore it, mention it in a digest, draft a reply, or draft a follow-up. Every draft waits for a human: accept, edit, respond (send it back with a note), or ignore. Nothing is ever sent by the code. The human's decision, the reason, and the context the agent used are written to an append-only log, and that log is what the rest of the project is built on.

This is a solo portfolio project. The only user is the author, so the numbers below are small and personal. The design is the point.

## How it works

```
Gmail (2 accounts) + Granola notes
        │
        ▼
   triage ──► ignore / notify / draft reply / draft follow-up
        │
        ▼
   drafter ──► draft + rationale + a prediction (accept / edit / rewrite)
        │
        ▼
   human decision ──► accept / edit / respond / ignore  ──►  decision log (Postgres, append-only)
                                                                    │
                        ┌───────────────────────────────────────────┤
                        ▼                                           ▼
                 replay eval harness                        outcome linking
         (re-draft past cases under a new prompt,     (did they reply, book a meeting,
          score against what was really sent)          go quiet, or send a rejection?)
```

**Triage** is rule-first. Category labels, list-unsubscribe headers and known mailers settle about 95% of mail without a model; the rest goes to a small model. Rules may only make the safe call, because a wrong "ignore" produces no draft and nobody notices.

**Drafting** builds a context bundle for each thread: the thread itself, past mail with the same person, meeting facts, a model-written memory page per person, exemplars of the author's own writing, and (newest) precedents from the decision graph. The drafter lists its claims about the author and their sources before writing, and a rubric check plus one revision pass runs on the result. When it needs a fact only the author knows, it asks instead of guessing.

**The decision log** stores the label, the reason (an edit is classified as a style/tone gap or missing situational context), and the agent trajectory. Past sent mail is backfilled as labeled cases: the agent drafts what it would have sent, and the real reply acts as the edit.

**Evals** are per workflow. Triage is scored against what the author actually replied to. Drafting is scored by a rubric judge (questions addressed, claims traceable to context, length in the usual band, sendable as-is) with text similarity to the real reply as a tiebreaker. A replay harness re-drafts the same past cases under a candidate prompt or model and reports what got better and what got worse.

## The context graph

The dashboard's `/graph` page shows what the two inboxes contain as one graph: companies, opportunities (an application or a conversation), email threads and people, joined by edges with a valid-from time so the graph can be read as of any past moment. A rejection in one inbox closes the opportunity, which blocks follow-up drafts on related threads in the other inbox.

Decisions are nodes in the same graph. Each decision is linked to its thread, the opportunity it was about at the time, the situation it was made in (who the counterpart was, whether the opportunity was open, how long the thread had been quiet), what the drafter used, and what happened next. The drafter can look up up to three past decisions from similar situations, with the agent's draft, what the author sent instead, and the outcome, all as of the draft's cutoff so replays never see the future.

Whether this helps is an open question. On 25 replayed cases the precedent block made no measurable difference; the effective sample was about ten threads. The result is logged as such.

## What the data has said so far

From [docs/writeup.md](docs/writeup.md) and the running [docs/eval-log.md](docs/eval-log.md):

- Replaying 50 real replies, the agent's draft matched what was actually sent with a mean similarity of 0.36. The judge put 40 of the 50 gaps down to missing context, 10 to tone. Swapping the drafter from a mid-size to a small model changed nothing.
- About two-thirds of the missing context was knowledge only the author had (availability, preferences, decisions already made). No inbox, CRM or transcript contains it, so the drafter now asks for it.
- The agent predicted "accept" twelve times and was right zero times; it predicted "rewrite" seven times and was right every time. Its prediction is now anchored on base rates from the log.
- Triage reached precision 0.99 and recall 0.67 on a 500-message sample after two log-driven rule changes.
- Many measured changes moved scores by less than the judge's own noise on identical inputs. The eval log records those as "no detectable difference" rather than as wins.

## Stack

Python 3.12, Postgres on Supabase, LangGraph for the drafting server, Claude models (a mid-size model drafts and judges, a small model classifies), the Gmail API with the compose scope only, and a plain HTML dashboard served locally.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The project pins Python 3.12 (`.python-version`) because the `pgserver` test dependency has no Python 3.13 wheels yet.

```bash
uv sync
cp .env.example .env      # then fill in DATABASE_URL and keys
uv run relay migrate      # apply migrations/*.sql
uv run relay db-check     # migration status and row counts
```

`uv run relay --help` lists the commands: Gmail sync, triage, drafting, backfill, replay evals, the context graph, and the dashboard. See [docs/setup.md](docs/setup.md) for the Google OAuth and Granola steps.

## Tests

Tests start a throwaway Postgres via the `pgserver` package, apply the migrations, and tear it down. No external services or API keys are needed.

```bash
uv run pytest
uv run ruff check
```

## Safety and privacy

- No code in this repository calls the Gmail send endpoint. The agent creates drafts; a person sends them.
- `.env`, `credentials/` and `*.token.json` are git-ignored and never committed.
- The database holds other people's email. Every table has row-level security enabled with no policies, so only the service-role connection can read it.
- Names, addresses and company names are redacted in the docs, the dashboard's demo mode (`/graph?redact=1`), and any screenshots or video. Test fixtures use made-up people and domains.
