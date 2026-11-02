# Plan: decisions in the context graph, and precedents for the drafter

Status: planned 1 Nov 2026. Nothing built yet.

## Why

Relay has two halves of a context graph that do not touch:

- The **entity graph** (migration 0016): companies, opportunities, threads and people, joined by
  ABOUT, AT, WORKS_AT and CLOSES edges with a `valid_from` time.
- The **decision log** (migration 0001): every accept, edit, respond or ignore, the reason, the
  agent's trajectory, and the outcome on the thread afterwards.

A context graph joins them, so the agent can ask "what did Atif do last time in a situation like
this, and did it work?". This plan does that, then measures whether it makes drafts better.

## Data we have (1 Nov 2026)

| | Count |
|---|---|
| Decisions | 72 (50 backfill, 22 inbox) |
| Decisions on a thread with an outcome | 60 |
| Decided threads linked to an opportunity | 24 |
| Outcomes | 43 replied, 7 meeting booked, 10 no reply after 7 days, 8 no reply after 14 days |

Small. Precedents will be thin, and the replay sits at the edge of the noise rule.

## Step 1: decisions as graph nodes

Derive, do not copy. A new view builds decision edges from the tables that already exist, so the
decision log stays the one source of truth.

| Edge | From the data |
|---|---|
| decision ON thread | `decisions.draft_id` to `drafts.thread_id` |
| decision USED note, thread or past decision | `drafts.trajectory` |
| decision ABOUT opportunity | the thread's ABOUT edge as of the decision time |
| decision RESULTED_IN outcome | `outcomes` on the same draft or thread, after the decision |

Each decision also gets a **situation**, computed as of the decision time:

- kind: reply or follow-up
- counterpart group: recruiter, founder, friend and so on (the groups from the style profile)
- opportunity status and nudge count
- days the thread had been quiet

**Better outcomes.** Today a polite rejection counts as `replied`. A reply that carries a CLOSES
edge, or a CLOSES edge on the same opportunity soon after, becomes `rejected`. So outcomes read:
replied, rejected, meeting booked, silence.

## Step 2: precedent lookup and draft-v11

`precedents(thread, as_of, k=3)` ranks past decisions:

1. same opportunity
2. same company
3. same situation (counterpart group, reply or follow-up, opportunity status)
4. text similarity breaks ties

Each precedent carries: what the agent drafted, what Atif changed and why (edit category or
feedback), and what happened next.

The drafter sees them as a `<precedent tag="prec-1">` block in **draft-v11**, citable like the
opportunity block. Today the closest thing is the `<exemplars>` block: up to six past emails picked
by counterpart and text match, including one "agent draft vs what Atif sent" pair. Exemplars stay,
because they teach style. Precedents add the situation and the outcome, and any decision shown as
a precedent is dropped from the exemplars so the drafter does not see it twice.

Decision time is the real event time. For backfill cases that is when Atif actually sent the reply,
not when the backfill ran, otherwise every backfilled decision would look like it happened last
week.

**No peeking at the future.** A precedent counts only if both the decision and its outcome were
known before the email being drafted. The thread being drafted is excluded. This matters most in
replays, where later data is already in the database.

**A block, not a tool, for now.** It is cheaper, it behaves the same on every run so replays stay
comparable, and 72 decisions are not enough to explore. When the log is bigger, the same function
becomes a tool the agent can call.

## Step 3: review

The architect reviews the as-of rules for leakage before any replay runs.

## Step 4: measure

Replay 25 backfill cases with `--precedent off` (v10) and `--precedent on` (v11). About $3 to $6.

Read, in this order:

1. correctness mean
2. similarity to what Atif actually sent
3. share of edits that were missing context (should drop)
4. how often a draft cites a precedent that worked
5. repetition against precedent text (the drafter must not copy an old email)

If it looks promising, run the rest of the backfill. "No detectable difference yet" is a valid
result and gets logged as such in `docs/eval-log.md`.

## Step 5: dashboard (later)

Decision nodes on `/graph`: click a company and see what Atif decided there and how it went. Names
redacted for any demo.

## Rules that do not change

- No code calls `users.messages.send`.
- The decision log stays append-only. The new pieces are views and functions, not edits to it.
- Precedents hold other people's email text; they stay in the database under row-level security.
