# Evals and Context Graph

Relay is a personal email agent built as a portfolio project. It triages the owner's email (Atif, the only user), drafts replies and follow-ups from relationship context (Gmail across two accounts, plus Granola meeting notes), and logs every human decision to Supabase as an append-only event log. The logged decisions drive a replay eval harness and outcome linking. The eval model (did the agent finish the job: yes, no, or needs more context) follows the one used by GTM-agent companies, which is the audience the project was built for.

## Model routing (read this first)

The main session is the orchestrator. Its job is planning, deciding, and reviewing, not doing bulk work. It runs on the most expensive model, so it should spend tokens on judgment and delegate the rest.

Route work by difficulty:

| Work | Who does it |
|---|---|
| Find files, grep, read docs or a library README, summarize a long file | `scout` subagent (Haiku) |
| Implement a task that has a clear spec | `builder` subagent (Sonnet) |
| Schema design, eval and judge design, hard debugging, diff review | `architect` subagent (Opus), sparingly |
| Breaking the project into specs, final decisions, talking to Atif | Main session |

Rules for the orchestrator:

- Do not read large files or long tool outputs directly. Send a scout and keep only its conclusion.
- Before delegating to a builder, write a spec: files to touch, behavior, and what done looks like. A vague brief wastes a whole subagent run.
- Do small edits yourself. Spawning a subagent for a one-line change costs more than doing it.
- Run independent subagents in parallel in one message.
- Review builder output by reading the diff and test results, not by re-reading every file.
- If a builder fails twice on the same task, escalate to the architect instead of retrying.

## Safety rules for any agent working here

- Never send a real email or create a real Gmail draft without Atif's explicit approval in chat. The `gmail.compose` scope technically permits sending; no code in this repo may call `users.messages.send`, and reviewers check for it.
- Never commit secrets. Keys live in `.env`, which is git-ignored.
- The database holds other people's emails. Use row-level security, and redact names and addresses in any demo, screenshot or write-up.

## Design decisions already made

- The decision log is append-only. Each decision stores the label (accept, edit, respond, ignore), the reason (edit category or feedback text), and the agent trajectory (which threads, notes and past decisions the draft used).
- Edits are classified as a style or tone gap versus missing situational context, matching Ghost's eval model.
- Triage is its own workflow with its own eval: ignore, notify, draft reply, or draft follow-up. Missed emails are detected by checking whether Atif replied by hand to something the agent skipped.
- The agent predicts accept, edit or rewrite before each draft is shown, and that prediction is logged.
- Past sent mail is backfilled as labeled cases: the agent drafts what it would have sent, and Atif's real reply acts as the edit.
