# Decision capture for an email agent: what 50 real replies taught me

*Draft for Kal. Numbers come from my own two Gmail accounts and one Granola note, so the
sample is small and personal. The system design is the point; the numbers are early evidence.*

## What I built

An email agent that triages my inbox, drafts replies and follow-ups from relationship
context, and pauses for a human decision on every draft: accept, edit, respond, or
ignore. Every decision is written to an append-only event log in Postgres with the
reason, the agent's trajectory (which messages, threads, meetings and past decisions it
read), and a prediction the agent made before the human saw the draft.

The log feeds four things:

- **Per-workflow evals.** Triage has its own eval, scored against what I actually
  replied to. Drafting has its own, scored against what I actually sent.
- **A judge** that classifies every edit as a style/tone gap or missing situational
  context, with the specific missing items named.
- **A context-gap report** that clusters the missing items into "only the user knows
  this" versus "a source could have supplied this".
- **A replay harness** that re-drafts past decisions under a candidate prompt or model
  and reports improvements and regressions before anything ships.

Outcomes are linked back to decisions: did the other person reply, was a meeting
booked, or did silence follow. Approval is a proxy; outcomes are the reward.

## What the data said

**Triage: 95% of mail never needs a model.** Category labels, list-unsubscribe headers
and automated senders decide 95% of messages for free. The remaining 5% go to a small
model. The first version had a silent failure: automated senders mapped to "ignore",
and seven real interview-scheduling emails vanished that way. A wrong "ignore" produces
no draft and no digest line, so nobody notices. The fix was a rule: free rules may only
make the safe call. Misses dropped from 30 to 25, and the number of *silent* misses went
from 9 to 0. On a later 500-message sample built to contain enough real conversations,
triage reached precision 0.99 and recall 0.67 after two more log-driven changes: an
action-phrase gate on one rule, and a policy that drafts anyway when the model is unsure
about someone I already correspond with, because precision had headroom to spend.

**Drafting: the agent is rarely close, and it is not the model's fault.** Replaying 50
past replies, the agent's draft matched what I actually sent with a mean similarity of
0.36. Zero would have been accepted as-is. The judge attributed 40 of 50 gaps to missing
context, 10 to tone. Swapping the drafter from Sonnet to Haiku changed nothing: 0.36
to 0.36, six better, seven worse. At this level of context, model choice is noise.

**Two-thirds of the missing context is knowledge only the user has.** Classifying the
80 missing items: 65% were my availability, my preferences on start dates or
compensation, decisions I had made, or things I had already done. No CRM, inbox or
transcript contains those. 35% were retrievable, mostly facts stated in earlier threads,
then links and attachments. Meeting notes barely featured because almost no thread had
one.

**The agent overestimates itself.** It predicted "accept" twelve times and was right
zero times; it predicted "rewrite" seven times and was right every time.

## What I changed because of it

1. The drafter now asks instead of guessing. When it needs a user-only fact, it leaves a
   placeholder, lists the question, and the human's "respond" answer feeds the re-draft.
   That is your "needs more context" outcome, made a first-class path.
2. Its prediction is anchored on the base rates from the log, and forced to "rewrite"
   whenever it had to ask.
3. The retrievable third is the roadmap, in order: earlier threads, then attachments and
   links, then meeting notes once there are enough of them to matter.

## Why this is relevant to Ghost

Your eval question per workflow is "did the agent complete the job: yes, no, or needs
more context". The decision log answers it per draft, the gap report says *why* the
answer was "needs more context", and the replay harness says whether a change helped.
The whole loop runs on the cheapest model that the eval can't distinguish from the
expensive one, which it currently cannot.

## What I would do next, with real deal data

- Run the same loop over a sales inbox with a CRM, where "retrievable" context is much
  richer and the user-only share should fall.
- Score decisions on outcomes rather than approval, now that outcome linking exists.
- Build the "which context source to add next" view from the gap report across many
  users, which is a product roadmap generated from evals.

## Demo outline (two minutes)

1. A real follow-up draft to you, with the rationale naming the messages it used.
2. The review step: edit it, watch the judge classify the edit and the log record it.
3. The gap report: 65% user-only, 35% retrievable, with examples.
4. The replay: Sonnet versus Haiku on 25 past decisions, side by side.
5. The eval log in the repo, with every number above and the mistakes along the way.
