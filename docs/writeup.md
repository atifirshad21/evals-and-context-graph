# Decision capture for an email agent: what 50 real replies taught me

*Written for people who build agents that act on someone's behalf and need to evaluate
them. Numbers come from my own two Gmail accounts and one Granola note, so the sample is
small and personal. The system design is the point; the numbers are early evidence.*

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

## What the context layer looks like now

The gap report said two-thirds of missing context was knowledge only I have, and a
third was retrievable. Both halves got a build:

- **Meeting facts.** Granola notes are imported and each meeting is distilled into
  typed facts: decisions, commitments by me, commitments by them, open questions, next
  steps. The drafter gets the meetings ranked by counterpart and topic, as facts, not a
  truncated summary. 21 meetings, 360 facts on day one.
- **A memory page per person.** Counterparts are resolved across both mailboxes and
  meeting attendee lists, restricted to people I have written to or met so cold senders
  never become "known". Each active person gets a model-written page: who they are, the
  relationship timeline, open items with dates and sources, and how I write to them.
  Pages are versioned, append-only, refreshed when new mail or a meeting arrives, and
  injected into the draft with the as-of date respected so replays stay honest.
- **Exemplars instead of generic style samples.** The drafter sees my past mail to this
  person, my replies to similar inbound mail, and before/after pairs from the backfill.
  The voice rules moved out of the prompt into a versioned style profile document.
- **Learned style rules.** A job reads my style edits, derives concrete rules with
  evidence (which decisions), proposes a new profile version, and keeps it only if a
  replay shows similarity and the rubric did not get worse. Its first run rejected its
  own proposal: one derived rule was a quoting artifact, and the replay caught it.
- **A rubric judge** scores every draft on its own terms: questions addressed, claims
  and commitments traceable to context, length in my usual band with that person, and a
  sendable-as-is verdict. Difflib similarity to what I actually sent is the tiebreaker.

The last change was the one that moved the needle: the drafter now lists its claims
about me and their sources *before* writing, and a rubric check plus one revision call
runs on the result. Unsupported claims went from 4 to 0 and unsupported commitments from
9 to 3 on the same 25 cases, with the sendable rate back to where it started even though
most drafts now ask me a question when they lack a fact.

Each step was replayed on the same 25 past decisions. The movement per step is inside
the judge's noise, but the direction held: unsupported commitments fell from 8 to 5,
unsupported claims from 6 to 4, and the drafts that had what they needed read closer to
what I sent. The sendable rate is held down by one thing on purpose: the drafter asks
when it lacks a fact only I have. The next gain is supplying those facts from meetings
and person pages on live threads, which the backfill set cannot show.

## Why this matters beyond my inbox

Teams building agents that act for a user (sales follow-ups, support replies, scheduling)
tend to settle on one eval question per workflow: "did the agent complete the job: yes,
no, or needs more context". The decision log answers it per draft, the gap report says
*why* the answer was "needs more context", and the replay harness says whether a change
helped. The whole loop runs on the cheapest model that the eval can't distinguish from
the expensive one, which it currently cannot.

## What I would do next, with real deal data

- Run the same loop over a sales inbox with a CRM, where "retrievable" context is much
  richer and the user-only share should fall.
- Score decisions on outcomes rather than approval, now that outcome linking exists.
- Build the "which context source to add next" view from the gap report across many
  users, which is a product roadmap generated from evals.

## Demo outline (two minutes)

1. A real follow-up draft, with the rationale naming the messages it used.
2. The review step: edit it, watch the judge classify the edit and the log record it.
3. The gap report: 65% user-only, 35% retrievable, with examples.
4. The replay: Sonnet versus Haiku on 25 past decisions, side by side.
5. The eval log in the repo, with every number above and the mistakes along the way.
