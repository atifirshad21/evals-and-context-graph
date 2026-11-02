# Triage eval log

Real-history evals of the triage workflow. Ground truth is behavioural: a message
`needs_reply` if the user sent a non-draft, non-reaction reply in the thread within 14
days, and it is the latest inbound before that reply. Everything else is `no_reply`.
Only this binary label is trustworthy; ignore-vs-notify has no ground truth.

## 2026-10-19, account atifirshad0710, newest 300 messages

- 98% decided by free rules, 2% by the model (5 messages).
- Only 2 positives in the sample; both missed. Both were label noise: one reply was a
  Gmail emoji reaction, the other an acknowledgement of a group FYI.
- Re-running the model on the same borderline message flipped notify → draft_reply at
  the same confidence. Led to the `--repeats` stability measurement.
- Sample was useless for recall: the newest 300 messages are almost all newsletters.
  Led to `--sample stratified`.

## 2026-10-19, same account, newest 2000 messages

| metric | value |
|---|---|
| decided by rules / model | 1895 (95%) / 105 (5%) |
| needs_reply in sample | 59 |
| draft_reply precision | 0.72 (40 drafted) |
| draft_reply recall | 0.49 |
| missed replies | 30 (9 predicted ignore, 21 notify) |

Breakdown of the misses after the reaction filter landed (23 remained):

| decider | predicted | n | what they were |
|---|---|---|---|
| model | notify | 13 | thank-yous, thumbs-up from the other side, "updated my calendar", support-ticket closures. The user replied out of courtesy. Mostly label noise, a few real (a revised offer letter). |
| rule:automated_sender | ignore | 8 | 7 × BambooHR "Online Interview Request" from a notifications@ address, 1 × booking confirmation. **Real bug**: the rule silently ignores action-bearing automated mail. |
| rule:calendar | notify | 2 | invites the user accepted by replying. Acceptable. |

Takeaways:

1. The dangerous errors are the silent ones. `ignore` produces no draft and no digest
   line, so a wrong ignore is invisible. `automated_sender` must not map to `ignore`.
2. Rules are the cost story: 95% of mail never reaches a model. They must stay free but
   must only make the *safe* call (notify), never the silent one, unless a category
   label says promo/social/forums.
3. Recall against behavioural truth will always look low, because people reply to things
   that did not strictly need a reply. The number that matters for the product is
   missed replies that were real asks. Those were the 8 rule misses plus roughly 3 of
   the model's.

## 2026-10-19, same account, 2000 messages, rules v3 + reaction filter

| metric | v2 | v3 |
|---|---|---|
| needs_reply in sample | 59 | 52 (reactions no longer count as replies) |
| draft_reply precision | 0.72 | 0.73 |
| draft_reply recall | 0.49 | 0.52 |
| missed replies | 30 | 25 |
| of which silently ignored | 9 | **0** |
| predicted notify | 177 | 643 |
| decided by rules | 95% | 95% |

The change was not about recall. It was about where the misses land. Every remaining
miss is a `notify`, which appears in the skipped digest, so a wrong call is visible and
becomes a `triage_misses` row when the user replies by hand. The price is a notify
bucket 3.6× larger (automated senders now notify instead of ignore); the digest needs
ranking before it is pleasant to read. Rules still decide 95% of mail for free.

## 2026-10-19, first draft backfill, account atifirshad0710, 10 of 108 candidate pairs

For each past inbound the user replied to, the agent drafted a reply as of the moment
before the real reply, and the real reply was scored as the human's edit.

| metric | value |
|---|---|
| accept (similarity ≥ 0.9) | 0 |
| edit | 10 (8 missing_context, 2 style_tone) |
| similarity mean / median | 0.35 / 0.39 |
| prediction accuracy | 0.30 (rewrite 2/2, edit 1/6, accept 0/2) |

Reading: with only thread history and one meeting note, the agent is rarely close to
what the user actually wrote, and the judge attributes most of the gap to facts the
draft did not have, not to tone. That is the context-gap signal: the next question is
*which* context, aggregated across many decisions. The judge produces an explanation and
a list of missing items, but this first run did not persist them; fixed next so the gap
report can be built from the log.

## 2026-10-19, backfill at 50 cases, first context-gap report

| metric | value |
|---|---|
| cases | 50 (108 candidates in 180 days) |
| accept | 0 |
| edit: missing_context / style_tone | 40 / 10 |
| similarity mean / median | 0.36 / 0.35 |
| prediction accuracy | 0.23 (rewrite 7/7, edit 2/21, accept 0/12) |
| missing-context edits with no meeting note | 38 of 40 |

Two findings:

1. **The missing context is mostly the user's own knowledge, not a missing source.**
   Raw missing items: availability for a call, availability dates, chosen meeting time,
   answer to whether Atif was joining, confirmation the call took place, start date,
   compensation expectations. A CRM, inbox or meeting note cannot supply any of these.
   The correct agent behaviour is to *ask* (Kal's "needs more context" outcome) rather
   than draft a confident guess. A second bucket is retrievable: an attached spreadsheet,
   work examples, a booking reference. That split, user-only vs retrievable, is the
   actionable output of the gap report and needs a model-assisted clustering pass; the
   exact-match clustering produced 20 singletons for one underlying theme.

2. **The prediction step is miscalibrated.** The drafter predicted `accept` 12 times and
   was never right; it predicted `rewrite` 7 times and was always right. It is
   overconfident in its own drafts. Either feed it the base rate from the log, or move
   prediction to a separate cheap judge that sees the gap taxonomy.

## 2026-10-19, classified gap report (80 missing items from 40 missing-context edits)

| kind | share | categories |
|---|---|---|
| user_only | 65% (52) | availability 17, user_preference 17, user_decision 9, user_status 9 |
| retrievable | 35% (28) | prior_thread 13, external_fact 9, attachment 5, meeting_note 1 |

Two-thirds of what the drafts lacked cannot come from any data source: when the user is
free, what start date they want, whether they will attend, what they already sent. The
agent's correct move is to ask, which is Kal's "needs more context" outcome. The
retrievable third is concrete roadmap: better use of earlier threads first, then links
and attachments; meeting notes barely feature because almost no threads had one (38 of
40 drafts had no meeting note available).

## 2026-10-19, replay: Haiku as the draft model (25 backfill cases)

| | Sonnet (baseline) | Haiku (candidate) |
|---|---|---|
| similarity mean | 0.36 | 0.36 |
| similarity median | 0.39 | 0.41 |
| improved / regressed / unchanged | | 6 / 7 / 12 |
| category shift | 21 stayed missing_context, 1 style→missing, 3 style stayed | |

No measurable difference. With the context the agent currently gets, model choice does
not move draft quality; the ceiling is context. The cost implication is direct: run the
drafter on the cheaper model until the context layer improves, and re-run this replay
after each context change to see when the stronger model starts to matter.

## 2026-10-20, first live triage run, both accounts, last 7 days

| | atifirshad0710 | atifirshad21 |
|---|---|---|
| messages triaged | 430 | 398 |
| ignore (rules / model) | 315 / 2 | 281 / 1 |
| notify (rules / model) | 102 / 3 | 99 / 9 |
| draft_reply (model) | 8 | 8 |
| draft_followup (silence ≥ 7d) | 22 | 2 |
| misses caught | 2 | 0 |

Model calls: 31 of 828 messages (3.7%). The 16 draft_reply calls were all real asks
(interview scheduling, a warm intro, a referral, a recruiter JD, a form to confirm).

Two findings:
1. **The last silent-ignore path.** A recruiter the user had already emailed sent through
   a sequencing tool; Gmail labelled it CATEGORY_PROMOTIONS and `rule:promo_label`
   ignored it. The user replied by hand and `detect_misses` logged it. Fix: bulk-label
   rules do not fire for known senders (rules v4).
2. **The notify digest is unreadable at ~200 entries/week**, almost all application
   receipts from a few automated senders. Fix: rank model-decided and known-sender
   entries first, collapse receipts into one line per sender, and append the caught
   misses so the digest is also the error report.

## 2026-10-20, stratified eval (500 messages, 103 needs_reply), rules v4 → v5 + known-sender policy

| metric | v4 | v5 + policy |
|---|---|---|
| draft_reply precision | 1.00 (51 drafted) | 0.99 (70 drafted, 1 false alarm) |
| draft_reply recall | 0.50 | 0.67 |
| missed replies | 52 (49 notify, 3 ignore) | 34 (32 notify, 2 ignore) |
| decided by rules / model | 82% / 18% | 75% / 25% |

Breakdown of the 52 v4 misses that drove the change: 12 were `rule:updates_unknown_sender`
on BambooHR "Online Interview Request" mail (the action-phrase gate had not been applied
to that rule); 34 were model `notify`, 30 from known senders, 11 at confidence ≤ 0.7.

Two changes: (1) rules v5 gates updates-from-unknown-sender on action phrases, so those
go to the model; (2) policy: a model `notify` from a known sender at confidence ≤ 0.7
becomes `draft_reply`. Rationale: precision was 1.00, so false alarms were free to spend;
a wrong draft costs one click, a wrong notify costs a missed reply.

Remaining 34 misses are mostly courtesy replies to closures (thank-yous, rejections,
"added credits", thumbs-ups from the other side) where behavioural truth over-counts.
Recall against that truth will plateau below 1.0 by design.

Stratified sampling matters: the newest-N sample is 95% rules; the stratified sample
is 75% rules because it is half real conversations. Quote the sample with the number.

## 2026-10-21, rubric judge introduced; replay baseline before meeting context

A rubric judge (Haiku, `rubric-v1`) now scores every draft on its own terms: every
question in the trigger addressed; no claim the context does not support; no commitment
the context does not back; length within the band the user uses with that counterpart;
and a sendable-as-is verdict. Difflib similarity stays as a tiebreaker.

Replay, 25 backfill cases, stored v1 drafts vs the current v3 drafter, same code, no
meeting context yet (1 meeting in the database):

| | stored v1 drafts | v3 drafter |
|---|---|---|
| similarity mean / median | 0.36 / 0.39 | 0.38 / 0.41 |
| drafts that asked the user | 0 | 13 |
| sendable rate | 0.44 | 0.32 |
| mean rubric score | 0.73 | 0.72 |
| unsupported commitments | 8 | 5 |
| questions unaddressed | 13 | 16 |

Reading: v3 asks instead of guessing, which is what the gap analysis called for, and
unsupported commitments fell. But a draft with a placeholder is not sendable, so the
rubric's sendable rate drops and "questions unaddressed" rises (a question the drafter
turned back to the user counts as unaddressed). The two signals have to be read
together: sendable-as-is measures finish, asking measures honesty. The number to move
with better context is "asked": if the agent had the fact, it would not need to ask.

## 2026-10-21, meeting context: 21 Granola meetings imported, 360 facts extracted

Import via the desktop Granola MCP connector (output saved to files, `relay granola
import-mcp`), then one Haiku extraction per meeting: 237 facts, 61 next steps, 21
decisions, 15 open questions, 15 user commitments, 11 commitments by others.

Replay of the same 25 backfill cases, same code, before and after import:

| | before | after |
|---|---|---|
| candidate similarity mean / median | 0.38 / 0.41 | 0.38 / 0.44 |
| asked the user | 13 | 14 |
| sendable rate | 0.32 | 0.28 |
| cases with any meeting in context | 0 | **0** |

The replay cannot see the effect: Granola's free plan exposes 30 days, so every meeting
is dated 21 Sep or later, and `relevant_meetings` is cut off at each case's reply time,
which for these counterparts is earlier. The judge's run-to-run noise is visible too:
the stored baseline drafts scored 0.44 then 0.48 sendable on identical input, so
differences under about 0.05 on 25 cases mean nothing.

What does show the plumbing: a live follow-up draft to the Ghost contact used 14
extracted facts from their meeting. The same draft also exposed a prompt gap: it wrote
"I've been working on a project", then said in its own rationale that this was an
invented user_status fact. The ask-instead-of-guess rule exists but was not followed;
the rubric's unsupported-claims dimension is the right place to catch it, and the fix
is a prompt rule that any sentence about what the user has done must trace to a context
item or become a question.

Meeting context will be measured on live decisions from here on, where the meetings
exist, not on the backfill set.

## 2026-10-21, people resolution and per-person memory

`relay people resolve` over both mailboxes and the Granola participant lists:

| | count |
|---|---|
| addresses considered | 1,401 |
| automated senders skipped | 206 |
| cold (never written to, never met) skipped | 1,059 |
| people created | 133 (3 cross-mailbox merges) |

The restriction to "written to or met" is deliberate: `is_known_sender` treats any
person record as known, and several triage rules stand down for known senders, so a
person record for every cold sender would have widened those rules silently.

`relay people refresh` wrote a first memory page for the 60 most active counterparts,
one Haiku call each. Spot check of the page for the Ghost contact: correct timeline of
the screening, the interview, the "chose another candidate, stay in touch" message and
the later advice; two open items with dates and sources; the user's greeting, sign-off,
median length (65 words) and register. Nothing invented. The page is now injected into
the drafter payload with `as_of` respected, and refreshed by the loop when new mail or a
meeting involving that person arrives.

## 2026-10-21, draft-v4: exemplars and a style profile document

Changes: `_style_samples` (5 newest outbound mails, any recipient, 400 chars) replaced by
exemplar retrieval (the user's past mail to this person, the user's replies to similar
inbound mail found by full-text search, and backfill before/after pairs); the hardcoded
voice rules moved into a versioned style profile document; a rule that any sentence about
what the user has done or will do must trace to a context item or become a question.

Same 25 backfill cases, rubric judge on both sides:

| | stored v1 drafts | v3 (today, earlier) | v4 |
|---|---|---|---|
| similarity mean / median | 0.36 / 0.39 | 0.38 / 0.41 | 0.39 / 0.42 |
| similarity, drafts that did not ask | 0.36 | 0.34 | 0.39 |
| asked the user | 0 | 13 | 14 |
| unsupported claims | 3–6 | 3 | 4 |
| unsupported commitments | 7–9 | 5 | 5 |
| length failures | 3–4 | 4 | 3 |
| sendable rate | 0.44–0.48 | 0.32 | 0.28 |

Reading: each step is inside the judge's noise on its own, but the direction holds
across v1 → v3 → v4 on the dimensions context should affect: fewer unsupported claims
and commitments, better length, and the drafts that had what they needed now read
closer to what the user sent (0.39 vs 0.34). Sendable-as-is is pinned down by asking,
which is by design until the asked-for facts arrive from a source. The next measurable
gain is to reduce "asked" by supplying user-only facts from meeting facts and person
pages on live threads, which this backfill set cannot exercise.

## 2026-10-21, style learning from edits: first run rejected by its own check

`relay draft style learn` read the 10 style_tone edits, derived 4 rules each backed by
2 to 5 decisions (drop the greeting line for colleagues; end after the answer, no "let
me know if you need anything"; at most one short thanks; hard-wrap at 75 characters),
composed a proposed profile, and replayed 20 cases with the current and the proposed
profile.

| | current profile | proposed |
|---|---|---|
| similarity mean | 0.34 | 0.33 |
| rubric mean | 0.65 | 0.64 |
| unsendable | 15 | 17 |

Rejected, nothing stored. Two lessons. The "hard-wrap at 75 characters" rule is an
artifact of how the user's mail client wraps quoted text, not a voice preference, and
the rule deriver cannot tell the difference from diffs alone; the replay check is what
stops it reaching the drafter. And the rules differed between a dry run and the real run
on the same 10 edits, so with this few edits the derivation is unstable. The job should
run again once there are 30 or more style edits from live decisions, and rule
derivation should see the stripped bodies rather than raw diffs.

## 2026-10-22, draft-v5: check before writing, revise on violation

Observed on live drafts: the model wrote a sentence and then flagged it in its own
rationale ("I've been working on a project" as an invented user_status fact; "Hope
things are going well" as a filler the profile forbids). Rationale came after body in
the output schema, so noticing could not change the draft.

Change: the output schema now generates `checks` first (every claim about the user
with its source tag, and the style rules that apply), then the body. After the model
returns, a deterministic filler check and the rubric judge run on the body; any
unsupported claim or commitment, unresolved user claim, or banned opener triggers one
revision call. Questions the draft turns back to the user do not trigger revision.
Same loop in backfill and replay. The 4 GB test-server growth found the same day was
the fixture never dropping per-test databases; fixed.

Same 25 backfill cases:

| | stored v1 drafts | v4 | v5 |
|---|---|---|---|
| similarity mean / median | 0.36 / 0.39 | 0.39 / 0.42 | 0.37 / 0.41 |
| asked the user | 0 | 14 | 15 |
| revised by the self-check | – | – | 7 |
| unsupported claims | 4–6 | 4 | **0** |
| unsupported commitments | 7–9 | 5 | **3** |
| length failures | 3–4 | 3 | 2 |
| rubric mean score | 0.72 | 0.72 | **0.80** |
| sendable rate | 0.40–0.48 | 0.28 | 0.40 |

Reading: the first change today that is clearly outside judge noise. Unsupported
claims went to zero and commitments fell by two-thirds, and the sendable rate recovered
to the v1 level even though 15 of 25 drafts ask the user something. Seven drafts needed
the revision call, so the pre-check alone is not enough; the loop is. Cost is one extra
Haiku call per draft and one extra Sonnet call on roughly a quarter of drafts. The
"trajectory mismatches: 25" line is expected: v5 trajectories carry keys the stored v1
drafts never had, and prior decisions have accumulated since.

## 2026-10-23, step 1 of the writing-quality plan: style profile seeded from the sent-mail corpus

`style_profiles` was empty, so every draft ran on `DEFAULT_STYLE_PROFILE`, a hand-written
guess ("short and plain" to everyone). `relay draft style seed` now derives the profile
from the user's own mail: 255 outbound messages across both accounts (quoted history
stripped), each counterpart assigned to a relationship group (recruiters 168, vendors and
support 30, colleagues 5, friends and family 4, other 48; rules first, a Haiku call for
the 35 ambiguous ones), then one Opus 5.5 call that must cite `msg-N` evidence for every
rule and phrase. Validation dropped anything with fewer than two citations, phrases not
found in the group's messages, "never" rules whose phrase he actually uses, and rules
describing his typos (a drafter that reads "typos are left uncorrected" plants typos).
Result: 46 rules, 26 phrases, stored as version 1 for both accounts with per-message
provenance. The drafter now sees the general sections plus only the subsection for the
counterpart's group.

What the data corrected: recruiter replies are short (median 30 words, n=168), general
and colleague mail is longer (median 60-74). He signs "Best, / Atif" in 235 of 255
messages, opens recruiter replies with "Thanks for reaching out", nudges with "Just
wanted to follow up", and never writes "Dear", "hope this finds you well" or "thanks in
advance".

Replay, same 25 backfill cases, Sonnet 5.5 drafter, Haiku rubric:

| candidate | similarity mean / median | asked | revised | sendable | rubric mean | improved / regressed |
|---|---|---|---|---|---|---|
| v5 + default profile (yesterday) | 0.37 / 0.41 | 15 | 7 | 0.40 | 0.80 | 8 / 4 |
| v5 + seeded profile | 0.35 / 0.39 | 13 | 14 | 0.32 | 0.74 | 3 / 10 |
| v6 + default profile | 0.38 / 0.43 | 17 | 11 | 0.24 | 0.77 | 8 / 5 |
| v6 + seeded profile | 0.37 / 0.40 | 13 | 14 | 0.36 | 0.75 | 6 / 4 |

The first seeded run regressed. Reading the cases: the drafter treated the profile's
phrases and length bands as a template, answering a scheduling ask with "Thanks so much,
looking forward to speaking!" and returning one empty body for a booking confirmation.
draft-v6 reframes the Voice rules (substance before style, length figures are typical
not a cap, a profile phrase only when the same situation arises, never an empty body)
and the self-check now treats an empty body as a violation that triggers the revision.
With that, the seeded profile is level with the default on every metric.

Judge noise, measured for the first time: the same 25 stored baseline drafts scored
sendable 0.40, 0.44, 0.36 and 0.28 across the four runs, rubric mean 0.69-0.73. That is
plus or minus two cases. None of the rows above differs from another by more than that.
Two conclusions: this harness cannot see what the profile is for (voice), which is what
step 3's voice dimension and calibration against the user's own ratings must fix; and
replays need more than 25 cases or a stronger judge before small prompt changes can be
ranked. Decision: keep the seeded profile (it is evidence, the default was a guess) and
draft-v6, and treat the rubric as a correctness gate only until step 3.

Also today: the Supabase database was 277 MB; the full-text index from migration 0011
was 116 MB of that and had never been scanned, so migration 0012 drops it.

## 2026-10-23, step 2: user-facts memory

Facts the user types into an edit or an Agent Inbox answer were not stored anywhere, so
the next recruiter got the same four placeholders. Migration 0013 adds `user_facts`, an
append-only table keyed by a short name (notice_period, work_authorization,
onsite_preference, ...): the latest row per key wins, an empty value retracts, volatile
kinds (availability, user_decision) carry a `valid_to`. After an edit that filled a
placeholder, or an answer to a question the draft asked, one Haiku call extracts the facts
the user supplied (`facts-v1`); the prompt rules out thread context (who forwarded what,
who should reply), which the first dry run had mistaken for a fact. Facts are about the
user, not a mailbox, so both accounts read the same set. The drafter (draft-v7) gets a
`<user_facts>` block with `fact-N` tags it must cite in `checks.user_claims`, and is told
to answer from facts before asking. `relay draft facts list|add|forget|backfill`.

Backfill over the four live inbox decisions stored three facts, all from the recruiter
edit of 2026-10-23: notice period, onsite preference in SF, open to similar roles.

Measured on that recruiter thread (the one live edit so far), replayed with the facts
hidden and then injected:

| | facts hidden | facts injected |
|---|---|---|
| placeholders in the draft | 4 | 1 |
| questions asked | 4 | 1 (work authorization, never supplied) |
| similarity to the real reply | 0.58 | 0.65 |

On the 25 backfill cases, with the seeded profile and current facts: similarity 0.39 /
0.42 (the best row so far, up from 0.37 / 0.40 for v6 + seed), asked 12 of 25, asked
about a known fact 0 of 25, sendable 0.36, rubric mean 0.72, 15 of 25 revised. The
backfill cases predate the facts, so the gain there is the v7 wording plus noise; the
recruiter thread is the real evidence. The next placeholder the user fills in becomes a
fact within the same loop cycle.

Also today: `relay gmail prune --apply --vacuum full` removed 6,763 promotional and
second-account messages and 6,544 empty threads; database 277 MB to 72 MB, every draft,
decision and outcome intact.

## 2026-10-24, step 4: ask first, draft second

Until now a draft with open questions went to Gmail full of brackets and the questions
rode along on the card. Now, when the drafter has questions, the Gmail draft is held
(`gmail_drafts` action `held`, migration 0015), the Agent Inbox card leads with
"Questions first: answer these and the draft is written to Gmail", and the draft is
written only when a redraft after the answers has no questions left, when the user
accepts or edits the held draft anyway, or at the round limit with the placeholders
still in. `RELAY_ASK_FIRST=off` restores the old flow; every draft records its mode in
the trajectory and `relay evals summary` reports live accept rates per mode, so the two
can be compared on real decisions. Cards answered by hand in Gmail cannot be matched to a
held draft, so those stay open until used. Nothing to measure yet: the comparison needs
live decisions under both modes.

Also found today: the similar-mail search behind every draft vectorised every stored
body per call, 15 s each and three per draft, which is what was dropping the pooler
connections in the loop and the replays. Gathering the candidate rows first cut a gather
from 30-45 s to under 4 s.

## 2026-10-24, step 3: a voice dimension, gated behind calibration

The rubric scored only correctness (questions, claims, commitments, length), so no replay
could see what the seeded profile is for. rubric-v2 adds two judgments made against the
user's own mail to this counterpart (up to six exemplars plus the relationship section
of the profile): `voice_match` 1-5 with the specific mismatch named, and `prose_ok` with
the issues listed (a bracket left in, hedging such as "I wanted to", filler, two ideas in
one sentence, generic nouns). Six dimensions now; `score` is 1 - failed/6, and
`correctness_score` keeps the old four-dimension number so earlier runs stay comparable.
A deterministic prose pre-check (brackets, four hedging phrases, sentences over 40 words)
runs in the self-check regardless of the model.

The judge's voice and prose findings drive revisions and style learning only once
`relay evals calibrate` passes: `relay evals rate` shows the user recent drafts one at a
time for a 1-5 "does this read like you wrote it", and calibration compares the judge's
`voice_match` to those ratings (needs n >= 15, within-one agreement >= 0.7, Spearman
>= 0.4, against the current rubric prompt version). Until then voice is reported, not
enforced. Rating is the user's next action.

First live reading, same 25 backfill cases, draft-v7 + seeded profile + facts, Haiku
judge: mean `voice_match` 3.24 for the stored v1 drafts and 3.24 for the candidate;
prose ok 0.44 vs 0.36 (the candidate asks in 14 of 25 cases and a bracket fails prose);
correctness mean 0.78 vs 0.72; sendable 0.40 both. Either the drafts really do sound
alike to this judge or the judge cannot tell; the calibration decides which, and that is
why nothing acts on the number yet.

## 2026-10-24, step 5: Opus 5.5 at effort high against Sonnet 5.5 at medium

The last drafter comparison (Haiku vs Sonnet) ran when context was the ceiling. This one
runs with the seeded profile, the user facts and the voice dimension, and prices every
call (`src/relay/usage.py`; the replay report now carries a cost block, split drafter vs
judges). Same 25 backfill cases plus the two live inbox decisions, Haiku rubric-v2.

| | Sonnet 5.5, medium | Opus 5.5, high |
|---|---|---|
| similarity mean / median (25) | 0.36 / 0.40 | 0.36 / 0.38 |
| asked | 14 | 12 |
| revised by the self-check | 14 | 15 |
| sendable | 0.40 | 0.44 |
| correctness mean (4 dims) | 0.74 | 0.78 |
| voice_match mean (uncalibrated) | 3.24 | 3.44 |
| prose ok | 0.36 | 0.36 |
| improved / regressed | 6 / 6 | 7 / 9 |
| live inbox (2 cases) similarity | 0.62 | 0.38 |
| drafter calls per case | 1.56 | 1.60 |
| cost per case, drafter + self-check + judges | $0.046 | $0.107 |

Reading: every difference is inside the plus-or-minus-two-case noise measured yesterday,
and the one number that leans Opus (voice 3.44 vs 3.24) comes from a judge that has not
been calibrated against the user. On the two live cases Opus did worse. At 2.3x the cost
per draft there is no evidence yet that the stronger drafter buys anything this harness
can see. Decision: Sonnet 5.5 at medium stays the live drafter. Revisit once the voice
judge is trusted and the case set is larger; the comparison itself is now one command.

Cost of a live draft today, for the record: roughly 5 cents all in (one or two Sonnet
calls plus five Haiku calls for the rubric, judge, facts and revision checks).

## 2026-10-24, first voice calibration: the judge is safe and uninformative

The user rated 11 drafts (1-5, "does this read like you wrote it") and the Haiku judge
rated the same drafts on `voice_match`:

| | |
|---|---|
| within-one agreement | 1.00 |
| Spearman rank correlation | -0.14 |
| mean absolute difference | 0.73 |

Every judge score sat within one point of the user's, because the judge gives almost
everything a 3 or a 4; it ranks nothing. The user's own range was 2 to 4. So the gate did
its job: the voice dimension stays advisory, and no revision or style-learning run will
act on it. Four more ratings are needed to reach the n=15 floor, but the rank agreement
will not get there with this judge; the judge prompt or model is the next thing to
change, with these ratings as the test set.

What the user's notes said, which the rubric cannot see at all: five of eleven drafts
restated things he had already sent earlier in the same thread ("she already responded,
it doesn't make sense to repeat", "I have already followed up", "repeating again and
again the same"). Three successive redrafts on the recruiter thread were rated 4, 3, 2 as
the repetition accumulated. One was called "robotic". This is a thread-awareness defect,
not a voice one: the drafter treats its own earlier content and the user's own prior
replies as things to say again. Next change: the user's own outbound messages in the
thread become "already said", with a self-check that flags a draft overlapping them.

## 2026-10-24, draft-v8: already said

From the rating notes. The drafter now receives the user's own earlier replies in the
thread as `<already_said>` (newest three, quoted history stripped, with whether the
counterpart has replied since), with the rule that everything there has reached the
counterpart and is not restated: reply to what is new, a nudge is one or two sentences,
refer back in half a sentence at most. `checks.already_said_avoided` makes the model
list what it is deliberately not repeating before it writes. A deterministic overlap
check (sentence similarity or token overlap against the user's earlier mail, plus a
whole-body near-duplicate test) runs in the self-check and triggers the one revision.
Replays now report a repetition rate for the stored drafts and the candidate.

Same 25 backfill cases and the two live inbox cases, seeded profile, facts, rubric-v2:

| | stored drafts | draft-v8 |
|---|---|---|
| cases repeating the user's earlier mail (25) | 0.08 | 0.00 |
| similarity mean / median | 0.36 / 0.39 | 0.38 / 0.42 |
| asked | - | 11 |
| sendable | 0.44 | 0.52 |
| correctness mean | 0.71 | 0.78 |
| voice_match (advisory) | 3.24 | 3.32 |
| cost per case | - | $0.049 |

Two of the twenty-five stored drafts repeated the user's own earlier message; v8 repeats
none and broke none, and every other number moved the right way, though each by less
than the judge's noise. The live cases the user flagged were follow-ups restating a
follow-up, which this check covers once the earlier follow-up is in the thread as sent
mail. draft-v8 is live.

Where the day ends: the loop runs draft-v8 with the seeded style, the facts memory,
questions-first cards, rubric-v2 with voice advisory, and ask-first on. Open: the voice
judge needs a better prompt or model before it can be trusted (the user's 11 ratings are
its test set), and the rating set should come from the main account, which holds 79 of
the 95 live drafts.

## 2026-10-24, second voice calibration: 25 ratings, same verdict

With 14 more ratings from the main account (25 in all): within-one 0.96, Spearman 0.09,
mean absolute difference 0.72. The judge gave a 3 to every draft the user rated 2, and
3 or 4 to everything else. The count floor is met and the gate still holds: the voice
dimension stays advisory. The 25 ratings with notes are the test set for the next judge;
`relay evals calibrate` scores any candidate judge prompt or model against them in one
command, so improving the judge is now an ordinary hill-climb.

What the main-account notes added (14 ratings, 9 with notes): the defect behind most low
ratings is in follow-up drafts, not replies. When the agent drafts a follow-up, the
message it "replies to" is the user's own last sent email, so the draft answers the user
("their message is my last message and the draft is just me replying to myself", five
times in different words). The already-said check now stops the restating, but the
framing is wrong at the source: a follow-up is a nudge about silence since the user's
last message, and the card should show that message as unanswered, not as something to
answer. Two policy gaps beside it: the agent proposed a follow-up after a rejection
("another guy from the team gave me the rejection"), and after several earlier nudges
("after multiple follow-ups it doesn't make sense"). Next change, in the follow-up
workflow: no follow-up once a thread holds a rejection, a cap of two nudges per thread,
and the follow-up draft framed as a nudge with the unanswered message shown as such.

## 2026-10-24, follow-ups as nudges (draft-v9, triage-silence-v2)

From the rating notes and the numbers behind them: all 33 follow-up drafts were keyed to
the user's own last message, every one of the 9 the user acted on was ignored, 8 sat on
threads already holding a rejection, 7 on threads he had already nudged twice or more.

Three changes. The silence detector now skips a thread the counterpart has closed (a
rejection phrase in the newest inbound message: "other candidates", "decided to move
forward with another", "regret to inform", 15 patterns) and a thread with two nudges
already sent, and reports both in the cycle line (`followups: N new (closed X, capped
Y)`). The drafter gets the follow-up as what it is: the unanswered message is marked as
the user's own with the days of silence and the nudges sent, and the task is a one-to-
three sentence nudge, the last one shorter with an easy out. The card shows "Your message
from <date>, unanswered for N days" with its first lines, and reply cards now show the
message being answered the same way.

`relay triage followups --audit` replays today's rules over the past follow-up drafts:
of 33, 7 would have been blocked as closed and 3 as capped, 23 allowed. The first live
cycle on the new rules capped two threads and proposed none. Known gap: a rejection sent
in a different thread by a teammate is not seen; that needs an edge between threads about
the same application.

Reply drafts are unaffected by construction (the only reply-visible change is two
sentences scoped to follow-ups), and two v9 replays of the 25 reply cases agree with
each other: sendable 0.32 and 0.36, correctness 0.72 and 0.72, repetition 0.04 and 0.00,
similarity 0.38 and 0.36. The v8 run's 0.52 sendable the day before was therefore a high
draw of the same prompt family, whose sendable has ranged 0.24 to 0.52 across nine runs.
Rule from now on: a sendable change under 0.15 on 25 cases is not a result; replays of
prompt changes should run on all 60-odd backfill cases, and the rubric's correctness
mean (steadier, 0.72-0.78 across the same runs) is the number to read first.

## 2026-10-24, rubric-v3: the voice judge ranks the user's ratings

The 25 ratings were the test set; the judge was changed and `relay evals calibrate` run
after each change, eight runs in all. Reading the rated drafts first, with the thread and
the user's notes beside each: every 2 was a draft whose substance had already reached the
counterpart in the user's own words (a follow-up re-giving what his last email said, a
reply re-stating the interest he had sent an hour earlier), carrying phrasing he never
uses ("I wanted to follow up", "I am following up", "Could you please", uncontracted "I am"
and "I would", a "Hope things are going well" opener). Every 4 said one new thing or made
one clean nudge in one or two sentences, with contractions, a casual aside or a concrete
action reported. The 3s were placeholders and field-like answers ("robotic"), generic
nudges, or good text on a thread where no follow-up belonged. Three redrafts of the same
nudge were rated 4, 3, 2 as the restating accumulated: restating, not length, is the axis.

What changed in the judge (`rubric-v3`):

- The verdict gains `voice_signs`, filled before `voice_match`: the judge lists, with the
  words quoted, every sign the draft is not the user's: (a) repeats himself (re-gives what
  his own earlier mail in the thread said, treats his own message as the counterpart's,
  or asks for something already settled or not yet due; a one-sentence re-ask of the open
  question is what a nudge is and is excluded, as is echoing the counterpart's words),
  (b) form-like (placeholders, answers as fields), (c) stiff (the phrases above), (d)
  long. The score is 5 for new content or 4 for a plain nudge, minus one per sign.
- The payload carries the user's own earlier messages in the thread (`<already_said>`,
  the drafter's block), the self-check's deterministic overlap finding
  (`<overlap_check>`), and marks `<message_being_answered>` as the user's own when the
  draft is a follow-up, so "answers himself" is checkable.
- The judge model is Sonnet 5.5 at low effort. Haiku could not apply the nudge exception
  at any effort and scored the same casual reply 5, 3 and 2 across runs of one prompt.
- Calibration reports a held-out split: every third rating in rating order (8 of 25),
  scored separately and stored in `eval_runs.metrics`. The pass gate is unchanged.

| run | judge | change | Spearman | within one | mean abs diff | held-out ρ / within one |
|---|---|---|---|---|---|---|
| before (rubric-v2) | Haiku low | - | 0.09 | 0.96 | 0.72 | - |
| 1 | Haiku low | signs listed, deductions (2 for restating) | 0.13 | 0.64 | 1.12 | -0.03 / 0.62 |
| 2 | Haiku low | echoing the counterpart and pointer phrases excluded | 0.44 | 0.68 | 1.32 | 0.35 / 0.75 |
| 3 | Haiku low | restating and answering himself merged; 5 only for new content | 0.33 | 0.80 | 0.92 | 0.41 / 0.88 |
| 4 | Haiku low | nudge exception on its own line | 0.30 | 0.76 | 1.00 | 0.06 / 0.75 |
| 5 | Haiku medium | same prompt | 0.28 | 0.76 | 0.92 | 0.26 / 0.75 |
| 6 | Sonnet low | same prompt | 0.31 | 0.84 | 0.76 | 0.10 / 0.88 |
| 7 | Sonnet low | one point per sign | **0.60** | **0.92** | **0.44** | **0.42 / 0.88** |
| 8 | Sonnet low | same, confirmation | 0.44 | 0.96 | 0.60 | 0.24 / 0.88 |

The one weighting decision came from tabulating the signs the judge found in runs 4-6
against the ratings, not from the bodies: the repeat sign fired on 20 of 25 drafts (most
of the set is follow-ups, and a nudge re-asks by nature), so at two points it flattened
the ranking; at one point the same findings ranked the set at about 0.4 in all three
runs. That matches the notes: restating alone does not sink a nudge for the user,
restating plus a stiff register is his 2.

Run 7 (`eval_runs` 204a0fb4) passes the gate, so `voice_trusted()` is true for
`rubric-v3` and the voice dimension now drives self-check revisions and style learning.
Run 8 (`eval_runs` aaebcda1), the same configuration again, also passes (0.44 and 0.96) but its held-out third dropped to 0.24, so the two runs bracket the 0.3 floor asked for there. Caveats: 25 ratings with values only 2 to 4 leave Spearman a standard error
near 0.2, so the pass is real but not wide; the judge still scores two of the user's 4s
as 2 or 3 because they do restate his earlier email (his note on each called the text
good and the follow-up itself pointless), and gives a 3 to one 2 that is stiff without
restating. The live rubric call moves from Haiku to Sonnet: roughly 1.5 cents more per
draft. Next: more ratings from the live inbox as the follow-up policy changes land, and
re-run calibrate after any rubric prompt edit (the gate resets on a version bump).

## 2026-10-31, a context graph in Postgres: opportunities close across threads

The gap from the rating notes: a rejection sent in one thread was invisible to the
others, so the agent proposed nudges on applications already closed elsewhere. Migration
0016 adds a small typed graph beside the event log: organization and opportunity nodes,
and append-only edges `thread -ABOUT-> opportunity`, `opportunity -AT-> organization`,
`person -WORKS_AT-> organization`, `message -CLOSES-> opportunity`, each with a
`valid_from` so the graph can be read as of any past moment like the rest of the log.
Organizations resolve by rules (sender domain; applicant-tracking mailers by subdomain,
display name or subject; the original sender inside forwarded mail; person pages for
free-mail recruiters). Roles come from subjects; the model is asked only when a company
has several roles and the subject names none. A rejection on a company's general
application also closes its role opportunities that had no mail after it. Built after
the Neo4j Labs create-context-graph pattern (long-term entity graph, short-term thread,
reasoning traces), kept in Postgres because the replay harness depends on point-in-time
reads.

On the user's mail (rules-only backfill, 13-16 s; the per-minute step costs 0.6 s per
account): 91 organizations, 141 opportunities (111 applications, 30 conversations), 685
threads linked across both accounts, 12 opportunities closed.

Reviewing every closure found the rejection patterns from draft-v9 were too loose: 13 of
70 were false (scheduling clashes that began with "unfortunately", a job offer, "other
candidates are in the process" nudging to book, "if you are not selected", newsletter and
event text), and about 45 forwarded rejections had been filed under the forwarding
domain. Patterns are now decision clauses about the candidacy, tested against those
exact false positives; forwards resolve to the original sender. 18 closures remain, 15
true rejections and 3 inert edges on an unlinked newsletter.

Follow-up audit, every past follow-up draft under today's rules:

| | count |
|---|---|
| follow-up drafts | 34 |
| closed in the same thread | 9 |
| closed through a linked thread (new) | 5 |
| capped at two nudges | 3 |
| allowed | 17 |

The five are the cases the user named: "BDR (a16Z)" blocked by the Stuut rejection that
arrived in another thread and account, the Stuut role thread, and Firmable's scheduling
threads blocked by "Your application to Firmable".

Replay of the 25 reply cases on draft-v10, now judged by rubric-v3 (Sonnet, voice
trusted): sendable 0.48 stored vs 0.60 candidate, correctness 0.80 vs 0.86, voice 3.28 vs
3.60, prose ok 0.32 vs 0.56, repetition 0.08 vs 0.04; 20 of 25 revised. No regression,
but these numbers are not comparable with earlier rows (new judge), and the sendable gain
is under the 0.15 noise rule. Cost per case rose from $0.05 to $0.12: the judge moved to
Sonnet and, now trusted, triggers voice revisions.

Operational finding the same day: Gmail sync had been failing since 26 Oct 23:34 UTC
(5 days) with "Token has been expired or revoked", exactly 7 days after the OAuth grant:
the Google Cloud app is in Testing status, whose refresh tokens expire weekly. The loop
logged AUTH FAILED every minute and kept running on stale mail. Fix: re-authorise, and
move the app to production or accept a weekly re-auth; the cycle line should alert, not
just log.

## 2 Nov 2026: decisions in the context graph, precedents in draft-v11

What changed (4c96df5, 706e69c; plan in `docs/plan-decision-graph.md`). Each logged
decision is now a graph node, derived read-only from the decision log: the thread it was on,
the opportunity as of the decision, its situation (counterpart group, opportunity open,
nudges, days quiet), what the draft used, and an outcome where a reply that closes the
opportunity counts as rejected instead of replied. draft-v11 shows the drafter up to three
precedents: past decisions on other threads in a similar situation, each with the agent
draft, what the user sent, why it changed and what happened next, all as of the draft's
cutoff. `relay graph decisions --stats` lists the nodes.

Live graph: 72 decisions, 69 linked to an opportunity; outcomes 34 replied, 5 rejected,
7 meeting booked, 6 no reply, 20 unknown. The 72 decisions sit on only 26 threads.

Pre-replay review (architect) found no future leakage on the exact 25 cases, and three
things that would have biased the A/B, all fixed first: the copy check fired on the user's
own recurring recruiter template (4 of 25 real replies), so it now reports and never forces
a revision; the edit judge saw precedent items as context, so they are hidden from it; and
callers that never show precedents no longer pay the 2 s lookup.

A/B, 25 backfill reply cases, same draft-v11 prompt, precedents off vs on:

| candidate metric | off | on |
|---|---|---|
| similarity to the real reply, mean / median | 0.36 / 0.38 | 0.38 / 0.41 |
| correctness mean (4) | 0.81 | 0.81 |
| mean score (6) | 0.76 | 0.78 |
| sendable rate | 0.56 | 0.52 |
| voice match | 3.32 | 3.40 |
| voice failures | 5 | 1 |
| prose ok | 0.52 | 0.48 |
| asked the user a question | 9 | 11 |
| edits judged missing context | 21 | 23 |
| precedents shown per draft | 0 | 2.56 |
| drafts citing a precedent | 0 | 1 of 25 |
| drafts copying a precedent | 0 | 2 of 25 |
| cost | $2.72 | $2.77 |

Reading. No measurable effect. Correctness is identical, every other move is within the
noise: the same stored baseline drafts scored sendable 0.48 in one run and 0.52 in the
other, so the judge alone moves about 0.04 on these 25 cases. The missing-context share did
not drop. The drafter was shown 2.56 precedents per case and cited one in a single draft, so
it mostly ignored them. The only hint is voice failures 5 to 1, too few cases to trust.

Why the test is weak, and should be said plainly: the 25 cases come from about 10 threads
(effective n near 10), the pool of other threads to draw precedents from is about 15, and
61 of 64 precedents shown had a good outcome because backfill pairs mid-thread always "get a
reply". So this tested "show related before/after pairs", not learning from outcomes, which
this data cannot test yet.

Decision: keep draft-v11 with precedents on. It does not regress, it adds 2 s and $0.002 per
draft, and it is the piece that will matter once inbox decisions with real outcomes
accumulate. Rerun this A/B when there are about 100 inbox decisions on 50+ threads.
