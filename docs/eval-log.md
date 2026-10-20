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
