-- 0005_feedback_labels: what the user meant by the text on a respond / ignore decision.
-- Users write plain language ("already replied to her"), so the prefix rules in
-- relay.preferences are only a fast path; a small model classifies the rest into
-- answer / ignore_reason / instruction. One row per decision, written when the decision is
-- recorded or lazily for older ones. Append-only like the other event tables: a label is
-- never edited.

create table feedback_labels (
    id             uuid primary key default gen_random_uuid(),
    decision_id    uuid not null references decisions (id),
    intent         text not null check (intent in ('answer', 'ignore_reason', 'instruction')),
    model          text,
    prompt_version text,
    created_at     timestamptz not null default now(),
    unique (decision_id)
);

create trigger feedback_labels_append_only
    before update or delete on feedback_labels
    for each row execute function forbid_mutation();
create trigger feedback_labels_no_truncate
    before truncate on feedback_labels
    for each statement execute function forbid_mutation();

alter table feedback_labels enable row level security;
