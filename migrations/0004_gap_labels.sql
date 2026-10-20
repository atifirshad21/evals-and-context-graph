-- 0004_gap_labels: model-assigned category for each item in decisions.judge->'missing_items'.
-- `relay draft gaps --classify` writes one row per (decision, missing item); the context-gap
-- report groups them by kind: user_only (only the user knows it) vs retrievable (a source could
-- have supplied it) vs other. Append-only like the other event tables: a label is never edited.

create table gap_labels (
    id             uuid primary key default gen_random_uuid(),
    decision_id    uuid not null references decisions (id),
    item           text not null,
    category       text not null,
    kind           text not null check (kind in ('user_only', 'retrievable', 'other')),
    model          text,
    prompt_version text,
    created_at     timestamptz not null default now(),
    unique (decision_id, item)
);

create trigger gap_labels_append_only
    before update or delete on gap_labels
    for each row execute function forbid_mutation();
create trigger gap_labels_no_truncate
    before truncate on gap_labels
    for each statement execute function forbid_mutation();

alter table gap_labels enable row level security;
