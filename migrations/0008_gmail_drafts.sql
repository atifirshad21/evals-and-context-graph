-- 0008_gmail_drafts: which Gmail DRAFT the agent holds for each logged draft.
-- The agent now saves a Gmail draft in the thread as soon as it records a draft, so the
-- user can send it from Gmail. This log says which Gmail draft id belongs to which draft
-- row and what happened to it: 'created' (first save), 'replaced' (an edit or a re-draft
-- swapped it for a new one; the row's gmail_draft_id is the NEW id) and 'deleted' (ignored,
-- answered by hand, or its card went away). The current Gmail draft for a draft row is its
-- latest entry, unless that entry is 'deleted'. Append-only like the other event tables.
-- created_at defaults to clock_timestamp(), not now(), so entries written inside one
-- transaction still sort in the order they were written.

create table gmail_drafts (
    id              uuid primary key default gen_random_uuid(),
    draft_id        uuid not null references drafts (id),
    account_email   text not null,
    gmail_draft_id  text not null,
    action          text not null check (action in ('created', 'replaced', 'deleted')),
    created_at      timestamptz not null default clock_timestamp()
);
create index gmail_drafts_draft_id_idx on gmail_drafts (draft_id, created_at);

create trigger gmail_drafts_append_only
    before update or delete on gmail_drafts
    for each row execute function forbid_mutation();
create trigger gmail_drafts_no_truncate
    before truncate on gmail_drafts
    for each statement execute function forbid_mutation();

alter table gmail_drafts enable row level security;
