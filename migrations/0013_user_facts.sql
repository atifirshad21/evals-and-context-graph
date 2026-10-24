-- 0013_user_facts: what the user has told us about themselves, as an append-only log.
--
-- When the drafter lacks a fact about the user (notice period, work authorization, onsite
-- preference, compensation expectation, current role, availability) it leaves a placeholder
-- or asks a question, and the user types the answer into an edit or a response. This table
-- keeps those answers so the next draft can use them.
--
-- Rows are never updated. A newer row for the same (account_email, key) supersedes older
-- ones; a retraction is a new row with value = '' (empty means "forget"). A non-stable fact
-- (availability, a one-off decision) carries valid_to; a stable one (status, preference,
-- opinion) has none. created_at is when the row was written and is what a replay filters on
-- (created_at <= as_of); valid_from is when the user said it. Both default to
-- clock_timestamp(), not now(), so rows written inside one transaction still sort.

create table user_facts (
    id                 uuid primary key default gen_random_uuid(),
    account_email      text not null,
    kind               text not null check (
        kind in ('user_status', 'user_preference', 'availability', 'user_decision', 'user_opinion')
    ),
    key                text not null,   -- short snake_case id: notice_period, current_role, ...
    value              text not null,   -- '' retracts the key
    stable             boolean not null,
    valid_from         timestamptz not null default clock_timestamp(),
    valid_to           timestamptz,
    source_decision_id uuid references decisions (id),
    source_kind        text not null check (
        source_kind in ('edit_fill', 'respond_answer', 'manual', 'backfill')
    ),
    source_text        text,            -- the user's own words the value was taken from
    model              text,
    prompt_version     text,
    created_at         timestamptz not null default clock_timestamp()
);

create index user_facts_key_idx on user_facts (account_email, key, created_at desc);
create index user_facts_decision_idx on user_facts (source_decision_id)
    where source_decision_id is not null;

create trigger user_facts_append_only
    before update or delete on user_facts
    for each row execute function forbid_mutation();
create trigger user_facts_no_truncate
    before truncate on user_facts
    for each statement execute function forbid_mutation();

alter table user_facts enable row level security;
