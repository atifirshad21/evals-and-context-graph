-- 0001_init: reference tables, append-only event log, reporting views, RLS.
-- Targets Postgres 15+ (Supabase) and the local pgserver (Postgres 16).
-- gen_random_uuid() is built in since Postgres 13, so no extensions are needed.

-- ---------------------------------------------------------------------------
-- Reference tables (mutable: upserted from Gmail / Granola syncs)
-- ---------------------------------------------------------------------------

create table accounts (
    id           uuid primary key default gen_random_uuid(),
    email        text not null unique,
    provider     text not null default 'gmail',
    display_name text,
    created_at   timestamptz not null default now()
);

create table people (
    id         uuid primary key default gen_random_uuid(),
    name       text,
    company    text,
    created_at timestamptz not null default now()
);

-- Maps every known address to one person, so the same human is recognized
-- across both mailboxes. Addresses are stored lowercased.
create table person_emails (
    email     text primary key check (email = lower(email)),
    person_id uuid not null references people (id)
);
create index person_emails_person_id_idx on person_emails (person_id);

create table threads (
    id                 uuid primary key default gen_random_uuid(),
    account_id         uuid not null references accounts (id),
    provider_thread_id text not null,
    subject            text,
    last_message_at    timestamptz,
    unique (account_id, provider_thread_id)
);

create table messages (
    id                  uuid primary key default gen_random_uuid(),
    thread_id           uuid not null references threads (id),
    account_id          uuid not null references accounts (id),
    provider_message_id text not null,
    direction           text check (direction in ('inbound', 'outbound')),
    from_email          text,
    to_emails           text[],
    cc_emails           text[],
    sent_at             timestamptz,
    snippet             text,
    body_text           text,
    labels              text[],
    raw                 jsonb,
    unique (account_id, provider_message_id)
);
create index messages_thread_sent_at_idx on messages (thread_id, sent_at);
create index messages_from_email_idx on messages (from_email);

create table meetings (
    id                 uuid primary key default gen_random_uuid(),
    source             text default 'granola',
    source_id          text unique,
    title              text,
    meeting_at         timestamptz,
    participant_emails text[],
    summary_md         text,
    raw                jsonb
);

-- ---------------------------------------------------------------------------
-- Event tables (the context graph's event log): APPEND-ONLY.
-- forbid_mutation() is attached to each one below, so UPDATE, DELETE and
-- TRUNCATE all raise. Corrections are written as new rows, never edits.
-- ---------------------------------------------------------------------------

create function forbid_mutation() returns trigger
language plpgsql as $$
begin
    raise exception '% on % is not allowed: the table is an append-only event log',
        tg_op, tg_table_name
        using errcode = 'restrict_violation';
end;
$$;

create table triage_decisions (
    id             uuid primary key default gen_random_uuid(),
    message_id     uuid not null references messages (id),
    account_id     uuid not null references accounts (id),
    label          text not null
                   check (label in ('ignore', 'notify', 'draft_reply', 'draft_followup')),
    reason         text,
    confidence     numeric,
    model          text,
    prompt_version text,
    trajectory     jsonb,  -- what the agent looked at
    created_at     timestamptz not null default now()
);
create index triage_decisions_message_id_idx on triage_decisions (message_id);

create table drafts (
    id                    uuid primary key default gen_random_uuid(),
    thread_id             uuid not null references threads (id),
    trigger_message_id    uuid references messages (id),
    kind                  text not null check (kind in ('reply', 'followup')),
    body                  text not null,
    rationale             text,
    model                 text,
    prompt_version        text,
    trajectory            jsonb,
    predicted_decision    text check (predicted_decision in ('accept', 'edit', 'rewrite')),
    prediction_confidence numeric,
    created_at            timestamptz not null default now()
);
create index drafts_thread_id_idx on drafts (thread_id);

create table decisions (
    id            uuid primary key default gen_random_uuid(),
    draft_id      uuid not null references drafts (id),
    label         text not null check (label in ('accept', 'edit', 'respond', 'ignore')),
    final_body    text,
    edit_category text check (edit_category in ('style_tone', 'missing_context')),
    feedback      text,
    diff          jsonb,
    source        text not null default 'inbox' check (source in ('inbox', 'backfill')),
    created_at    timestamptz not null default now()
);
create index decisions_draft_id_idx on decisions (draft_id);

create table outcomes (
    id          uuid primary key default gen_random_uuid(),
    thread_id   uuid not null references threads (id),
    draft_id    uuid references drafts (id),
    kind        text not null
                check (kind in ('replied', 'meeting_booked', 'no_reply_7d', 'no_reply_14d')),
    observed_at timestamptz,
    evidence    jsonb,
    created_at  timestamptz not null default now()
);
create index outcomes_thread_id_idx on outcomes (thread_id);

create table triage_misses (
    id           uuid primary key default gen_random_uuid(),
    message_id   uuid not null references messages (id),
    detected_via text not null check (detected_via in ('manual_reply', 'digest_flag')),
    created_at   timestamptz not null default now()
);
create index triage_misses_message_id_idx on triage_misses (message_id);

create trigger triage_decisions_append_only
    before update or delete on triage_decisions
    for each row execute function forbid_mutation();
create trigger drafts_append_only
    before update or delete on drafts
    for each row execute function forbid_mutation();
create trigger decisions_append_only
    before update or delete on decisions
    for each row execute function forbid_mutation();
create trigger outcomes_append_only
    before update or delete on outcomes
    for each row execute function forbid_mutation();
create trigger triage_misses_append_only
    before update or delete on triage_misses
    for each row execute function forbid_mutation();

create trigger triage_decisions_no_truncate
    before truncate on triage_decisions
    for each statement execute function forbid_mutation();
create trigger drafts_no_truncate
    before truncate on drafts
    for each statement execute function forbid_mutation();
create trigger decisions_no_truncate
    before truncate on decisions
    for each statement execute function forbid_mutation();
create trigger outcomes_no_truncate
    before truncate on outcomes
    for each statement execute function forbid_mutation();
create trigger triage_misses_no_truncate
    before truncate on triage_misses
    for each statement execute function forbid_mutation();

-- ---------------------------------------------------------------------------
-- Views. Weeks are ISO weeks (Monday start) bucketed in UTC.
-- security_invoker makes the views run with the caller's rights, so the
-- row-level security below also applies to anyone reading through a view.
-- ---------------------------------------------------------------------------

create view v_accept_rate_weekly with (security_invoker = true) as
select
    date_trunc('week', created_at at time zone 'UTC')::date          as week,
    count(*)::int                                                    as decisions,
    (count(*) filter (where label = 'accept'))::int                  as accepted,
    round((count(*) filter (where label = 'accept'))::numeric / count(*), 4) as accept_rate
from decisions
group by 1
order by 1;

-- A prediction is correct when:
--   predicted 'accept'  and the decision was 'accept', or
--   predicted 'edit'    and the decision was 'edit' with category 'style_tone', or
--   predicted 'rewrite' and the decision was 'edit' with category 'missing_context'.
-- The week is the week the draft (and its prediction) was created.
create view v_prediction_accuracy with (security_invoker = true) as
select
    date_trunc('week', dr.created_at at time zone 'UTC')::date as week,
    count(*)::int                                              as n,
    (count(*) filter (where
        (dr.predicted_decision = 'accept'  and d.label = 'accept')
     or (dr.predicted_decision = 'edit'    and d.label = 'edit' and d.edit_category = 'style_tone')
     or (dr.predicted_decision = 'rewrite' and d.label = 'edit' and d.edit_category = 'missing_context')
    ))::int                                                    as correct,
    round((count(*) filter (where
        (dr.predicted_decision = 'accept'  and d.label = 'accept')
     or (dr.predicted_decision = 'edit'    and d.label = 'edit' and d.edit_category = 'style_tone')
     or (dr.predicted_decision = 'rewrite' and d.label = 'edit' and d.edit_category = 'missing_context')
    ))::numeric / count(*), 4)                                 as accuracy
from drafts dr
join decisions d on d.draft_id = dr.id
where dr.predicted_decision is not null
group by 1
order by 1;

-- ---------------------------------------------------------------------------
-- Security. The database holds other people's email.
-- Row-level security is enabled on every table with deliberately NO policies:
-- anon / authenticated clients (e.g. Supabase PostgREST) are denied all rows.
-- Only roles that bypass RLS, i.e. the service-role / postgres connection
-- used server-side by this package, can read or write.
-- ---------------------------------------------------------------------------

alter table accounts          enable row level security;
alter table people            enable row level security;
alter table person_emails     enable row level security;
alter table threads           enable row level security;
alter table messages          enable row level security;
alter table meetings          enable row level security;
alter table triage_decisions  enable row level security;
alter table drafts            enable row level security;
alter table decisions         enable row level security;
alter table outcomes          enable row level security;
alter table triage_misses     enable row level security;
