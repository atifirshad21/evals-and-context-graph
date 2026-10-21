-- 0010_person_memory: resolved people and a versioned, append-only memory page per person.
--
-- `relay people resolve` fills people / person_emails from the mailbox and meetings, so a
-- counterpart is a person with a name, company and several addresses instead of a bare
-- address. people is a reference table (mutable); the two new columns are derived by the
-- resolver: the address the person is reached on most, and message / meeting counts.
--
-- person_memory is the agent's written page about one person (who they are, the
-- relationship, open items, how the user writes to them, watch-outs). A refresh never edits
-- a page: it appends the next version, so a replay can read the page as it was at any
-- instant (created_at <= as_of). Latest version = max(version). created_at defaults to
-- clock_timestamp(), not now(), so versions written inside one transaction still sort.

alter table people add column if not exists primary_email text;
alter table people add column if not exists raw jsonb;

create table person_memory (
    id             uuid primary key default gen_random_uuid(),
    person_id      uuid not null references people (id),
    version        int not null,
    page_md        text not null,
    sources        jsonb not null default '{}',  -- message, meeting and decision ids the page used
    model          text,
    prompt_version text,
    created_at     timestamptz not null default clock_timestamp(),
    unique (person_id, version)
);
create index person_memory_person_id_idx on person_memory (person_id);

create trigger person_memory_append_only
    before update or delete on person_memory
    for each row execute function forbid_mutation();
create trigger person_memory_no_truncate
    before truncate on person_memory
    for each statement execute function forbid_mutation();

alter table person_memory enable row level security;
