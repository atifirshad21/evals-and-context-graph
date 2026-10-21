-- 0011_style_profile: a versioned, append-only voice document per mailbox, plus a
-- full-text index on message bodies for finding the user's past replies to similar mail.
--
-- style_profiles holds the markdown "how I write" document the drafting prompt reads
-- (openers, length, structure, sign-off, never-do rules). A change never edits a version:
-- it appends the next one, so a replay can read the profile as it was at any instant
-- (created_at <= as_of). Latest version = max(version). created_at defaults to
-- clock_timestamp(), not now(), so versions written inside one transaction still sort.
-- With no stored version the code falls back to DEFAULT_STYLE_PROFILE (drafting/style.py).

create table style_profiles (
    id            uuid primary key default gen_random_uuid(),
    account_email text not null,
    version       int not null,
    profile_md    text not null,
    provenance    jsonb not null default '{}',  -- where this version came from
    created_at    timestamptz not null default clock_timestamp(),
    unique (account_email, version)
);

create trigger style_profiles_append_only
    before update or delete on style_profiles
    for each row execute function forbid_mutation();
create trigger style_profiles_no_truncate
    before truncate on style_profiles
    for each statement execute function forbid_mutation();

alter table style_profiles enable row level security;

-- messages has no subject column (the subject lives on threads), so the index covers the
-- body; exemplar retrieval matches subject + body and uses this index where it can.
create index if not exists messages_fts_idx
    on messages using gin (to_tsvector('english', coalesce(body_text, '')));
