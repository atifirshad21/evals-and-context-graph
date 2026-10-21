-- 0009_meeting_facts: meeting transcripts and the facts extracted from meeting notes.
--
-- meetings.transcript_md holds the raw transcript (the CSV importer used to append it to
-- summary_md, which bloated the draft prompt). meeting_facts is the structured view of a
-- meeting that the drafting agent reads instead of the raw summary: decisions, commitments
-- (by the user or by the other side), open questions, next steps and plain facts. It is
-- append-only like the other event tables: a re-extraction (`relay granola extract --all`)
-- adds a new batch of rows and the context gatherer reads the newest batch per meeting.
-- created_at defaults to clock_timestamp(); the extractor stamps one batch with one value.

alter table meetings add column transcript_md text;

create table meeting_facts (
    id            uuid primary key default gen_random_uuid(),
    meeting_id    uuid not null references meetings (id),
    kind          text not null check (
                      kind in ('decision', 'commitment_user', 'commitment_them',
                               'open_question', 'next_step', 'fact')),
    text          text not null,
    attributed_to text,
    due_hint      text,
    model         text,
    prompt_version text,
    created_at    timestamptz not null default clock_timestamp()
);
create index meeting_facts_meeting_id_idx on meeting_facts (meeting_id);

create trigger meeting_facts_append_only
    before update or delete on meeting_facts
    for each row execute function forbid_mutation();
create trigger meeting_facts_no_truncate
    before truncate on meeting_facts
    for each statement execute function forbid_mutation();

alter table meeting_facts enable row level security;
